"""Distill full-catalogue specialists into learned summaries on Ante 4 games."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import balatro_engine as engine
from simulation.agent import ROLES, PairedPolicy, decision_owner, policy_optimizers
from simulation.decoder import evaluate_actions
from simulation.ppo import prepare_replay_chunks
from simulation.reward import ANTE4_REWARDS
from simulation.rollout_pool import RolloutPool
from simulation.training_config import TrainingConfig
from simulation.training_evaluation import evaluate_model, load_policy, save_checkpoint


def _student(teacher, tokens):
    config = replace(teacher.config, deck_tokens=tokens)
    student = PairedPolicy(config, teacher.limits)
    weights = student.state_dict()
    weights.update(teacher.state_dict())
    student.load_state_dict(weights, strict=True)
    student.requires_grad_(False)
    for policy in student.policies.values():
        policy.deck_encoder.requires_grad_(True)
    return student


def _targets(policy, chunk):
    output = policy.forward_batch(chunk.batch, output_tables=chunk.tables)
    logs, _ = evaluate_actions(policy, output, chunk.traces)
    return output, logs


def _loss(policy, chunk, teacher):
    target, target_logs = teacher
    output, logs = _targets(policy, chunk)
    legal = torch.from_numpy(np.stack([t.choices[0].mask for t in chunk.traces]))

    # Match the legal action distribution and the full recorded conditional
    # choice (including played cards, purchases and targets).
    def distribution(result):
        return F.log_softmax(result.action_logits.masked_fill(~legal, -1e9), -1)

    return (
        F.kl_div(
            distribution(output), distribution(target).exp(), reduction="batchmean"
        )
        + F.smooth_l1_loss(logs, target_logs)
        + F.mse_loss(output.state, target.state)
        + F.smooth_l1_loss(output.value, target.value) * 0.1
    )


def _fit(policy, role, minibatches, decisions, epochs, seed):
    optimizer = torch.optim.Adam(policy.deck_encoder.parameters(), lr=0.01)
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        total = 0.0
        for index in torch.randperm(len(minibatches), generator=generator).tolist():
            optimizer.zero_grad(set_to_none=True)
            for chunk, target in minibatches[index]:
                loss = _loss(policy, chunk, target)
                (loss * chunk.weight).backward()
                total += float(loss.detach()) * len(chunk.traces)
            torch.nn.utils.clip_grad_norm_(
                policy.deck_encoder.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
        if epoch in (0, epochs - 1):
            print(
                f"{role} | {policy.config.deck_tokens} tokens | epoch {epoch + 1} | {decisions} decisions | loss {total / decisions:.4f}",
                flush=True,
            )


def _evaluate(model, config, workers):
    with RolloutPool(workers, model.config, model.limits) as pool:
        return evaluate_model(
            model.eval(),
            config.evaluation_episodes,
            config.evaluation_seed,
            config.horizon,
            decks=(engine.Deck.Red,),
            batch_size=config.rollout_batch_size,
            pool=pool,
            stop_after_ante=4,
            rewards=config.rewards,
        )


def run_experiment(
    checkpoint,
    output_dir,
    *,
    tokens=(8, 12, 16),
    games=32,
    epochs=12,
    evaluation_games=128,
    workers=4,
    threads=6,
    seed=12345,
    horizon=4096,
):
    """Save separate PPO starting points. Never update the teacher checkpoint."""
    if (
        not tokens
        or any(type(k) is not int or k <= 0 for k in tokens)
        or len(set(tokens)) != len(tokens)
    ):
        raise ValueError("choose distinct positive token counts")
    if min(games, epochs, evaluation_games, workers, threads, horizon) <= 0:
        raise ValueError("experiment sizes must be positive")
    teacher = load_policy(checkpoint)
    if teacher.config.deck_tokens:
        raise ValueError("teacher must use the full catalogue")
    config = TrainingConfig(
        model=teacher.config,
        limits=teacher.limits,
        stop_after_ante=4,
        decks=("Red",),
        rewards=ANTE4_REWARDS,
        learning_rate=1e-4,
        seed=seed,
        evaluation_seed=20260728,
        evaluation_episodes=evaluation_games,
        episodes_per_update=games,
        horizon=horizon,
        rollout_batch_size=32,
        minibatch_size=128,
        ppo_epochs=2,
    )
    if seed + games > 2**64 or (
        seed < config.evaluation_seed + evaluation_games
        and seed + games > config.evaluation_seed
    ):
        raise ValueError("choose training seeds outside the evaluation range")
    previous = torch.get_num_threads()
    try:
        with torch.random.fork_rng(devices=[]):
            return _run(teacher, config, output_dir, tokens, epochs, workers, threads)
    finally:
        torch.set_num_threads(previous)


def _run(teacher, config, output_dir, tokens, epochs, workers, threads):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    games, seed, horizon = config.episodes_per_update, config.seed, config.horizon
    torch.set_num_threads(1)
    baseline = _evaluate(teacher, config, workers)
    print(f"Teacher | Held-out wins {baseline.win_rate:.1%}", flush=True)
    with RolloutPool(workers, teacher.config, teacher.limits) as pool:
        runs = pool.collect(
            teacher,
            list(range(seed, seed + games)),
            ["Red"] * games,
            ["White"] * games,
            horizon,
            config.rollout_batch_size,
            config.max_consecutive_rejections,
            config.rewards,
            seed,
            stop_after_ante=4,
        )
    torch.set_num_threads(threads)
    students = {}
    for k in tokens:
        torch.manual_seed(seed)
        students[k] = _student(teacher, k)
    for role in ROLES:
        steps = [
            t
            for game in runs
            for t in game.transitions
            if decision_owner(t.observation) == role
        ]
        if not steps:
            raise ValueError(f"no {role} decisions collected")
        source = teacher.policies[role]
        order = torch.randperm(
            len(steps), generator=torch.Generator().manual_seed(seed)
        )
        minibatches = []
        with torch.no_grad():
            for chunk in prepare_replay_chunks(source, steps, config, [order]):
                if chunk.first:
                    minibatches.append([])
                minibatches[-1].append((chunk, _targets(source, chunk)))
        for student in students.values():
            _fit(student.policies[role], role, minibatches, len(steps), epochs, seed)
        del minibatches
    torch.set_num_threads(1)
    results = {0: baseline}
    for k, student in students.items():
        student.requires_grad_(True)
        path = output_dir / f"deck_{k}.pt"
        cfg = replace(config, model=student.config, checkpoint_path=str(path))
        evaluation = _evaluate(student, cfg, workers)
        results[k] = evaluation
        save_checkpoint(
            path,
            student,
            policy_optimizers(student, cfg.learning_rate),
            0,
            evaluation,
            cfg,
        )
        print(
            f"{k} tokens | Held-out wins {evaluation.win_rate:.1%} | {evaluation} | {path}",
            flush=True,
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--tokens", nargs="+", type=int, default=[8, 12, 16])
    parser.add_argument("--games", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--evaluation-games", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=12345)
    run_experiment(**vars(parser.parse_args()))
