"""Reproducible CPU, CUDA or Metal PPO training benchmark over one frozen rollout batch."""

import argparse
import cProfile
import io
import json
import pstats
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

import balatro_engine as engine
from simulation.agent import ROLES, PairedPolicy, decision_owner, policy_optimizers
from simulation.decoder import ACTION_NAMES
from simulation.inference_benchmark import require_device, synchronize
from simulation.policy import ModelConfig
from simulation.ppo import prepare_replay_chunks, update_policy
from simulation.reward import ANTE4_REWARDS
from simulation.rollout import collect_runs
from simulation.training_config import TrainingConfig
from simulation.training_evaluation import load_policy


@torch.no_grad()
def _deck_profile(model, transitions, config):
    """Compare the first shuffled PPO epoch with and without catalogue keys."""
    generator = torch.Generator().manual_seed(config.seed + 1)
    report = {}
    for role in ROLES:
        steps = [t for t in transitions if decision_owner(t.observation) == role]
        if not steps:
            continue
        policy = model.policies[role]
        # Match the trainer's RNG consumption across both specialists.
        orders = [
            torch.randperm(len(steps), generator=generator)
            for _ in range(config.ppo_epochs)
        ]
        cells = reduced_cells = deck_rows = total_rows = changed = choices = 0
        for chunk in prepare_replay_chunks(policy, steps, config, orders[:1]):
            batch = chunk.batch.to(config.device)
            games = len(chunk.traces)
            deck = batch.present["deck_catalogue"].shape[1]
            width = sum(rows.shape[1] for rows in batch.present.values())
            if policy.config.deck_tokens:
                original = deck
                deck = min(deck, policy.config.deck_tokens)
                width -= original - deck
            queries = 1 + sum(batch.present[name].shape[1] for name in chunk.tables)
            deck_rows += games * deck
            total_rows += games * width
            # All layers query every row except the selective final layer.
            earlier = policy.config.depth - 1
            cells += games * width * (earlier * width + queries)
            reduced_cells += (
                games * (width - deck) * (earlier * (width - deck) + queries)
            )

            full = policy.forward_batch(batch, output_tables=chunk.tables)
            # Only this temporary batch loses deck visibility. Keep tensor
            # shapes fixed so that the comparison isolates the information.
            batch.present["deck_catalogue"] = torch.zeros_like(
                batch.present["deck_catalogue"]
            )
            masked = policy.forward_batch(batch, output_tables=chunk.tables)
            legal = torch.from_numpy(
                np.stack([t.choices[0].mask for t in chunk.traces])
            )
            best = full.action_logits.cpu().masked_fill(~legal, -torch.inf).argmax(1)
            other = masked.action_logits.cpu().masked_fill(~legal, -torch.inf).argmax(1)
            changed += int((best != other).sum())
            choices += int((legal.sum(1) > 1).sum())
        report[role] = {
            "decisions": len(steps),
            "padded_rows": total_rows,
            "padded_deck_rows": deck_rows,
            "attention_cells_per_head": cells,
            "cells_per_head_without_deck": reduced_cells,
            "multiple_legal_kinds": choices,
            "top_legal_kind_changed": changed,
        }
    return report


def run_benchmark(
    *,
    episodes=64,
    seed=12345,
    horizon=128,
    rollout_batch_size=64,
    repeats=3,
    threads=1,
    ppo_epochs=2,
    parallel_ppo=False,
    cache_ppo_inputs=False,
    prefetch_ppo=False,
    minibatch_size=64,
    model_config=None,
    checkpoint=None,
    profile=False,
    deck_profile=False,
    device="cpu",
    ante4=False,
    rollout_device="cpu",
    engine_threads=1,
):
    """Collect once, then time equivalent PPO updates from the same initial state."""
    positive = {
        "episodes": episodes,
        "horizon": horizon,
        "rollout_batch_size": rollout_batch_size,
        "repeats": repeats,
        "threads": threads,
        "engine_threads": engine_threads,
        "ppo_epochs": ppo_epochs,
        "minibatch_size": minibatch_size,
    }
    invalid = [name for name, value in positive.items() if value <= 0]
    if invalid:
        raise ValueError(f"must be positive: {', '.join(invalid)}")
    if not 0 <= seed <= 2**64 - episodes:
        raise ValueError("seed must be an unsigned 64-bit integer")

    require_device(device)
    require_device(rollout_device)
    if parallel_ppo and device != "cpu":
        raise ValueError("parallel_ppo requires CPU training")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    config = model_config or ModelConfig()
    model = PairedPolicy(config)
    if checkpoint is not None:
        model = load_policy(checkpoint, device="cpu")
        config = model.config
    initial_weights = deepcopy(model.state_dict())

    deck_names = ("Red",) if ante4 else ("Red", "Magic", "Painted")
    target = 4 if ante4 else 1
    # CPU collection by default keeps PPO comparisons independent of device RNG.
    model.to(rollout_device)
    synchronize(rollout_device)
    started = perf_counter()
    runs = collect_runs(
        model,
        [seed + index for index in range(episodes)],
        [
            getattr(engine.Deck, deck_names[index % len(deck_names)])
            for index in range(episodes)
        ],
        [engine.Stake.White] * episodes,
        horizon,
        rollout_batch_size,
        stochastic=True,
        engine_threads=engine_threads,
        stop_after_ante=target,
        rewards=ANTE4_REWARDS if ante4 else None,
    )
    synchronize(rollout_device)
    rollout_seconds = perf_counter() - started
    transitions = [transition for episode in runs for transition in episode.transitions]
    if not transitions:
        raise ValueError("rollout produced no transitions")

    model.to(device)
    train_config = TrainingConfig(
        device=device,
        stop_after_ante=target,
        decks=deck_names,
        iterations=1,
        episodes_per_update=episodes,
        rollout_batch_size=rollout_batch_size,
        ppo_epochs=ppo_epochs,
        parallel_ppo=parallel_ppo,
        cache_ppo_inputs=cache_ppo_inputs,
        prefetch_ppo=prefetch_ppo,
        minibatch_size=minibatch_size,
        horizon=horizon,
        seed=seed,
    )
    if ante4:
        train_config = replace(
            train_config,
            learning_rate=0.0001,
            entropy_coefficient=0.01,
            rewards=ANTE4_REWARDS,
        )
    action_counts = {name: 0 for name in ACTION_NAMES}
    for transition in transitions:
        action_counts[ACTION_NAMES[transition.trace.command.kind]] += 1

    durations, update_counts = [], []
    for _ in range(repeats):
        model.load_state_dict(initial_weights)
        optimizer = policy_optimizers(model, train_config.learning_rate)
        torch.manual_seed(seed + 1)
        synchronize(device)
        started = perf_counter()
        metrics = update_policy(model, optimizer, runs, train_config)
        synchronize(device)
        durations.append(perf_counter() - started)
        update_counts.append(metrics.update_count)

    result = {
        "seed": seed,
        "episodes_requested": episodes,
        "episode_count": len(runs),
        "transition_count": len(transitions),
        "rollout_seconds": rollout_seconds,
        "decisions_per_second": len(transitions) / rollout_seconds,
        "wins": sum(e.end_reason == "win" for e in runs),
        "truncated": sum(e.transitions[-1].truncated for e in runs),
        "rejected": sum(not t.accepted for t in transitions),
        "training_seconds": durations,
        "median_training_seconds": median(durations),
        "ppo_update_counts": update_counts,
        "expected_ppo_updates_per_repeat": ppo_epochs
        * sum(
            (
                sum(decision_owner(t.observation) == role for t in transitions)
                + minibatch_size
                - 1
            )
            // minibatch_size
            for role in ROLES
        ),
        "action_kind_counts": action_counts,
        "model_config": asdict(config),
        "torch_threads": torch.get_num_threads(),
        "torch_version": torch.__version__,
        "device": device,
        "warm_median_seconds": median(durations[1:]) if repeats > 1 else None,
        "workload": {
            "decks": list(deck_names),
            "stop_after_ante": target,
            "rollout_device": rollout_device,
            "engine_threads": engine_threads,
            "stake": "White",
            "horizon": horizon,
            "rollout_batch_size": rollout_batch_size,
            "ppo_epochs": ppo_epochs,
            "parallel_ppo": parallel_ppo,
            "cache_ppo_inputs": cache_ppo_inputs,
            "prefetch_ppo": prefetch_ppo,
            "minibatch_size": minibatch_size,
        },
    }
    if deck_profile:
        model.load_state_dict(initial_weights)
        result["deck_profile"] = _deck_profile(model, transitions, train_config)
    if profile:
        model.load_state_dict(initial_weights)
        optimizer = policy_optimizers(model, train_config.learning_rate)
        torch.manual_seed(seed + 1)
        profiler = cProfile.Profile()
        profiler.enable()
        update_policy(model, optimizer, runs, train_config)
        profiler.disable()
        stream = io.StringIO()
        pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats(
            "cumulative"
        ).print_stats(30)
        result["profile"] = stream.getvalue()
        result["profile_note"] = (
            "Profile run is instrumented separately; its timings are not comparable to training_seconds."
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument(
        "--rollout-device", choices=("cpu", "cuda", "mps"), default="cpu"
    )
    parser.add_argument(
        "--ante4", action="store_true", help="Red/White, Ante 4 rewards and objective"
    )
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--rollout-batch-size", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--engine-threads", type=int, default=1)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--parallel-ppo", action="store_true")
    parser.add_argument("--cache-ppo-inputs", action="store_true")
    parser.add_argument("--prefetch-ppo", action="store_true")
    parser.add_argument("--minibatch-size", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--deck-tokens", type=int, default=0)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="optional policy checkpoint to collect the fixed rollout batch",
    )
    parser.add_argument(
        "--profile", action="store_true", help="run a separate instrumented PPO update"
    )
    parser.add_argument(
        "--deck-profile",
        action="store_true",
        help="measure catalogue attention and legal action sensitivity after timing",
    )
    args = parser.parse_args()
    try:
        report = run_benchmark(
            episodes=args.episodes,
            seed=args.seed,
            horizon=args.horizon,
            rollout_batch_size=args.rollout_batch_size,
            repeats=args.repeats,
            threads=args.threads,
            ppo_epochs=args.ppo_epochs,
            parallel_ppo=args.parallel_ppo,
            cache_ppo_inputs=args.cache_ppo_inputs,
            prefetch_ppo=args.prefetch_ppo,
            minibatch_size=args.minibatch_size,
            model_config=ModelConfig(
                args.width, args.heads, args.depth, deck_tokens=args.deck_tokens
            ),
            checkpoint=args.checkpoint,
            profile=args.profile,
            deck_profile=args.deck_profile,
            device=args.device,
            ante4=args.ante4,
            rollout_device=args.rollout_device,
            engine_threads=args.engine_threads,
        )
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
