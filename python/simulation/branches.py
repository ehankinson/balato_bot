"""Matched one-decision continuations for paired policies."""

import heapq
import random
from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import balatro_engine as engine
from simulation.agent import ROLES, decision_owner
from simulation.boss_curriculum import observation_digest
from simulation.decoder import (
    ActionTrace,
    Command,
    decode_action,
    decode_agent_batch,
    evaluate_actions,
    pack_commands,
)
from simulation.env import BatchEnv, GameEnv
from simulation.policy_actions import action_kind_mask


@dataclass(frozen=True)
class Position:
    seed: int
    deck: str
    prefix: tuple[Command, ...]
    digest: str


@dataclass
class Comparison:
    observation: dict
    traces: list[ActionTrace]
    wins: list[int]
    completed: int
    predictions: list[float]


def _candidates(model, game, observation, limit):
    """Include greedy play, then distinct kinds before filling in alternative sources/hands."""
    policy = model.policy_for(observation)
    output, _ = model.decision_output(policy, [observation])
    kinds = np.flatnonzero(action_kind_mask(observation))
    ranked = sorted(
        map(int, kinds), key=lambda k: float(output.action_logits[0, k]), reverse=True
    )
    # Reserve room for playing and discarding over optional inventory management.
    priority = (2, 3, 7, 4, 6, 12)
    order = dict.fromkeys([ranked[0], *(k for k in priority if k in ranked), *ranked])
    frontier = []
    traces = {}

    def expand(forced):
        path = []
        probability = 1.0

        def choose(probs, mask):
            nonlocal probability
            depth = len(path)
            if depth < len(forced):
                index = forced[depth]
            else:
                index = int(probs.argmax())
                if forced[0] not in (15, 16):
                    for i in np.flatnonzero(mask):
                        if i != index:
                            heapq.heappush(
                                frontier,
                                (-probability * float(probs[i]), (*path, int(i))),
                            )
            path.append(index)
            probability *= float(probs[index])
            return index

        trace = decode_action(policy, output, game, observation, select=choose).trace
        if trace.source_known:
            traces.setdefault(trace.command, trace)

    for kind in order:
        if len(traces) == limit:
            break
        if kind not in (15, 16) or kind == ranked[0]:
            expand((kind,))
            if kind == 7 and limit >= 5:
                # Different packs can lead to very different outcomes.
                for source in np.flatnonzero(
                    game.action_constraints(engine.Action.BuyPack)["source_mask"]
                ):
                    if len(traces) < limit:
                        expand((7, int(source)))
    # Several pointer paths can mean the same discard. Bound duplicate expansion.
    for _ in range(4 * limit):
        if len(traces) == limit or not frontier:
            break
        expand(heapq.heappop(frontier)[1])
    return list(traces.values())


@torch.no_grad()
def compare_position(model, position, config, seed):
    """Replay one public decision, force each candidate once, then play normally."""
    rng = random.Random(seed)
    deck = getattr(engine.Deck, position.deck)
    stake = getattr(engine.Stake, config.stake)
    options = {
        "horizon": config.horizon,
        "max_consecutive_rejections": config.max_consecutive_rejections,
        "rewards": config.rewards,
        "stop_after_ante": config.stop_after_ante,
    }
    root = GameEnv(deck=deck, stake=stake, **options)
    root.reset(position.seed)
    for command in position.prefix:
        if not root.step(command).accepted:
            raise RuntimeError("branch replay rejected a recorded command")
    observation = root.observation
    if root.done or observation_digest(observation) != position.digest:
        raise RuntimeError("branch replay diverged from the training position")
    traces = _candidates(model, root.game, observation, config.branch_actions)
    if len(traces) < 2:
        return None

    # Record predictions from the rollout weights before generating any labels.
    policy = model.policy_for(observation)
    observations = [observation] * len(traces)
    predictions = []
    for start, stop in policy.chunk_bounds(observations):
        output, _ = model.decision_output(policy, observations[start:stop])
        commands = [t.command for t in traces[start:stop]]
        predictions.extend(
            policy.action_win_logits(output, commands).sigmoid().tolist()
        )

    size = len(traces) * config.branch_futures
    env = BatchEnv([position.seed] * size, [deck] * size, [stake] * size, **options)
    for command in position.prefix:
        results = env.step(pack_commands([command] * size)).results
        if not all(result.accepted for result in results):
            raise RuntimeError("batch branch replay rejected a recorded command")
    # Match future engine seeds across alternatives within each repetition.
    futures = [rng.getrandbits(64) for _ in range(config.branch_futures)]
    env.games.resample_futures(np.asarray(futures * len(traces), dtype=np.uint64))
    forced = [trace.command for trace in traces for _ in range(config.branch_futures)]
    results = env.step(pack_commands(forced)).results
    if not all(result.accepted for result in results):
        raise RuntimeError("branch candidate rejected by engine")
    outcomes = [result.end_reason for result in results]
    while env.active.any():
        decoded, _ = decode_agent_batch(
            model, env.games, env.snapshots, env.active, stochastic=False
        )
        for i, result in enumerate(env.step(decoded.commands).results):
            if result is not None:
                if not result.accepted and decoded.traces[i].source_known:
                    raise RuntimeError("branch continuation rejected a legal command")
                outcomes[i] = result.end_reason
    # Drop the whole paired repetition if any alternative was truncated.
    matrix = np.asarray(outcomes).reshape(len(traces), config.branch_futures)
    valid = np.isin(matrix, ["win", "loss"]).all(axis=0)
    wins = (matrix[:, valid] == "win").sum(axis=1).tolist()
    return Comparison(observation, traces, wins, int(valid.sum()), predictions)


def sample_positions(episodes, seeds, decks, config, rng):
    """One decision per visited blind and shop, sampled only from this rollout."""
    groups = {role: [] for role in ROLES}
    for episode, seed, deck in zip(episodes, seeds, decks, strict=True):
        stages = defaultdict(list)
        for i, step in enumerate(episode.transitions):
            if not step.accepted:
                break
            obs = step.observation
            phase = int(obs["run.cat"][0])
            if phase == 1 and step.trace.command.kind in (2, 3):
                role = "blind"
            elif phase == 2 and obs["action_kinds"][12]:
                role = "shop"
            else:
                continue
            stages[role, int(obs["run.counts"][1])].append(i)
        for (role, _), indices in stages.items():
            # Cover the opening inventory as well as subsequent purchases.
            i = (
                indices[0]
                if role == "shop" and rng.random() < 0.5
                else rng.choice(indices)
            )
            groups[role].append((seed, deck, episode.transitions, i))
    jobs = []
    for entries in groups.values():
        for seed, deck, steps, i in rng.sample(
            entries, min(len(entries), config.branch_positions_per_role)
        ):
            position = Position(
                seed,
                deck,
                tuple(t.trace.command for t in steps[:i]),
                observation_digest(steps[i].observation),
            )
            jobs.append((position, rng.getrandbits(63)))
    return jobs


def collect_comparisons(model, pool, episodes, seeds, decks, config, iteration):
    rng = random.Random(config.seed + iteration)
    jobs = sample_positions(episodes, seeds, decks, config, rng)
    groups = {role: [] for role in ROLES}
    was_training = model.training
    model.eval()
    try:
        for result in pool.compare_positions(model, jobs, config):
            if result is not None:
                groups[decision_owner(result.observation)].append(result)
    finally:
        model.train(was_training)
    return groups


def learn_comparisons(model, role, comparisons, optimizer, config):
    """Fit action probabilities and prefer better continuations, once per role."""
    policy = model.policies[role]
    usable = [r for r in comparisons if r.completed]
    if not usable:
        return {}
    optimizer.zero_grad(set_to_none=True)
    errors, preferences, correct = [], [], []
    for result in usable:
        # Keep each comparison intact, even under a small attention budget.
        traces = result.traces
        observations = [result.observation] * len(traces)
        logs, logits = [], []
        for start, stop in policy.chunk_bounds(observations):
            output, _ = model.decision_output(policy, observations[start:stop])
            chunk = traces[start:stop]
            logs.append(evaluate_actions(policy, output, chunk)[0])
            logits.append(policy.action_win_logits(output, [t.command for t in chunk]))
        logs, logits = torch.cat(logs), torch.cat(logits)
        rates = logits.new_tensor(result.wins) / result.completed
        prediction = F.binary_cross_entropy_with_logits(logits, rates)
        # Each unequal pair contributes once. Ties teach the value head only.
        gaps = (rates[:, None] - rates[None, :]).clamp_min(0)
        pairs = len(traces) * (len(traces) - 1) // 2
        preference = (
            (gaps * F.softplus(logs[None, :] - logs[:, None])).sum() / pairs
            if max(result.wins) != min(result.wins)
            else logits.new_zeros(())
        )
        loss = (
            (prediction + preference)
            * (result.completed / config.branch_futures)
            / len(usable)
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite branch loss")
        loss.backward()
        errors.append(
            float((rates.new_tensor(result.predictions) - rates).abs().mean())
        )
        preferences.append(float(preference.detach()))
        if max(result.wins) != min(result.wins):
            correct.append(
                result.wins[int(np.argmax(result.predictions))] == max(result.wins)
            )
    norm = torch.nn.utils.clip_grad_norm_(
        policy.parameters(), config.max_gradient_norm, error_if_nonfinite=True
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    metrics = {
        "gradient_norm": float(norm),
        "prediction_mae": float(np.mean(errors)),
        "preference_loss": float(np.mean(preferences)),
    }
    if correct:
        metrics["predicted_best"] = float(np.mean(correct))
    return metrics


def update_branches(model, groups, optimizers, config, writer, iteration, seconds):
    started = perf_counter()
    report = []
    for role, group in groups.items():
        metrics = learn_comparisons(model, role, group, optimizers[role], config)
        alternatives = sum(max(r.wins) > r.wins[0] for r in group)
        simulations = sum(len(r.traces) * config.branch_futures for r in group)
        valid = sum(r.completed * len(r.traces) for r in group)
        metrics.update(
            comparisons=len(group),
            simulations=simulations,
            usable=valid,
            alternative_ahead=alternatives,
        )
        for name, value in metrics.items():
            writer.add_scalar(f"branch/{role}/{name}", value, iteration)
        error = f"{metrics['prediction_mae']:.1%}" if valid else "n/a"
        report.append(
            f"{role} {len(group)} positions, {alternatives} alternatives ahead, "
            f"{valid}/{simulations} usable, win prediction MAE {error}"
        )
    seconds += perf_counter() - started
    writer.add_scalar("timing/branch_seconds", seconds, iteration)
    print(
        f"Branches | Iteration {iteration} | {' | '.join(report)} | {seconds:.2f}s",
        flush=True,
    )
