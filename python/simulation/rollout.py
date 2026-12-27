"""Retained variable-length snapshots and exact conditional decoding traces."""

from dataclasses import dataclass, replace

import torch

from simulation.decoder import ActionTrace, decode_action


@dataclass(frozen=True)
class Transition:
    observation: dict
    next_observation: dict
    trace: ActionTrace
    old_log_prob: float
    old_value: float
    reward: float
    accepted: bool
    terminated: bool
    truncated: bool
    error: str | None
    completed_blind_score: int | None
    completed_blind_target: int | None
    winning_hand_available: bool = False
    strong_hand_available: bool = False


@dataclass(frozen=True)
class Episode:
    transitions: tuple[Transition, ...]
    bootstrap_value: float
    end_reason: str
    accepted_commands: int

    @property
    def final_observation(self):
        return self.transitions[-1].next_observation

    @property
    def ante_eight_cleared(self):
        # A later endless-mode loss must not erase the earlier milestone.
        # Simultaneous loss/success flags still give loss precedence.
        return any(
            bool(step.next_observation["run.flags"][1])
            and not bool(step.next_observation["run.flags"][0])
            for step in self.transitions
        )


def collect_episode(model, env, seed, stochastic=True):
    observation = env.reset(seed)
    transitions = []
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            while not env.done:
                policy = model.policy_for(observation)
                output, messages = model.decision_output(policy, [observation])
                decoded = decode_action(
                    policy, output, env.game, observation, stochastic
                )
                if messages:
                    decoded.trace = replace(decoded.trace, blind_advice=messages[0])
                result = env.step(decoded.trace.command)
                if not result.accepted and decoded.trace.source_known:
                    raise RuntimeError(
                        f"Rust rejected a guaranteed-legal decoded command: {result.error}"
                    )
                transitions.append(
                    Transition(
                        observation,
                        result.observation,
                        decoded.trace,
                        float(decoded.log_prob),
                        float(output.value[0]),
                        result.reward,
                        result.accepted,
                        result.terminated,
                        result.truncated,
                        result.error,
                        result.completed_blind_score,
                        result.completed_blind_target,
                        result.winning_hand_available,
                        result.strong_hand_available,
                    )
                )
                observation = result.observation
            bootstrap = (
                0.0 if result.terminated else float(model.values([observation])[0])
            )
    finally:
        model.train(was_training)
    return Episode(
        tuple(transitions), bootstrap, result.end_reason, env.accepted_commands
    )


def collect_episodes(model, env, stochastic=True, *, pending_seeds=()):
    """Advance live slots together. Finished observations survive until explicit reset."""
    from simulation.decoder import decode_agent_batch

    transitions = [[] for _ in env.states]
    # Game IDs stay in seed order even when a shorter game frees its slot first.
    game_ids = list(range(len(env.states)))
    completed = [None] * (len(env.states) + len(pending_seeds))
    cursor = 0
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            while env.active.any():
                observations = env.snapshots
                active = env.active
                decoded, values = decode_agent_batch(
                    model, env.games, observations, active, stochastic
                )
                # Transfer statistics together, rather than reading a GPU scalar per slot.
                stats = (
                    torch.stack((decoded.log_probs, values), -1).detach().cpu().numpy()
                )
                results = env.step(decoded.commands)
                for index, result in enumerate(results.results):
                    if result is None:
                        continue
                    trace = decoded.traces[index]
                    if not result.accepted and trace.source_known:
                        raise RuntimeError(
                            f"Rust rejected a guaranteed-legal decoded command: {result.error}"
                        )
                    transitions[index].append(
                        Transition(
                            observations[index],
                            result.observation,
                            trace,
                            float(stats[index, 0]),
                            float(stats[index, 1]),
                            result.reward,
                            result.accepted,
                            result.terminated,
                            result.truncated,
                            result.error,
                            result.completed_blind_score,
                            result.completed_blind_target,
                            result.winning_hand_available,
                            result.strong_hand_available,
                        )
                    )
                finished = [
                    index
                    for index, result in enumerate(results.results)
                    if result is not None and (result.terminated or result.truncated)
                ]
                truncated = [
                    index for index in finished if results.results[index].truncated
                ]
                bootstrap = {}
                if truncated:
                    values = (
                        model.values([env.snapshots[index] for index in truncated])
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    bootstrap = dict(zip(truncated, values.tolist()))
                for index in finished:
                    completed[game_ids[index]] = Episode(
                        tuple(transitions[index]),
                        bootstrap.get(index, 0.0),
                        results.results[index].end_reason,
                        env.states[index].accepted_commands,
                    )
                if finished and cursor < len(pending_seeds):
                    refill = finished[: len(pending_seeds) - cursor]
                    env.reset(refill, pending_seeds[cursor : cursor + len(refill)])
                    for index in refill:
                        game_ids[index] = len(env.states) + cursor
                        transitions[index] = []
                        cursor += 1
    finally:
        model.train(was_training)
    return completed


def collect_runs(
    model,
    seeds,
    decks,
    stakes,
    horizon,
    batch_size=16,
    max_consecutive_rejections=32,
    rewards=None,
    stochastic=True,
    *,
    stop_after_ante=1,
    small_blind_only=False,
    boss_dataset=None,
    boss_abilities=False,
    boss_split="train",
    engine_threads=1,
):
    from simulation.env import BatchEnv

    if batch_size <= 0:
        raise ValueError("rollout batch size must be positive")
    if not (len(seeds) == len(decks) == len(stakes)):
        raise ValueError("run configuration lengths differ")
    # Rust resets keep each slot's original deck and stake. Mixed rules
    # therefore use fixed waves. Evaluation keeps fixed batch boundaries too.
    refill = (
        engine_threads > 1
        and stochastic
        and len(seeds) > batch_size
        and all(d == decks[0] for d in decks)
        and all(s == stakes[0] for s in stakes)
    )
    episodes = []
    for start in range(0, len(seeds), batch_size):
        stop = start + batch_size
        env = BatchEnv(
            seeds[start:stop],
            decks[start:stop],
            stakes[start:stop],
            horizon,
            max_consecutive_rejections,
            rewards,
            engine_threads=engine_threads,
            stop_after_ante=stop_after_ante,
            small_blind_only=small_blind_only,
            boss_dataset=boss_dataset,
            boss_abilities=boss_abilities,
            boss_split=boss_split,
        )
        if refill:
            return collect_episodes(model, env, stochastic, pending_seeds=seeds[stop:])
        episodes.extend(collect_episodes(model, env, stochastic))
    return episodes
