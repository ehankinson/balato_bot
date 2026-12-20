import statistics
from dataclasses import asdict
from math import isclose, isfinite

from simulation.reward import cleared_blind_kind


def _quartiles(values):
    if not values:
        return 0.0, 0.0, 0.0
    if len(values) == 1:
        return float(values[0]), float(values[0]), float(values[0])
    return tuple(
        float(q) for q in statistics.quantiles(values, n=4, method="inclusive")
    )


def write_iteration_metrics(
    writer,
    iteration,
    episodes,
    metrics,
    rollout_seconds,
    *,
    train_seconds,
    eval_seconds,
    save_seconds,
    total_seconds,
):
    """Log rollout-only throughput and iteration time through evaluation/save.

    Total includes iteration preparation and evaluation logging, but excludes
    this metrics write, console output, setup, and any final checkpoint save.
    """
    if not isfinite(rollout_seconds) or rollout_seconds <= 0:
        raise ValueError("rollout_seconds must be finite and positive")
    timings = {
        "train_seconds": train_seconds,
        "eval_seconds": eval_seconds,
        "save_seconds": save_seconds,
        "total_seconds": total_seconds,
    }
    for name, seconds in timings.items():
        if not isfinite(seconds) or seconds < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    stage_seconds = rollout_seconds + train_seconds + eval_seconds + save_seconds
    if total_seconds < stage_seconds and not isclose(total_seconds, stage_seconds):
        raise ValueError("total_seconds must include rollout, train, eval, and save")
    accepted_commands = sum(episode.accepted_commands for episode in episodes)
    transitions = [
        transition for episode in episodes for transition in episode.transitions
    ]
    cleared_scores, death_percents = [], []
    for episode in episodes:
        for index, transition in enumerate(episode.transitions):
            score = transition.completed_blind_score
            if score is None:
                continue
            final = index == len(episode.transitions) - 1
            if not (final and episode.end_reason == "loss"):
                cleared_scores.append(score)
                continue
            target = transition.completed_blind_target
            if target is None or target <= 0:
                raise ValueError("a completed death blind must have a positive target")
            death_percents.append(100 * score / target)
    summary = {
        "rollout/cleared_blinds": len(cleared_scores),
        "rollout/median_cleared_blind_score": (
            float(statistics.median(cleared_scores)) if cleared_scores else 0.0
        ),
        "rollout/death_blinds": len(death_percents),
        **dict(
            zip(
                (
                    "rollout/death_blind_percent_p25",
                    "rollout/death_blind_percent_median",
                    "rollout/death_blind_percent_p75",
                ),
                _quartiles(death_percents),
            )
        ),
        "rollout/episodes": len(episodes),
        "rollout/average_ante": sum(
            int(episode.final_observation["run.counts"][0]) for episode in episodes
        )
        / len(episodes),
        "rollout/average_round": sum(
            int(episode.final_observation["run.counts"][1]) for episode in episodes
        )
        / len(episodes),
        "rollout/average_actions": accepted_commands / len(episodes),
        "rollout/accepted_commands": accepted_commands,
        "rollout/seconds": rollout_seconds,
        "rollout/actions_per_second": accepted_commands / rollout_seconds,
        "rollout/valid_action_rate": accepted_commands / len(transitions),
        "rollout/rejected_attempts": sum(
            not transition.accepted for transition in transitions
        ),
        "rollout/wins": sum(episode.end_reason == "win" for episode in episodes),
        "rollout/win_rate": sum(episode.end_reason == "win" for episode in episodes)
        / len(episodes),
        "rollout/losses": sum(episode.end_reason == "loss" for episode in episodes),
        "rollout/truncations": sum(
            episode.transitions[-1].truncated for episode in episodes
        ),
        "rollout/ante_eight_rate": sum(
            episode.ante_eight_cleared for episode in episodes
        )
        / len(episodes),
        "rollout/avoidable_discards": sum(
            t.winning_hand_available and t.accepted and t.trace.command.kind == 3
            for t in transitions
        ),
        "rollout/missed_winning_plays": sum(
            t.winning_hand_available
            and t.accepted
            and t.trace.command.kind == 2
            and cleared_blind_kind(t.observation, t.next_observation, t.accepted)
            is None
            for t in transitions
        ),
        "rollout/strong_hand_discards": sum(
            t.strong_hand_available and t.accepted and t.trace.command.kind == 3
            for t in transitions
        ),
        "rollout/average_reward": sum(transition.reward for transition in transitions)
        / len(episodes),
        **{f"ppo/{key}": value for key, value in asdict(metrics).items()},
        **{f"timing/{key}": value for key, value in timings.items()},
    }
    for name, value in summary.items():
        writer.add_scalar(name, value, iteration)
    return summary


def format_iteration_summary(iteration, summary):
    """Keep console output compact; detailed metrics remain in TensorBoard."""
    return (
        f"Iteration {iteration} | "
        f"Games: {summary['rollout/episodes']} | "
        f"Avg ante: {summary['rollout/average_ante']:.2f} | "
        f"Avg round: {summary['rollout/average_round']:.2f} | "
        f"Success: {summary['rollout/win_rate']:.1%} | "
        f"Avg reward: {summary['rollout/average_reward']:.2f} | "
        f"Cleared blinds: {summary['rollout/cleared_blinds']} | "
        f"Actions/s: {summary['rollout/actions_per_second']:.1f} | "
        f"Rejected: {summary['rollout/rejected_attempts']} | "
        f"Avg actions/game: {summary['rollout/average_actions']:.1f} | "
        f"Total: {summary['timing/total_seconds']:.2f}s | "
        f"PPO updates: {summary['ppo/update_count']}"
    )


def write_evaluation_metrics(writer, iteration, evaluation, *, group="evaluation"):
    for name, value in asdict(evaluation).items():
        writer.add_scalar(f"{group}/{name}", value, iteration)
    writer.add_scalar(f"{group}/win_rate", evaluation.win_rate, iteration)
    writer.flush()


def format_evaluation_summary(iteration, evaluation, seed, best=None):
    wins = evaluation.episodes - evaluation.losses - evaluation.truncations
    best_text = f"{best.win_rate:.1%}" if best is not None else "N/A"
    return (
        f"Evaluation | Iteration: {iteration} | Games: {evaluation.episodes} | "
        f"Success: {evaluation.win_rate:.1%} ({wins}/{evaluation.episodes}) | "
        f"Ante 1 cleared: {evaluation.ante1_clear_rate:.1%} | "
        f"Losses: {evaluation.losses} | Cutoffs: {evaluation.truncations} | "
        f"Seed: {seed} | Actions: deterministic | Best: {best_text}"
    )
