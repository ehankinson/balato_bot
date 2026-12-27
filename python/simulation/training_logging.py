import statistics
from dataclasses import asdict
from math import isclose, isfinite

from simulation.blind_advice import blind_examples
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
    track_entry=False,
    track_exploration=False,
    track_one_shot=False,
    track_advice=False,
    track_delayed_wins=False,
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
    if track_delayed_wins:
        summary["rollout/delayed_wins"] = sum(
            t.accepted
            and t.winning_hand_available
            and cleared_blind_kind(t.observation, t.next_observation, t.accepted) is None
            for t in transitions
        )
    if track_advice:
        forecasts = [
            (step.trace.blind_advice[0], result)
            for step, result in blind_examples(episodes)
        ]
        if forecasts:
            predicted, actual = zip(*forecasts)
            summary["advice/predicted"] = statistics.fmean(predicted)
            summary["advice/actual"] = statistics.fmean(actual)
            summary["advice/brier"] = statistics.fmean(
                (p - y) ** 2 for p, y in forecasts
            )
    if track_one_shot:
        opportunities = wins = 0
        for episode in episodes:
            available = False
            for step in episode.transitions:
                if not step.accepted:
                    continue
                # Count a game once, even if the same winner survives several actions.
                available = available or step.winning_hand_available
                if step.trace.command.kind == 2:
                    wins += int(
                        cleared_blind_kind(step.observation, step.next_observation, True) == 0
                    )
                    break
            opportunities += int(available)
        summary["rollout/one_shot_opportunities"] = opportunities
        summary["rollout/one_shot_wins"] = wins
        summary["rollout/one_shot_rate"] = wins / len(episodes)
    if track_exploration:
        double_skips = shops = 0
        for episode in episodes:
            skips = 0
            for step in episode.transitions:
                if not step.accepted:
                    continue
                skips += step.trace.command.kind == 1
                shops += cleared_blind_kind(step.observation, step.next_observation, True) in (0, 1)
            double_skips += skips == 2
        summary["rollout/double_skip_rate"] = double_skips / len(episodes)
        summary["rollout/shops_per_game"] = shops / len(episodes)
    if track_entry:
        summary["rollout/entry_rate"] = sum(
            t.accepted and t.trace.command.kind == 0 for t in transitions
        ) / len(episodes)
    for name, value in summary.items():
        writer.add_scalar(name, value, iteration)
    return summary


def format_iteration_summary(iteration, summary, *, show_mistakes=False):
    """Keep console output compact; detailed metrics remain in TensorBoard."""
    stopped = [
        f"{role} {summary[f'ppo/{role}_peak_kl']:.4f}"
        for role in ("shop", "blind")
        if summary.get(f"ppo/{role}_kl_stopped")
    ]
    kl_status = " | KL stop: " + ", ".join(stopped) if stopped else ""
    advice = (
        f"Blind odds: {summary['advice/predicted']:.1%} predicted, "
        f"{summary['advice/actual']:.1%} cleared | "
        if "advice/predicted" in summary else ""
    )
    delays = (
        f"Delayed wins: {summary['rollout/delayed_wins']} | "
        if "rollout/delayed_wins" in summary else ""
    )
    mistakes = (
        f"Missed plays: {summary['rollout/missed_winning_plays']} | "
        f"Broken wins: {summary['rollout/avoidable_discards']} | "
        if show_mistakes else ""
    )
    one_shot = (
        f"One-shot: {summary['rollout/one_shot_rate']:.1%} "
        f"({summary['rollout/one_shot_wins']} wins, "
        f"{summary['rollout/one_shot_opportunities']} opportunities) | "
        if "rollout/one_shot_rate" in summary else ""
    )
    exploration = (
        f"Skipped both: {summary['rollout/double_skip_rate']:.1%} | "
        f"Shops/game: {summary['rollout/shops_per_game']:.2f} | "
        if "rollout/double_skip_rate" in summary else ""
    )
    entry = (
        f"Entered: {summary['rollout/entry_rate']:.1%} | "
        if "rollout/entry_rate" in summary else ""
    )
    return (
        f"Iteration {iteration} | "
        f"Games: {summary['rollout/episodes']} | "
        f"Avg ante: {summary['rollout/average_ante']:.2f} | "
        f"Avg round: {summary['rollout/average_round']:.2f} | "
        f"{entry}{exploration}Success: {summary['rollout/win_rate']:.1%} | "
        f"Avg reward: {summary['rollout/average_reward']:.2f} | "
        f"{one_shot}{delays}{mistakes}{advice}Cleared blinds: {summary['rollout/cleared_blinds']} | "
        f"Actions/s: {summary['rollout/actions_per_second']:.1f} | "
        f"Rejected: {summary['rollout/rejected_attempts']} | "
        f"Avg actions/game: {summary['rollout/average_actions']:.1f} | "
        f"Total: {summary['timing/total_seconds']:.2f}s | "
        f"PPO updates: {summary['ppo/update_count']}{kl_status}"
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
