import argparse
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.tensorboard import SummaryWriter

import balatro_engine as engine
from simulation.agent import PairedPolicy, policy_optimizers
from simulation.hand_rehearsal import HandRehearsal, format_rehearsal_summary
from simulation.ppo import update_policy
from simulation.rollout_pool import RolloutPool
from simulation.training_config import TrainingConfig
from simulation.training_evaluation import (
    CheckpointHistory,
    evaluate_model,
    load_checkpoint,
    resume_latest_config,
)
from simulation.training_logging import (
    format_evaluation_summary,
    format_iteration_summary,
    write_evaluation_metrics,
    write_iteration_metrics,
)


def train(config, *, progress_callback=None):
    run_started = perf_counter()
    if config.prefetch_ppo:
        print(
            f"PPO prefetch | CPU preparation: 1 chunk ahead per specialist | Learner: {config.device}",
            flush=True,
        )
    if config.centralized_inference:
        print(
            f"Shared inference | Device: {config.device} | "
            f"Rust workers: {config.rollout_workers} | "
            f"Game batch: {config.rollout_batch_size}",
            flush=True,
        )
    torch.manual_seed(config.seed)
    model = PairedPolicy(config.model, config.limits).to(config.device)
    optimizer = policy_optimizers(model, config.learning_rate)
    start, evaluation, best_evaluation = 0, None, None
    rehearsal_state = None
    evaluation_success_streak = 0
    if config.resume_checkpoint:
        state = load_checkpoint(
            config.resume_checkpoint, model, optimizer, config.resume_optimizer
        )
        start = state.iterations_completed
        rehearsal_state = state.hand_rehearsal_state
        if (
            rehearsal_state
            and state.training_config.get("stop_after_ante") != config.stop_after_ante
        ):
            # The new curriculum needs a fresh fixed holdout; training replay stays useful.
            rehearsal_state = {**rehearsal_state, "heldout_entries": []}
        # Scores from another curriculum or evaluation seed set are not
        # comparable, even when its model weights are a valid starting point.
        evaluation_fields = (
            "small_blind_only",
            "boss_dataset",
            "boss_abilities",
            "stop_after_ante",
            "horizon",
            "max_consecutive_rejections",
            "decks",
            "stake",
            "evaluation_episodes",
            "evaluation_seed",
        )
        if all(
            state.training_config.get(name, False if name == "boss_abilities" else None)
            == getattr(config, name)
            for name in evaluation_fields
        ):
            evaluation = state.evaluation
            if all(
                state.training_config.get(name) == getattr(config, name)
                for name in ("early_stop_success_rate", "early_stop_evaluations")
            ):
                evaluation_success_streak = state.evaluation_success_streak
            if (
                Path(config.resume_checkpoint).resolve()
                == Path(config.checkpoint_path).resolve()
            ):
                best_evaluation = state.best_evaluation
        for policy_optimizer in optimizer.values():
            for group in policy_optimizer.param_groups:
                group["lr"] = config.learning_rate
    if config.hand_rehearsal_interval or config.fresh_evaluation_episodes:
        # A resumed run can use a different number of games per iteration.
        training_start = config.seed + start * config.episodes_per_update
        training_end = training_start + config.iterations * config.episodes_per_update
        evaluation_end = config.evaluation_seed + config.evaluation_episodes
        if config.fresh_evaluation_episodes and max(training_end, evaluation_end) > 2**63:
            raise ValueError("training and fixed seeds overlap the fresh evaluation range")
        if training_start < evaluation_end and config.evaluation_seed < training_end:
            raise ValueError(
                "training seed range overlaps the reserved evaluation games"
            )
    rehearsal = (
        HandRehearsal(model.policies["blind"], config, rehearsal_state)
        if config.hand_rehearsal_interval
        else None
    )
    checkpoints = CheckpointHistory(config, best_evaluation, evaluation_success_streak)
    env_options = {
        "max_consecutive_rejections": config.max_consecutive_rejections,
        "stake": getattr(engine.Stake, config.stake),
        "rewards": config.rewards,
        "stop_after_ante": config.stop_after_ante,
        "small_blind_only": config.small_blind_only,
        "boss_dataset": config.boss_dataset,
        "boss_abilities": config.boss_abilities,
    }

    def evaluate_current(*, fresh_seed=None):
        return evaluate_model(
            model,
            config.evaluation_episodes if fresh_seed is None else config.fresh_evaluation_episodes,
            config.evaluation_seed if fresh_seed is None else fresh_seed,
            config.horizon,
            batch_size=config.rollout_batch_size,
            decks=tuple(getattr(engine.Deck, name) for name in config.decks),
            randomize_seeds=fresh_seed is not None,
            pool=rollouts,
            holdout_callback=(
                rehearsal.capture_evaluation
                if rehearsal and fresh_seed is None
                and len(rehearsal.heldout_entries) < config.hand_rehearsal_holdout_capacity
                else None
            ),
            **env_options,
        )

    def evaluate_both(iteration):
        started = perf_counter()
        fixed = evaluate_current()
        seed = config.evaluation_seed + iteration
        fresh = evaluate_current(fresh_seed=seed) if config.fresh_evaluation_episodes else None
        elapsed = perf_counter() - started
        write_evaluation_metrics(writer, iteration, fixed)
        if fresh is not None:
            write_evaluation_metrics(writer, iteration, fresh, group="fresh_evaluation")
            wins = fresh.episodes - fresh.losses - fresh.truncations
            print(
                f"Fresh evaluation | Iteration: {iteration} | "
                f"Success: {fresh.win_rate:.1%} ({wins}/{fresh.episodes}) | "
                f"Sampler seed: {seed}",
                flush=True,
            )
        return fixed, elapsed

    completed = start
    save_needed = True
    final_save_seconds = 0.0
    with (
        RolloutPool(
            config.rollout_workers, config.model, config.limits,
            centralized=config.centralized_inference,
        ) as rollouts,
        SummaryWriter(config.tensorboard_log_dir) as writer,
    ):

        def rehearse(iteration):
            metrics = rehearsal.run(model.policies["blind"], iteration)
            for name, value in metrics.items():
                writer.add_scalar(f"hand_rehearsal/{name}", value, iteration)
            writer.flush()
            print(format_rehearsal_summary(iteration, metrics), flush=True)

        setup_seconds = perf_counter() - run_started
        writer.add_scalar("timing/setup_seconds", setup_seconds, start)
        try:
            if rehearsal is not None and rehearsal.pending_iteration is not None:
                pending = rehearsal.pending_iteration
                if pending != completed + 1:
                    raise ValueError(
                        "pending hand rehearsal does not match checkpoint iteration"
                    )
                save_needed = True
                evaluation = None
                if rehearsal.needs_holdout:
                    evaluate_current()
                rehearse(pending)
                completed = pending
            if (config.boss_dataset or config.model.use_hand_head) and (
                evaluation is None
                or (rehearsal is not None and rehearsal.needs_holdout)
            ):
                initial_started = perf_counter()
                evaluation, _ = evaluate_both(completed)
                writer.add_scalar(
                    "timing/initial_eval_seconds",
                    perf_counter() - initial_started,
                    completed,
                )
                initial_started = perf_counter()
                checkpoints.save(
                    model,
                    optimizer,
                    completed,
                    evaluation,
                    freshly_evaluated=True,
                    hand_rehearsal_state=rehearsal.state_dict() if rehearsal else None,
                )
                writer.add_scalar(
                    "timing/initial_save_seconds",
                    perf_counter() - initial_started,
                    completed,
                )
                save_needed = False
                print(
                    format_evaluation_summary(
                        completed,
                        evaluation,
                        config.evaluation_seed,
                        checkpoints.best_evaluation,
                    )
                    + " | Baseline",
                    flush=True,
                )
                if progress_callback is not None:
                    progress_callback(
                        completed, evaluation, checkpoints.best_evaluation, None
                    )
            for iteration in range(completed, start + config.iterations):
                if checkpoints.should_stop:
                    break
                iteration_started = perf_counter()
                # An interrupted PPO update may have changed weights without
                # advancing completed, so completion alone cannot track saves.
                save_needed = True
                seeds = [
                    config.seed + iteration * config.episodes_per_update + index
                    for index in range(config.episodes_per_update)
                ]
                decks = [
                    config.decks[
                        (iteration * config.episodes_per_update + index)
                        % len(config.decks)
                    ]
                    for index in range(config.episodes_per_update)
                ]
                rollout_started = perf_counter()
                episodes = rollouts.collect(
                    model,
                    seeds,
                    decks,
                    [config.stake] * len(seeds),
                    config.horizon,
                    config.rollout_batch_size,
                    config.max_consecutive_rejections,
                    config.rewards,
                    seed=config.seed + iteration * config.rollout_workers,
                    stop_after_ante=config.stop_after_ante,
                    small_blind_only=config.small_blind_only,
                    boss_dataset=config.boss_dataset,
                    boss_abilities=config.boss_abilities,
                )
                rollout_seconds = perf_counter() - rollout_started
                train_started = perf_counter()
                if rehearsal is not None:
                    rehearsal.capture(
                        episodes, seeds, decks, [config.stake] * len(seeds)
                    )
                    rehearsal.save_buffer(config.checkpoint_path, iteration + 1)
                # Once weights change, the previous evaluation no longer
                # describes this model, including interrupted updates.
                evaluation = None
                metrics = update_policy(model, optimizer, episodes, config)
                # update_policy's CPU metric reads synchronize optimizer work.
                next_iteration = iteration + 1
                rehearsal_due = rehearsal is not None and rehearsal.due(next_iteration)
                if rehearsal_due:
                    rehearse(next_iteration)
                completed = next_iteration
                train_seconds = perf_counter() - train_started
                eval_seconds = save_seconds = 0.0
                freshly_evaluated = False
                if completed % config.evaluation_interval == 0:
                    evaluation, eval_seconds = evaluate_both(completed)
                    checkpoints.record_evaluation(evaluation)
                    if config.early_stop_success_rate:
                        writer.add_scalar(
                            "evaluation/success_streak",
                            checkpoints.evaluation_success_streak,
                            completed,
                        )
                    freshly_evaluated = True
                snapshot = checkpoints.snapshot_due(completed)
                if freshly_evaluated or snapshot or rehearsal_due:
                    save_started = perf_counter()
                    checkpoints.save(
                        model,
                        optimizer,
                        completed,
                        evaluation,
                        freshly_evaluated=freshly_evaluated,
                        snapshot=snapshot,
                        hand_rehearsal_state=rehearsal.state_dict()
                        if rehearsal
                        else None,
                    )
                    save_seconds = perf_counter() - save_started
                    save_needed = False
                total_seconds = perf_counter() - iteration_started
                summary = write_iteration_metrics(
                    writer,
                    completed,
                    episodes,
                    metrics,
                    rollout_seconds,
                    train_seconds=train_seconds,
                    eval_seconds=eval_seconds,
                    save_seconds=save_seconds,
                    total_seconds=total_seconds,
                )
                # Release retained snapshots before collecting the next rollout.
                del episodes
                print(format_iteration_summary(completed, summary), flush=True)
                if freshly_evaluated:
                    print(
                        format_evaluation_summary(
                            completed,
                            evaluation,
                            config.evaluation_seed,
                            checkpoints.best_evaluation,
                        )
                        + (
                            f" | Target streak: {checkpoints.evaluation_success_streak}"
                            f"/{config.early_stop_evaluations}"
                            if config.early_stop_success_rate
                            else ""
                        ),
                        flush=True,
                    )
                if progress_callback is not None:
                    progress_callback(
                        completed, evaluation, checkpoints.best_evaluation, summary
                    )
            if checkpoints.should_stop:
                print(
                    f"Training stopped at iteration {completed}: "
                    f"{checkpoints.evaluation_success_streak} consecutive evaluations "
                    f"at or above {config.early_stop_success_rate:.1%} success; checkpoint saved.",
                    flush=True,
                )
        except KeyboardInterrupt:
            print("Training interrupted; saving current state")
        finally:
            if save_needed:
                save_started = perf_counter()
                checkpoints.save(
                    model,
                    optimizer,
                    completed,
                    evaluation,
                    hand_rehearsal_state=rehearsal.state_dict() if rehearsal else None,
                )
                final_save_seconds = perf_counter() - save_started
            writer.add_scalar(
                "timing/final_save_seconds", final_save_seconds, completed
            )
    run_seconds = perf_counter() - run_started
    print(
        f"Train call | Total: {run_seconds:.2f}s (excludes process startup and this summary)",
        flush=True,
    )
    return model


def main():
    parser = argparse.ArgumentParser(description="Train the Balatro PPO policy")
    parser.add_argument(
        "--resume-latest",
        action="store_true",
        help="resume output weights/optimizer and finish the originally configured update budget",
    )
    args = parser.parse_args()
    config = TrainingConfig.from_env()
    if args.resume_latest:
        config = resume_latest_config(config)
    train(config)


if __name__ == "__main__":
    main()
