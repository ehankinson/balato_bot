import argparse
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.tensorboard import SummaryWriter

import balatro_engine as engine
from simulation.agent import PairedPolicy, policy_optimizers
from simulation.hand_recognition import (
    collect_examples,
    report_recognition,
    report_selection,
)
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
    if config.branch_interval:
        from simulation.branches import collect_comparisons, update_branches

        if not hasattr(engine.GameBatch, "resample_futures"):
            raise RuntimeError("Rebuild balatro_engine before starting branch training")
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
    evaluation_success_streak = 0
    if config.resume_checkpoint:
        state = load_checkpoint(
            config.resume_checkpoint, model, optimizer, config.resume_optimizer
        )
        start = state.iterations_completed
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
    if config.fresh_evaluation_episodes:
        # A resumed run can use a different number of games per iteration.
        training_start = config.seed + start * config.episodes_per_update
        training_end = training_start + config.iterations * config.episodes_per_update
        evaluation_end = config.evaluation_seed + config.evaluation_episodes
        if max(training_end, evaluation_end) > 2**63:
            raise ValueError("training and fixed seeds overlap the fresh evaluation range")
        if training_start < evaluation_end and config.evaluation_seed < training_end:
            raise ValueError(
                "training seed range overlaps the reserved evaluation games"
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
        setup_seconds = perf_counter() - run_started
        writer.add_scalar("timing/setup_seconds", setup_seconds, start)
        try:
            if (config.boss_dataset or config.model.use_hand_head) and evaluation is None:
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
                groups = None
                if config.branch_interval and (iteration + 1) % config.branch_interval == 0:
                    groups = collect_comparisons(
                        model, rollouts, episodes, seeds, decks, config, iteration + 1
                    )
                    simulation_seconds = perf_counter() - train_started
                # Once weights change, the previous evaluation no longer
                # describes this model, including interrupted updates.
                evaluation = None
                if config.hand_recognition_weight:
                    examples = collect_examples(
                        episodes, seeds, decks, config.stake,
                        winning_selection=bool(config.winning_selection_weight),
                    )
                    if (iteration + 1) % config.evaluation_interval == 0 or iteration == start:
                        report_recognition(model.policies["blind"], examples, writer, iteration + 1)
                        if config.winning_selection_weight:
                            report_selection(examples, writer, iteration + 1)
                    metrics = update_policy(model, optimizer, episodes, config, examples)
                    del examples
                else:
                    metrics = update_policy(model, optimizer, episodes, config)
                if groups is not None:
                    update_branches(
                        model, groups, optimizer, config, writer, iteration + 1, simulation_seconds
                    )
                # update_policy's CPU metric reads synchronize optimizer work.
                completed = iteration + 1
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
                if freshly_evaluated or snapshot:
                    save_started = perf_counter()
                    checkpoints.save(
                        model,
                        optimizer,
                        completed,
                        evaluation,
                        freshly_evaluated=freshly_evaluated,
                        snapshot=snapshot,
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
                    track_entry=config.small_blind_only and config.rewards.small_blind_entry is not None,
                    track_exploration=bool(config.rewards.optional_blind_entry),
                    track_one_shot=config.small_blind_only and bool(config.rewards.delayed_win),
                    track_advice=config.model.use_blind_advice,
                    track_delayed_wins=config.rewards.delayed_win != 0,
                )
                # Release retained snapshots before collecting the next rollout.
                del episodes
                print(
                    format_iteration_summary(
                        completed,
                        summary,
                        show_mistakes=config.rewards.mistake_limit > 0,
                    ),
                    flush=True,
                )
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
