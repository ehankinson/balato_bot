"""Reproducible CPU PPO training benchmark over one frozen rollout batch."""

import argparse
import cProfile
import io
import json
import pstats
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

import balatro_engine as engine
from simulation.decoder import ACTION_NAMES
from simulation.policy import ModelConfig
from simulation.agent import PairedPolicy, policy_optimizers, decision_owner, ROLES
from simulation.ppo import update_policy
from simulation.rollout import collect_runs
from simulation.training_config import TrainingConfig
from simulation.training_evaluation import load_policy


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
    minibatch_size=64,
    model_config=None,
    checkpoint=None,
    profile=False,
):
    """Collect once, then time equivalent PPO updates from the same initial state."""
    positive = {
        "episodes": episodes,
        "horizon": horizon,
        "rollout_batch_size": rollout_batch_size,
        "repeats": repeats,
        "threads": threads,
        "ppo_epochs": ppo_epochs,
        "minibatch_size": minibatch_size,
    }
    invalid = [name for name, value in positive.items() if value <= 0]
    if invalid:
        raise ValueError(f"must be positive: {', '.join(invalid)}")
    if not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    config = model_config or ModelConfig()
    model = PairedPolicy(config)
    if checkpoint is not None:
        model = load_policy(checkpoint, device="cpu")
        config = model.config
    initial_weights = deepcopy(model.state_dict())

    started = perf_counter()
    runs = collect_runs(
        model,
        [seed + index for index in range(episodes)],
        [
            getattr(engine.Deck, ("Red", "Magic", "Painted")[index % 3])
            for index in range(episodes)
        ],
        [engine.Stake.White] * episodes,
        horizon,
        rollout_batch_size,
        stochastic=True,
    )
    rollout_seconds = perf_counter() - started
    transitions = [transition for episode in runs for transition in episode.transitions]
    if not transitions:
        raise ValueError("rollout produced no transitions")

    train_config = TrainingConfig(
        iterations=1,
        episodes_per_update=episodes,
        rollout_batch_size=rollout_batch_size,
        ppo_epochs=ppo_epochs,
        parallel_ppo=parallel_ppo,
        minibatch_size=minibatch_size,
        horizon=horizon,
        seed=seed,
    )
    action_counts = {name: 0 for name in ACTION_NAMES}
    for transition in transitions:
        action_counts[ACTION_NAMES[transition.trace.command.kind]] += 1

    durations, update_counts = [], []
    for _ in range(repeats):
        model.load_state_dict(initial_weights)
        optimizer = policy_optimizers(model, train_config.learning_rate)
        torch.manual_seed(seed + 1)
        started = perf_counter()
        metrics = update_policy(model, optimizer, runs, train_config)
        durations.append(perf_counter() - started)
        update_counts.append(metrics.update_count)

    result = {
        "seed": seed,
        "episodes_requested": episodes,
        "episode_count": len(runs),
        "transition_count": len(transitions),
        "rollout_seconds": rollout_seconds,
        "training_seconds": durations,
        "median_training_seconds": median(durations),
        "ppo_update_counts": update_counts,
        "expected_ppo_updates_per_repeat": ppo_epochs
        * sum(
            (sum(decision_owner(t.observation) == role for t in transitions)
             + minibatch_size - 1) // minibatch_size
            for role in ROLES
        ),
        "action_kind_counts": action_counts,
        "model_config": asdict(config),
        "torch_threads": torch.get_num_threads(),
        "torch_version": torch.__version__,
        "device": "cpu",
        "workload": {
            "decks": ["Red", "Magic", "Painted"],
            "stake": "White",
            "horizon": horizon,
            "rollout_batch_size": rollout_batch_size,
            "ppo_epochs": ppo_epochs,
            "parallel_ppo": parallel_ppo,
            "minibatch_size": minibatch_size,
        },
    }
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
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--rollout-batch-size", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--parallel-ppo", action="store_true")
    parser.add_argument("--minibatch-size", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="optional policy checkpoint to collect the fixed rollout batch",
    )
    parser.add_argument(
        "--profile", action="store_true", help="run a separate instrumented PPO update"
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
            minibatch_size=args.minibatch_size,
            model_config=ModelConfig(args.width, args.heads, args.depth),
            checkpoint=args.checkpoint,
            profile=args.profile,
        )
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
