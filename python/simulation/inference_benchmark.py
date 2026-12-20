"""Compare warmed, complete actions on identical Rust states across devices."""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

import balatro_engine as engine
from simulation.decoder import decode_agent_batch
from simulation.env import BatchEnv
from simulation.reward import ANTE4_REWARDS
from simulation.training_evaluation import load_policy


def require_device(device):
    if device == "cuda" and torch.cuda.is_available():
        return
    if device == "mps" and torch.backends.mps.is_available():
        return
    if device != "cpu":
        raise ValueError(f"device unavailable: {device}")


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _commands(agent, env, stochastic):
    action, values = decode_agent_batch(
        agent, env.games, env.snapshots, env.active, stochastic
    )
    # The production rollout also transfers the statistics needed by PPO.
    torch.stack((action.log_probs, values), -1).cpu()
    return action.commands


@torch.no_grad()
def benchmark_decisions(model, device, sizes, steps=(4, 27), repeats=5, seed=12345):
    """Advance with a seeded CPU reference. Time greedy decoding without stepping."""
    require_device(device)
    if not sizes or min(sizes) < 1 or repeats < 1 or not steps or min(steps) < 0:
        raise ValueError("sizes and repeats must be positive and steps nonnegative")
    if not 0 <= seed <= 2**64 - max(sizes):
        raise ValueError("seed range must fit in unsigned 64-bit integers")
    if next(model.parameters()).device.type != "cpu" or model.training:
        raise ValueError("reference must be a CPU policy in evaluation mode")
    models = {"cpu": model}
    if device != "cpu":
        models[device] = deepcopy(model).to(device)
    results = []
    for size in sizes:
        torch.manual_seed(seed)
        env = BatchEnv(
            list(range(seed, seed + size)),
            [engine.Deck.Red] * size,
            [engine.Stake.White] * size,
            rewards=ANTE4_REWARDS,
            stop_after_ante=4,
        )
        for step in range(max(steps) + 1):
            if not env.active.any():
                break
            if step in steps:
                active = int(env.active.sum())
                for name, agent in models.items():
                    commands = _commands(agent, env, False)
                    if name == "cpu":
                        reference = commands
                    synchronize(name)
                    times = []
                    for _ in range(repeats):
                        start = perf_counter()
                        _commands(agent, env, False)
                        synchronize(name)
                        times.append(perf_counter() - start)
                    seconds = median(times)
                    results.append(
                        {
                            "games": size,
                            "step": step,
                            "active": active,
                            "device": name,
                            "median_ms": seconds * 1000,
                            "decisions_per_second": active / seconds,
                            "matches_cpu": bool(np.array_equal(commands, reference)),
                        }
                    )
            if step < max(steps):
                env.step(_commands(model, env, True))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), required=True)
    parser.add_argument(
        "--sizes", nargs="+", type=int, default=[16, 64, 256, 512, 1024]
    )
    parser.add_argument("--steps", nargs="+", type=int, default=[4, 27])
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    try:
        results = benchmark_decisions(
            load_policy(args.checkpoint),
            args.device,
            args.sizes,
            args.steps,
            args.repeats,
            args.seed,
        )
    except ValueError as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "seed": args.seed,
                "threads": args.threads,
                "repeats": args.repeats,
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
