# /// script
# requires-python = ">=3.13,<3.15"
# dependencies = ["torch==2.12.0", "numpy==2.4.4", "balatro-engine"]
# [tool.uv.sources]
# balatro-engine = { path = "../balatro_engine" }
# torch = [{ index = "pytorch-cu126", marker = "sys_platform != 'darwin'" }]
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
# ///
"""Compare the Ante 1 learner on CPU and CUDA using the same 256 games."""

import argparse
import json
import os
import platform
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

import balatro_engine as engine
from simulation.agent import policy_optimizers
from simulation.hand_recognition import collect_examples
from simulation.inference_benchmark import synchronize
from simulation.ppo import update_policy
from simulation.reward import RewardConfig
from simulation.rollout_pool import RolloutPool
from simulation.training_config import TrainingConfig
from simulation.training_evaluation import load_checkpoint, load_policy

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "benchmarks" / "ante1-9200.pt"
SEED = 186_000_001


def collect(model, config, device, repeats):
    """Warm the workers, then retain the last seeded batch for PPO."""
    batch_size = (
        config.rollout_batch_size if device == "cpu" else config.episodes_per_update
    )
    seeds = list(range(SEED, SEED + config.episodes_per_update))
    times = []
    with RolloutPool(
        config.rollout_workers,
        config.model,
        config.limits,
        centralized=device == "cuda",
    ) as pool:
        for trial in range(repeats + 1):
            label = f"trial {trial}/{repeats}" if trial else "warmup"
            stage = f"{device.upper()} gameplay {label}"
            print(f"{stage} | {config.rollout_workers} workers | starting", flush=True)
            synchronize(device)
            start = perf_counter()
            episodes = pool.collect(
                model,
                seeds,
                ["Red"] * len(seeds),
                ["White"] * len(seeds),
                config.horizon,
                batch_size,
                config.max_consecutive_rejections,
                config.rewards,
                seed=24508,
                stop_after_ante=1,
            )
            synchronize(device)
            times.append(perf_counter() - start)
            print(f"{stage} | {times[-1]:.3f}s", flush=True)
            if trial < repeats:
                del episodes
    decisions = sum(len(e.transitions) for e in episodes)
    summary = {
        "seconds": times,
        "warm_median_seconds": median(times[1:]),
        "batch_size": batch_size,
        "decisions": decisions,
        "decisions_per_second": decisions / median(times[1:]),
        "wins": sum(e.end_reason == "win" for e in episodes),
        "cutoffs": sum(e.transitions[-1].truncated for e in episodes),
        "rejected": sum(not t.accepted for e in episodes for t in e.transitions),
    }
    print(
        f"{device.upper()} gameplay | {decisions} decisions | {summary['decisions_per_second']:.0f} decisions/s | warm median {summary['warm_median_seconds']:.3f}s",
        flush=True,
    )
    return episodes, summary


def replay(base, adam, config, episodes, examples, device, repeats):
    """Reset all learner and shuffle state outside each timed update."""
    config = replace(config, device=device, parallel_ppo=device == "cpu")
    times, metrics = [], []
    for trial in range(repeats + 1):
        model = deepcopy(base).to(device)
        optimizers = policy_optimizers(model, config.learning_rate)
        for role, optimizer in optimizers.items():
            # Adam keeps its non-capturable step counter on CPU.
            optimizer.load_state_dict(deepcopy(adam[role]))
            for group in optimizer.param_groups:
                group["lr"] = config.learning_rate
        torch.manual_seed(5922)
        synchronize(device)
        start = perf_counter()
        result = update_policy(model, optimizers, episodes, config, examples)
        synchronize(device)
        times.append(perf_counter() - start)
        metrics.append(asdict(result))
        label = f"trial {trial}" if trial else "warmup"
        print(
            f"{device.upper()} PPO {label} | {times[-1]:.3f}s | {result.update_count} updates",
            flush=True,
        )
        del optimizers, optimizer, model
    return {
        "seconds": times,
        "warm_median_seconds": median(times[1:]),
        "metrics": metrics,
    }


def benchmark(
    *,
    episodes=256,
    repeats=3,
    threads=4,
    workers=4,
    cpu_only=False,
    cuda_rollouts=False,
):
    if min(episodes, repeats, threads, workers) < 1:
        raise ValueError("episodes, repeats, threads and workers must be positive")
    if cpu_only and cuda_rollouts:
        raise ValueError("--cuda-rollouts requires CUDA")
    if engine.build_profile() != "release":
        raise RuntimeError("Use the release Rust engine for timings")
    if not cpu_only and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA unavailable (torch {torch.__version__}, CUDA build {torch.version.cuda}). "
            "Check nvidia-smi and run the script using uv. Use --cpu-only for a CPU check."
        )
    torch.set_num_threads(threads)
    model = load_policy(CHECKPOINT)
    opts = policy_optimizers(model, 0.00005)
    state = load_checkpoint(CHECKPOINT, model, opts, load_optimizer=True)
    adam = {k: v.state_dict() for k, v in opts.items()}
    settings = dict(state.training_config)
    settings.update(
        model=model.config,
        limits=model.limits,
        rewards=RewardConfig(**settings["rewards"]),
        episodes_per_update=episodes,
        rollout_workers=workers,
        cache_ppo_inputs=True,
        prefetch_ppo=True,
    )
    config = TrainingConfig(**settings)
    report = {
        "torch": str(torch.__version__),
        "os": platform.system(),
        "python": platform.python_version(),
        "cpu": platform.processor(),
        "threads": threads,
        "workers": workers,
        "wait_policy": os.environ.get("OMP_WAIT_POLICY"),
        "episodes": episodes,
        "seed": SEED,
        "checkpoint_iteration": state.iterations_completed,
        "engine": engine.build_profile(),
        "ppo_epochs": config.ppo_epochs,
        "minibatch_size": config.minibatch_size,
        "target_kl": config.target_kl,
        "hand_recognition_weight": config.hand_recognition_weight,
    }
    if not cpu_only:
        report.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    print(
        f"{report.get('gpu', 'CPU only')} | PyTorch {torch.__version__} | Ante 1 | {episodes} games | iteration {state.iterations_completed}",
        flush=True,
    )
    games, report["cpu_rollout"] = collect(model, config, "cpu", repeats)
    start = perf_counter()
    examples = collect_examples(
        games, list(range(SEED, SEED + episodes)), ["Red"] * episodes, config.stake
    )
    report["label_seconds"] = perf_counter() - start
    report["labels"] = len(examples)
    cpu_time = report["cpu_rollout"]["warm_median_seconds"]
    for device in ["cpu"] if cpu_only else ["cpu", "cuda"]:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        result = replay(model, adam, config, games, examples, device, repeats)
        seconds = result["warm_median_seconds"]
        result["ppo_to_cpu_gameplay"] = seconds / cpu_time
        result["estimated_iteration_seconds"] = (
            cpu_time + report["label_seconds"] + seconds
        )
        report[device + "_ppo"] = result
        print(
            f"{device.upper()} PPO median {seconds:.3f}s | {seconds / cpu_time:.2f}x CPU gameplay | estimated iteration {result['estimated_iteration_seconds']:.3f}s",
            flush=True,
        )
    if not cpu_only:
        report["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        counts = {
            (m["shop_update_count"], m["blind_update_count"])
            for key in ("cpu_ppo", "cuda_ppo")
            for m in report[key]["metrics"][1:]
        }
        if len(counts) == 1:
            speedup = (
                report["cpu_ppo"]["warm_median_seconds"]
                / report["cuda_ppo"]["warm_median_seconds"]
            )
            report["cuda_ppo_speedup"] = speedup
            print(
                f"CUDA PPO speedup over CPU {speedup:.2f}x (above 1 is faster)",
                flush=True,
            )
        else:
            print(
                "Different PPO update counts. Check KL stops before comparing timings.",
                flush=True,
            )
    if cuda_rollouts:
        del games, examples
        _, report["cuda_rollout"] = collect(model.to("cuda"), config, "cuda", repeats)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument(
        "--repeats", type=int, default=3, help="measured trials after one warmup"
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu-only", action="store_true")
    mode.add_argument(
        "--cuda-rollouts",
        action="store_true",
        help="also measure GPU decisions with native Rust workers",
    )
    args = parser.parse_args()
    try:
        report = benchmark(**vars(args))
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    dest = (
        ROOT
        / "tmp"
        / ("cpu-benchmark.json" if args.cpu_only else "4070-benchmark.json")
    )
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Results saved in {dest}")


if __name__ == "__main__":
    main()
