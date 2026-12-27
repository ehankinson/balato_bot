from hashlib import sha256

import pytest
import torch

import benchmark_4070 as bench


def test_pinned_ante1_benchmark_restores_optimizer_and_keeps_checkpoint():
    threads = torch.get_num_threads()
    before = sha256(bench.CHECKPOINT.read_bytes()).digest()
    try:
        with torch.random.fork_rng(devices=[]):
            result = bench.benchmark(
                episodes=4, threads=1, workers=1, repeats=2, cpu_only=True
            )
    finally:
        torch.set_num_threads(threads)
    assert sha256(bench.CHECKPOINT.read_bytes()).digest() == before
    assert result["checkpoint_iteration"] == 9200
    assert result["episodes"] == 4 and result["labels"] > 0
    assert result["cpu_rollout"]["decisions"] > 4
    assert result["cpu_rollout"]["decisions_per_second"] > 0
    assert result["cpu_rollout"]["rejected"] == 0
    assert result["cpu_rollout"]["cutoffs"] == 0
    assert "cuda_ppo" not in result
    for name in ("cpu_rollout", "cpu_ppo"):
        times = result[name]["seconds"]
        assert len(times) == 3
        assert result[name]["warm_median_seconds"] == pytest.approx(sum(times[1:]) / 2)
    updates = result["cpu_ppo"]["metrics"]
    assert updates[0] == updates[1] == updates[2]
    assert updates[0]["shop_update_count"] and updates[0]["blind_update_count"]


def test_cuda_is_required_for_default_benchmark(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        bench.benchmark()


@pytest.mark.parametrize(
    "options",
    [{"repeats": 0}, {"episodes": 0}, {"cpu_only": True, "cuda_rollouts": True}],
)
def test_invalid_benchmark_request(options):
    with pytest.raises(ValueError):
        bench.benchmark(**options)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_replay_and_centralized_collection():
    threads = torch.get_num_threads()
    try:
        with torch.random.fork_rng():
            result = bench.benchmark(
                episodes=4, repeats=1, threads=1, workers=1, cuda_rollouts=True
            )
    finally:
        torch.set_num_threads(threads)
    assert result["cuda_rollout"]["decisions"] > 0
    assert result["peak_cuda_allocated_mib"] > 0
    assert result["cuda_ppo"]["warm_median_seconds"] > 0
    assert result["cuda_ppo"]["metrics"][1]["update_count"] > 0
