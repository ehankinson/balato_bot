import pytest

from simulation.policy import ModelConfig
from simulation.training_benchmark import run_benchmark


def test_benchmark_reports_frozen_workload_and_expected_update_counts():
    report = run_benchmark(
        episodes=2,
        seed=41,
        horizon=3,
        rollout_batch_size=2,
        repeats=2,
        threads=1,
        ppo_epochs=2,
        minibatch_size=2,
        model_config=ModelConfig(width=8, heads=2, depth=1),
    )

    assert report["episode_count"] == 2
    assert report["transition_count"] > 0
    assert len(report["training_seconds"]) == 2
    assert report["median_training_seconds"] > 0
    assert (
        report["ppo_update_counts"] == [report["expected_ppo_updates_per_repeat"]] * 2
    )
    assert sum(report["action_kind_counts"].values()) == report["transition_count"]
    assert report["model_config"] == {
        "width": 8,
        "heads": 2,
        "depth": 1,
        "use_hand_head": False,
    }
    assert report["torch_threads"] == 1
    assert report["device"] == "cpu"

    repeated = run_benchmark(
        episodes=2,
        seed=41,
        horizon=3,
        rollout_batch_size=2,
        repeats=1,
        threads=1,
        ppo_epochs=2,
        minibatch_size=2,
        model_config=ModelConfig(width=8, heads=2, depth=1),
    )
    assert repeated["transition_count"] == report["transition_count"]
    assert repeated["action_kind_counts"] == report["action_kind_counts"]


def test_benchmark_rejects_invalid_workload():
    with pytest.raises(ValueError, match="episodes"):
        run_benchmark(episodes=0, model_config=ModelConfig(width=8, heads=2, depth=1))
    with pytest.raises(ValueError, match="seed"):
        run_benchmark(seed=-1, model_config=ModelConfig(width=8, heads=2, depth=1))


def test_benchmark_exercises_parallel_specialists_without_changing_workload():
    options = {
        "episodes": 2,
        "horizon": 4,
        "repeats": 1,
        "threads": 1,
        "model_config": ModelConfig(width=8, heads=2, depth=1),
    }
    sequential = run_benchmark(**options)
    parallel = run_benchmark(
        **options, parallel_ppo=True, cache_ppo_inputs=True, prefetch_ppo=True
    )
    assert not sequential["workload"]["prefetch_ppo"]
    assert parallel["workload"]["prefetch_ppo"]
    assert not sequential["workload"]["cache_ppo_inputs"]
    assert parallel["workload"]["cache_ppo_inputs"]
    assert parallel["workload"]["parallel_ppo"] is True
    assert parallel["transition_count"] == sequential["transition_count"]
    assert parallel["ppo_update_counts"] == sequential["ppo_update_counts"]
    assert parallel["action_kind_counts"] == sequential["action_kind_counts"]


def test_profile_is_separate_and_explicitly_labeled():
    report = run_benchmark(
        episodes=1,
        seed=7,
        horizon=1,
        rollout_batch_size=1,
        repeats=1,
        threads=1,
        ppo_epochs=1,
        minibatch_size=1,
        model_config=ModelConfig(width=8, heads=2, depth=1),
        profile=True,
    )
    assert "profile" in report
    # The report contains only the 30 slowest calls. Individual subcalls can
    # fall outside that timing-dependent cutoff; the profiled entry point cannot.
    assert "update_policy" in report["profile"]
    assert "not comparable" in report["profile_note"]


def test_ante_four_benchmark_reports_warm_timing_and_separate_rollout_device():
    report = run_benchmark(
        episodes=3,
        horizon=3,
        repeats=2,
        threads=1,
        ante4=True,
        engine_threads=2,
        model_config=ModelConfig(8, 2, 1, use_hand_head=True),
    )
    assert report["workload"]["engine_threads"] == 2
    assert report["workload"]["stop_after_ante"] == 4
    assert report["workload"]["decks"] == ["Red"]
    assert report["workload"]["rollout_device"] == "cpu"
    assert report["warm_median_seconds"] == report["training_seconds"][1]
    assert (
        report["ppo_update_counts"] == [report["expected_ppo_updates_per_repeat"]] * 2
    )


def test_benchmark_rejects_unavailable_device(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="device unavailable: cuda"):
        run_benchmark(device="cuda")


def test_decision_benchmark_reports_live_games_and_preserves_weights():
    import torch

    from simulation.agent import PairedPolicy
    from simulation.inference_benchmark import benchmark_decisions

    torch.manual_seed(42)
    model = PairedPolicy(ModelConfig(8, 2, 1, use_hand_head=True)).eval()
    before = {key: t.clone() for key, t in model.state_dict().items()}
    rows = benchmark_decisions(model, "cpu", [2, 4], steps=[0, 1], repeats=2)
    assert [(row["active"], row["step"]) for row in rows] == [
        (2, 0),
        (2, 1),
        (4, 0),
        (4, 1),
    ]
    assert all(row["matches_cpu"] and row["decisions_per_second"] > 0 for row in rows)
    for key, t in model.state_dict().items():
        torch.testing.assert_close(t, before[key], rtol=0, atol=0)
    with pytest.raises(ValueError, match="positive"):
        benchmark_decisions(model, "cpu", [0])
