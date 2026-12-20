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
    options = dict(episodes=2, horizon=4, repeats=1, threads=1,
                   model_config=ModelConfig(width=8, heads=2, depth=1))
    sequential = run_benchmark(**options)
    parallel = run_benchmark(**options, parallel_ppo=True)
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
