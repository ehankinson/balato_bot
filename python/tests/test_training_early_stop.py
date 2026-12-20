from dataclasses import replace
from pathlib import Path

import pytest
import torch

from simulation.policy import ModelConfig
from simulation.trainer import train
from simulation.training_config import TrainingConfig
from simulation.training_evaluation import CheckpointHistory, EvaluationMetrics


@pytest.fixture(autouse=True)
def single_threaded():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def config(tmp_path):
    return TrainingConfig(
        iterations=20,
        episodes_per_update=1,
        rollout_batch_size=1,
        horizon=1,
        ppo_epochs=1,
        minibatch_size=1,
        model=ModelConfig(16, 2, 1, use_hand_head=True),
        decks=("Red",),
        seed=317,
        evaluation_interval=2,
        evaluation_episodes=100,
        early_stop_success_rate=0.9,
        early_stop_evaluations=3,
        checkpoint_interval=0,
        checkpoint_path=str(tmp_path / "policy.pt"),
        tensorboard_log_dir=str(tmp_path / "logs"),
    )


def evaluation(wins, *, episodes=100, truncations=0):
    return EvaluationMetrics(episodes, 0, 1, episodes - wins - truncations, truncations, 0)


def set_evaluations(monkeypatch, results):
    pending = iter(results)
    calls = []

    def evaluate(*args, **kwargs):
        result = next(pending)
        calls.append(result)
        return result

    monkeypatch.setattr("simulation.trainer.evaluate_model", evaluate)
    return calls


def read_checkpoint(config):
    return torch.load(config.checkpoint_path, weights_only=True)


def test_training_stops_after_three_consecutive_passes_and_saves(config, monkeypatch, capsys):
    # The baseline must not count. A truncated game also counts against success.
    calls = set_evaluations(monkeypatch, [
        evaluation(100), evaluation(90), evaluation(95),
        evaluation(89, truncations=3), evaluation(90), evaluation(90), evaluation(90),
    ])
    updates = []
    train(config, progress_callback=lambda step, *args: updates.append(step))
    saved = read_checkpoint(config)
    assert saved["iterations_completed"] == 12
    assert saved["evaluation_success_streak"] == 3
    assert len(calls) == 7 and max(updates) == 12
    assert saved["evaluation"]["losses"] == 10
    assert set(saved["optimizer_state_dict"]) == {"shop", "blind"}
    assert Path(config.checkpoint_path).with_name("policy.best.pt").exists()
    assert "Training stopped at iteration 12" in capsys.readouterr().out


def test_early_stop_can_be_disabled(config, monkeypatch):
    config = replace(config, iterations=8, early_stop_success_rate=0)
    set_evaluations(monkeypatch, [evaluation(100)] * 5)
    train(config)
    saved = read_checkpoint(config)
    assert saved["iterations_completed"] == 8
    assert saved["evaluation_success_streak"] == 0


def test_streak_survives_resume_without_counting_new_baseline(config, monkeypatch):
    set_evaluations(monkeypatch, [evaluation(100)] * 3)
    train(replace(config, iterations=5))
    assert read_checkpoint(config)["evaluation_success_streak"] == 2
    # Iteration 5 has no grade, so resume evaluates a baseline before update 6.
    calls = set_evaluations(monkeypatch, [evaluation(100), evaluation(90)])
    train(replace(config, resume_checkpoint=config.checkpoint_path, resume_optimizer=True))
    saved = read_checkpoint(config)
    assert saved["iterations_completed"] == 6
    assert saved["evaluation_success_streak"] == 3
    assert len(calls) == 2
    # Resuming an already satisfied target must not train another update.
    train(replace(config, resume_checkpoint=config.checkpoint_path, resume_optimizer=True))
    assert read_checkpoint(config)["iterations_completed"] == 6
    assert len(calls) == 2


@pytest.mark.parametrize("change", [
    {"early_stop_success_rate": 0.95},
    {"early_stop_evaluations": 4},
    {"evaluation_seed": 2_000_000},
    {"evaluation_episodes": 200},
    {"stop_after_ante": 2},
])
def test_changed_target_or_evaluation_resets_streak(config, monkeypatch, change):
    set_evaluations(monkeypatch, [evaluation(100)] * 3)
    train(replace(config, iterations=4))
    assert read_checkpoint(config)["evaluation_success_streak"] == 2
    set_evaluations(monkeypatch, [evaluation(100)] * 2)
    train(replace(config, iterations=2, resume_checkpoint=config.checkpoint_path, **change))
    saved = read_checkpoint(config)
    assert saved["iterations_completed"] == 6
    assert saved["evaluation_success_streak"] == 1


def test_threshold_uses_unrounded_rate_and_includes_exact_target(config):
    history = CheckpointHistory(config)
    for wins, expected in [(231, 1), (230, 0), (231, 1), (231, 2), (231, 3)]:
        history.record_evaluation(evaluation(wins, episodes=256))
        assert history.evaluation_success_streak == expected
        assert history.should_stop == (expected == 3)
    history = CheckpointHistory(config)
    for _ in range(3):
        history.record_evaluation(evaluation(90))
    assert history.should_stop


@pytest.mark.parametrize("options", [
    {"early_stop_success_rate": -0.01},
    {"early_stop_success_rate": 1.01},
    {"early_stop_success_rate": float("nan")},
    {"early_stop_success_rate": float("inf")},
    {"early_stop_evaluations": 0},
    {"early_stop_evaluations": -1},
    {"early_stop_evaluations": 1.5},
    {"early_stop_evaluations": True},
])
def test_invalid_early_stop_configuration_is_rejected(options):
    with pytest.raises(ValueError):
        TrainingConfig(**options)


def test_early_stop_settings_from_environment(monkeypatch):
    monkeypatch.setenv("BALATRO_EARLY_STOP_SUCCESS_RATE", "0.90")
    monkeypatch.setenv("BALATRO_EARLY_STOP_EVALUATIONS", "3")
    config = TrainingConfig.from_env()
    assert config.early_stop_success_rate == 0.9
    assert config.early_stop_evaluations == 3


def test_fresh_games_are_logged_but_do_not_select_or_stop(config, monkeypatch, capsys):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    config = replace(config, fresh_evaluation_episodes=4)
    calls = set_evaluations(monkeypatch, [
        evaluation(80), evaluation(4, episodes=4),
        evaluation(91), evaluation(0, episodes=4),
        evaluation(93), evaluation(1, episodes=4),
        evaluation(92), evaluation(2, episodes=4),
    ])
    train(config)
    state = read_checkpoint(config)
    assert len(calls) == 8
    assert state["iterations_completed"] == 6
    assert state["best_evaluation"]["losses"] == 7
    assert state["evaluation"]["losses"] == 8
    log = EventAccumulator(config.tensorboard_log_dir).Reload()
    assert [(e.step, e.value) for e in log.Scalars("fresh_evaluation/win_rate")] == [
        (0, 1), (2, 0), (4, 0.25), (6, 0.5)
    ]
    assert "Fresh evaluation | Iteration: 6 | Success: 50.0% (2/4)" in capsys.readouterr().out


def test_fresh_games_change_each_check_and_repeat_on_restart(config, monkeypatch):
    from simulation import training_evaluation

    original = training_evaluation.collect_runs
    games = []

    def collect(model, seeds, *args, **kwargs):
        games.append(seeds)
        assert not kwargs["stochastic"]
        return original(model, seeds, *args, **kwargs)

    monkeypatch.setattr(training_evaluation, "collect_runs", collect)
    config = replace(config, evaluation_episodes=3, fresh_evaluation_episodes=5, iterations=2, rollout_batch_size=5)
    train(config)
    train(config)
    fixed, first, repeated, second = games[:4]
    assert fixed == repeated == list(range(config.evaluation_seed, config.evaluation_seed + 3))
    assert len(set(first + second)) == 10
    assert all(2**63 <= seed < 2**64 for seed in first + second)
    assert games[4:] == games[:4]


def test_resized_resume_checks_only_upcoming_training_seeds(config):
    # Train on one game, then increase the batch so it starts just past holdout.
    config = replace(
        config,
        iterations=1,
        evaluation_seed=config.seed + 2,
        evaluation_episodes=2,
        fresh_evaluation_episodes=1,
    )
    train(config)
    resumed = replace(config, resume_checkpoint=config.checkpoint_path)
    with pytest.raises(ValueError, match="training seed range overlaps"):
        train(replace(resumed, episodes_per_update=3))
    train(replace(resumed, episodes_per_update=4))
    assert read_checkpoint(config)["iterations_completed"] == 2


def test_fresh_configuration(config, monkeypatch):
    monkeypatch.setenv("BALATRO_FRESH_EVALUATION_EPISODES", "256")
    assert TrainingConfig.from_env().fresh_evaluation_episodes == 256
    with pytest.raises(ValueError, match="fresh_evaluation_episodes"):
        replace(config, fresh_evaluation_episodes=-1)
    with pytest.raises(ValueError, match="fresh evaluation range"):
        train(replace(config, fresh_evaluation_episodes=1, evaluation_seed=2**63))
