from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from simulation.policy import ModelConfig
from simulation.agent import PairedPolicy, policy_optimizers
from simulation.trainer import train
from simulation.training_config import TrainingConfig
from simulation.training_evaluation import (
    CheckpointHistory,
    EvaluationMetrics,
    load_checkpoint,
    load_policy,
)
from torch.optim import Adam


@pytest.fixture(scope="module", autouse=True)
def single_threaded():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def run(tmp_path):
    torch.manual_seed(14)
    config = TrainingConfig(
        model=ModelConfig(16, 2, 1),
        checkpoint_path=str(tmp_path / "policy.pt"),
        checkpoint_interval=2,
    )
    model = PairedPolicy(config.model, config.limits)
    return SimpleNamespace(
        config=config,
        model=model,
        optimizer=policy_optimizers(model, 1e-3),
        history=CheckpointHistory(config),
        root=tmp_path,
    )


def grade(wins):
    return EvaluationMetrics(4, 0, 2, 4 - wins, 0, 0)


@pytest.mark.parametrize("old_version", [None, 1])
def test_changed_game_rules_keep_weights_and_ppo_but_clear_replays_and_grades(run, old_version):
    import balatro_engine as engine

    sum(p.sum() for p in run.model.policies["blind"].parameters()).backward()
    run.optimizer["blind"].step()
    run.history.save(run.model, run.optimizer, 19, grade(3), freshly_evaluated=True,
                     hand_rehearsal_state={"old": "incompatible history"})
    path = Path(run.config.checkpoint_path)
    payload = torch.load(path, weights_only=True)
    assert payload["game_rules_version"] == engine.rules_version()
    if old_version is None:
        payload.pop("game_rules_version")
    else:
        payload["game_rules_version"] = old_version
    torch.save(payload, path)
    model = PairedPolicy(run.model.config, run.model.limits)
    optimizers = policy_optimizers(model, 1e-3)
    state = load_checkpoint(path, model, optimizers, True)
    assert state.iterations_completed == 19
    assert state.hand_rehearsal_state is None
    assert state.evaluation is None and state.best_evaluation is None
    for key, expected in run.model.state_dict().items():
        torch.testing.assert_close(model.state_dict()[key], expected, rtol=0, atol=0)
    assert optimizers["blind"].state
    for key, expected in run.optimizer["blind"].state_dict()["state"].items():
        for field, value in expected.items():
            torch.testing.assert_close(optimizers["blind"].state_dict()["state"][key][field], value)


def test_matching_game_rules_retain_rehearsal_and_evaluation(run):
    rehearsal = {"version": 3, "entries": ["current rules"]}
    run.history.save(run.model, run.optimizer, 19, grade(3), freshly_evaluated=True,
                     hand_rehearsal_state=rehearsal)
    state = load_checkpoint(run.config.checkpoint_path, run.model)
    assert state.hand_rehearsal_state == rehearsal
    assert state.evaluation == grade(3) and state.best_evaluation == grade(3)


def test_old_rules_best_is_archived_and_does_not_block_new_baseline(run):
    run.history.save(run.model, run.optimizer, 19, grade(4), freshly_evaluated=True)
    old = torch.load(run.history.best_path, weights_only=True)
    old.pop("game_rules_version")
    torch.save(old, run.history.best_path)
    data = run.history.best_path.read_bytes()
    history = CheckpointHistory(run.config, grade(4))
    assert history.best_evaluation is None
    archive = run.root / "checkpoints/policy.rules_1.iter_000019.best.pt"
    assert archive.read_bytes() == data
    history.save(run.model, run.optimizer, 20, grade(1), freshly_evaluated=True)
    assert load_checkpoint(history.best_path, run.model).evaluation == grade(1)
    assert archive.read_bytes() == data


def set_weight(run, value):
    with torch.no_grad():
        run.model.policies["shop"].action_head.bias.fill_(value)


def test_latest_best_and_snapshots_preserve_distinct_weights_and_ties(run):
    set_weight(run, 1)
    run.history.save(run.model, run.optimizer, 1, grade(3), freshly_evaluated=True)
    original_best = (run.root / "policy.best.pt").read_bytes()
    set_weight(run, 2)
    run.history.save(
        run.model, run.optimizer, 2, grade(2), freshly_evaluated=True, snapshot=True
    )
    assert (run.root / "policy.best.pt").read_bytes() == original_best
    torch.testing.assert_close(
        load_policy(run.root / "policy.pt").policies["shop"].action_head.bias, torch.full((18,), 2.0)
    )
    snapshot = run.root / "checkpoints/policy.iter_000002.pt"
    original_snapshot = snapshot.read_bytes()
    set_weight(run, 3)
    run.history.save(run.model, run.optimizer, 3, grade(3), freshly_evaluated=True)
    assert (run.root / "policy.best.pt").read_bytes() == original_best
    set_weight(run, 4)
    run.history.save(
        run.model, run.optimizer, 4, grade(4), freshly_evaluated=True, snapshot=True
    )
    best = load_checkpoint(run.root / "policy.best.pt", run.model)
    assert best.iterations_completed == 4 and best.evaluation.win_rate == 1
    assert best.best_evaluation == grade(4)
    assert snapshot.read_bytes() == original_snapshot
    assert (run.root / "checkpoints/policy.iter_000004.pt").exists()


def test_stale_or_missing_evaluations_never_promote_a_best(run):
    run.history.save(run.model, run.optimizer, 1, grade(3), freshly_evaluated=True)
    best = (run.root / "policy.best.pt").read_bytes()
    run.history.save(run.model, run.optimizer, 2, grade(4))
    run.history.save(run.model, run.optimizer, 3, None)
    assert (run.root / "policy.best.pt").read_bytes() == best
    assert run.history.best_evaluation == grade(3)
    with pytest.raises(ValueError, match="fresh evaluation"):
        run.history.save(run.model, run.optimizer, 4, None, freshly_evaluated=True)


def test_resume_restores_best_grade_when_latest_evaluation_is_worse(run):
    run.history.save(run.model, run.optimizer, 1, grade(3), freshly_evaluated=True)
    run.history.save(run.model, run.optimizer, 2, grade(1), freshly_evaluated=True)
    state = load_checkpoint(run.config.checkpoint_path, run.model)
    assert state.evaluation == grade(1) and state.best_evaluation == grade(3)
    assert state.training_config == asdict(run.config)
    resumed = CheckpointHistory(run.config, state.best_evaluation)
    resumed.save(run.model, run.optimizer, 3, grade(2), freshly_evaluated=True)
    best = load_checkpoint(run.root / "policy.best.pt", run.model)
    assert best.iterations_completed == 1 and best.evaluation == grade(3)


def test_checkpoint_retention_can_be_disabled(run):
    config = replace(run.config, save_best_checkpoint=False, checkpoint_interval=0)
    history = CheckpointHistory(config)
    assert not any(history.snapshot_due(i) for i in range(1, 5))
    history.save(run.model, run.optimizer, 1, grade(4), freshly_evaluated=True)
    assert Path(config.checkpoint_path).exists()
    assert not history.best_path.exists()
    assert not (run.root / "checkpoints").exists()
    assert history.best_evaluation is None


def test_failed_best_replacement_preserves_previous_model_and_grade(run, monkeypatch):
    import simulation.training_evaluation as module

    run.history.save(run.model, run.optimizer, 1, grade(3), freshly_evaluated=True)
    best = run.history.best_path.read_bytes()
    replace_file = module.os.replace

    def fail_best(source, destination):
        if Path(destination) == run.history.best_path.absolute():
            raise OSError("test replacement failure")
        replace_file(source, destination)

    monkeypatch.setattr(module.os, "replace", fail_best)
    with pytest.raises(OSError, match="test replacement failure"):
        run.history.save(run.model, run.optimizer, 2, grade(4), freshly_evaluated=True)
    assert run.history.best_path.read_bytes() == best
    assert run.history.best_evaluation == grade(3)
    monkeypatch.setattr(module.os, "replace", replace_file)
    run.history.save(run.model, run.optimizer, 2, None)
    state = load_checkpoint(run.config.checkpoint_path, run.model)
    assert state.best_evaluation == grade(3)


def test_saved_best_survives_later_snapshot_failure_and_final_save(run, monkeypatch):
    import simulation.training_evaluation as module

    replace_file = module.os.replace

    def fail_snapshot(source, destination):
        if Path(destination).parent.name == "checkpoints":
            raise OSError("test snapshot failure")
        replace_file(source, destination)

    monkeypatch.setattr(module.os, "replace", fail_snapshot)
    with pytest.raises(OSError, match="test snapshot failure"):
        run.history.save(
            run.model, run.optimizer, 2, grade(4), freshly_evaluated=True, snapshot=True
        )
    assert run.history.best_evaluation == grade(4)
    run.history.save(run.model, run.optimizer, 2, None)
    state = load_checkpoint(run.config.checkpoint_path, run.model)
    assert state.best_evaluation == grade(4)
    best = load_checkpoint(run.history.best_path, run.model)
    assert best.iterations_completed == 2 and best.evaluation == grade(4)


@pytest.mark.parametrize("change_objective", [False, True])
@pytest.mark.parametrize("new_output", [False, True])
def test_training_resume_preserves_best_only_for_the_same_evaluation_task(
    tmp_path, change_objective, new_output
):
    torch.manual_seed(15)
    source_config = TrainingConfig(
        iterations=1,
        episodes_per_update=1,
        rollout_batch_size=1,
        horizon=1,
        model=ModelConfig(16, 2, 1),
        ppo_epochs=1,
        minibatch_size=1,
        evaluation_interval=1,
        evaluation_episodes=1,
        small_blind_only=True,
        checkpoint_interval=0,
        checkpoint_path=str(tmp_path / "source.pt"),
        tensorboard_log_dir=str(tmp_path / "logs"),
    )
    model = PairedPolicy(source_config.model, source_config.limits)
    with torch.no_grad():
        model.policies["blind"].action_head.weight.zero_()
        model.policies["blind"].action_head.bias.fill_(-1000)
        model.policies["blind"].action_head.bias[3] = 1000
    CheckpointHistory(source_config).save(
        model, policy_optimizers(model, 1e-3), 1, grade(4), freshly_evaluated=True
    )
    target_path = tmp_path / ("changed.pt" if new_output else "source.pt")
    config = replace(
        source_config,
        resume_checkpoint=source_config.checkpoint_path,
        checkpoint_path=str(target_path),
        small_blind_only=not change_objective,
    )
    train(config)
    saved = torch.load(target_path, weights_only=True)
    assert saved["iterations_completed"] == 2
    assert saved["evaluation"]["truncations"] == 1
    expected_rate = 0 if change_objective or new_output else 1
    assert (
        saved["best_evaluation"]["episodes"]
        - saved["best_evaluation"]["losses"]
        - saved["best_evaluation"]["truncations"]
    ) / saved["best_evaluation"]["episodes"] == expected_rate


def test_checkpoint_environment_settings_and_blank_resume(monkeypatch):
    monkeypatch.setenv("BALATRO_CHECKPOINT_INTERVAL", "40")
    monkeypatch.setenv("BALATRO_SAVE_BEST_CHECKPOINT", "false")
    monkeypatch.setenv("BALATRO_RESUME_CHECKPOINT", "")
    config = TrainingConfig.from_env()
    assert config.checkpoint_interval == 40
    assert config.save_best_checkpoint is False
    assert config.resume_checkpoint is None


def test_resume_latest_keeps_original_budget_and_archives_changed_benchmark(run):
    import shutil

    from simulation.training_evaluation import resume_latest_config

    run.history.save(run.model, run.optimizer, 7, grade(3), freshly_evaluated=True)
    source = run.root / "original.pt"
    shutil.copyfile(run.config.checkpoint_path, source)
    run.history.save(run.model, run.optimizer, 12, grade(2), freshly_evaluated=True)
    best_bytes = run.history.best_path.read_bytes()
    config = replace(
        run.config,
        resume_checkpoint=str(source),
        iterations=10,
        evaluation_episodes=256,
    )
    resumed = resume_latest_config(config)
    assert resumed.iterations == 5 and resumed.resume_optimizer
    assert resumed.resume_checkpoint == run.config.checkpoint_path
    archive = run.root / "checkpoints/policy.eval4.iter_000007.best.pt"
    assert archive.read_bytes() == best_bytes
    assert run.history.best_path.read_bytes() == best_bytes
    with pytest.raises(ValueError, match="already complete"):
        resume_latest_config(replace(config, iterations=5))
