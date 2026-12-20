from copy import deepcopy

import numpy as np
import pytest
import torch

import balatro_engine as engine
from simulation.agent import PairedPolicy, policy_optimizers
from simulation.deck_practice import run_experiment
from simulation.policy import GamePolicy, ModelConfig
from simulation.ppo import update_policy
from simulation.rollout import collect_runs
from simulation.training_config import TrainingConfig
from simulation.training_evaluation import load_checkpoint, load_policy, save_checkpoint


@pytest.fixture(autouse=True)
def seeded():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(71)
    yield
    torch.set_num_threads(previous)


def catalogue(obs, rows):
    result = deepcopy(obs)
    for key, array in obs.items():
        if key.startswith("deck_catalogue.") or key == "deck_multiplicity":
            result[key] = np.ascontiguousarray(array[rows])
    return result


def test_summary_order_padding_multiplicity_and_empty_decks():
    policy = GamePolicy(ModelConfig(16, 2, 2, deck_tokens=8)).eval()
    obs = engine.new(71).observe()
    short, empty = (catalogue(obs, slice(n)) for n in (3, 0))
    reversed_obs = catalogue(obs, slice(None, None, -1))
    changed = deepcopy(obs)
    changed["deck_multiplicity"][0] += 5
    with torch.no_grad():
        result = policy([obs, short, empty, reversed_obs, changed])
        assert result.rows["deck_catalogue"].shape == (5, 8, 16)
        assert [len(result.objects(i, "deck_catalogue")) for i in range(5)] == [
            8,
            3,
            0,
            8,
            8,
        ]
        torch.testing.assert_close(result.state[0], result.state[3])
        assert not torch.allclose(result.state[0], result.state[4])
        for index, single in enumerate([obs, short, empty]):
            torch.testing.assert_close(result.state[index], policy([single]).state[0])
        batch = policy.prepare([obs, short, empty])
        actual = policy.forward_batch(batch, output_tables=set())
        torch.testing.assert_close(actual.action_logits, result.action_logits[:3])
    assert len(obs["deck_catalogue.present"]) == 52


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="Metal unavailable"
            ),
        ),
    ],
)
def test_summary_ppo_matches_full_attention_and_backpropagates(device):
    policy = GamePolicy(ModelConfig(16, 2, 2, deck_tokens=4)).to(device)
    reference = deepcopy(policy)
    game = engine.new(7)
    game.apply_action(engine.Action.SelectBlind, source=0)
    obs = game.observe()
    batch = policy.prepare([obs, catalogue(obs, slice(0))]).to(device)
    full = reference.forward_batch(batch)
    replay = policy.forward_batch(batch, output_tables={"hand"})
    torch.testing.assert_close(full.value, replay.value)
    torch.testing.assert_close(full.rows["hand"], replay.rows["hand"])
    for output in (full, replay):
        (output.action_logits.square().mean() + output.value.sum()).backward()
    for actual, expected in zip(
        policy.deck_encoder.parameters(),
        reference.deck_encoder.parameters(),
        strict=True,
    ):
        assert actual.grad.abs().sum() > 0
        torch.testing.assert_close(actual.grad, expected.grad, atol=2e-6, rtol=1e-4)


def test_training_distills_only_summaries_and_saves_ready_for_ppo(tmp_path):
    config = TrainingConfig(model=ModelConfig(16, 2, 2, True))
    teacher = PairedPolicy(config.model)
    path = tmp_path / "teacher.pt"
    save_checkpoint(path, teacher, policy_optimizers(teacher, 0.001), 77, None, config)
    before = path.read_bytes()
    output = tmp_path / "students"
    args = {
        "tokens": (4,),
        "games": 4,
        "epochs": 2,
        "evaluation_games": 2,
        "workers": 1,
        "threads": 1,
        "horizon": 8,
    }
    report = run_experiment(path, output, **args)
    assert set(report) == {0, 4} and path.read_bytes() == before
    student = load_policy(output / "deck_4.pt")
    assert student.config.deck_tokens == 4
    for name, param in teacher.state_dict().items():
        torch.testing.assert_close(student.state_dict()[name], param, rtol=0, atol=0)
    optimizer = policy_optimizers(student, 0.001)
    state = load_checkpoint(output / "deck_4.pt", student, optimizer, True)
    assert state.iterations_completed == 0
    snapshots = {
        role: p.deck_encoder.offsets.detach().clone()
        for role, p in student.policies.items()
    }
    assert all(t.abs().sum() > 0 for t in snapshots.values())
    episodes = collect_runs(
        student, [71, 72, 73], [engine.Deck.Red] * 3, [engine.Stake.White] * 3, 8, 3
    )
    update_policy(
        student, optimizer, episodes, TrainingConfig(model=student.config, ppo_epochs=1)
    )
    for role, p in student.policies.items():
        assert not torch.equal(snapshots[role], p.deck_encoder.offsets)
    with pytest.raises(FileExistsError):
        run_experiment(path, output, **args)
    with pytest.raises(ValueError, match="full catalogue"):
        run_experiment(output / "deck_4.pt", tmp_path / "nested", **args)
    with pytest.raises(ValueError, match="evaluation range"):
        run_experiment(path, tmp_path / "overlap", seed=20260728, **args)


def test_token_budget_from_environment(monkeypatch):
    monkeypatch.setenv("BALATRO_MODEL_DECK_TOKENS", "12")
    assert TrainingConfig.from_env().model.deck_tokens == 12
    for invalid in (-1, True, 2.5):
        with pytest.raises(ValueError, match="deck_tokens"):
            ModelConfig(deck_tokens=invalid)
