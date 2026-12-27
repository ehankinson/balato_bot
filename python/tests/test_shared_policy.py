from simulation.agent import policy_optimizers
from conftest import paired_fixture
from dataclasses import asdict

import numpy as np
import pytest
import torch
from simulation.convert_checkpoint import convert_checkpoint
from simulation.decoder import (
    ActionTrace,
    decode_action,
    decode_action_batch,
    evaluate_actions,
)
from simulation.env import BatchEnv, GameEnv
from simulation.hand_ranking import hand_targets_from_constraints
from simulation.policy import GamePolicy, ModelConfig
from simulation.ppo import update_policy
from simulation.reward import ANTE1_REWARDS, ANTE2_REWARDS, transition_reward
from simulation.rollout import collect_episode
from simulation.training_config import TrainingConfig
from simulation.training_evaluation import load_policy, save_checkpoint

import balatro_engine as engine


@pytest.fixture(scope="module", autouse=True)
def single_threaded():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def hand_policy():
    torch.manual_seed(72)
    model = GamePolicy(ModelConfig(16, 2, 1, use_hand_head=True))
    with torch.no_grad():
        model.action_head.weight.zero_()
        model.action_head.bias.fill_(-1000)
        model.action_head.bias[2] = 1000
        model.action_head.bias[0] = 900
        model.action_head.bias[12] = 800
        model.action_head.bias[13] = 700
    return model


def test_single_and_batch_share_the_encoder_and_replay_hand_likelihood():
    model = hand_policy().eval()
    assert sum(isinstance(m, GamePolicy) for m in model.modules()) == 1
    assert all(p.requires_grad for p in model.parameters())
    env = GameEnv(small_blind_only=True)
    obs = env.reset(7)
    expected = model.select_hand(env.game).targets
    calls = []
    hook = model.attention[0].register_forward_hook(lambda *args: calls.append(1))
    output = model([obs])
    choice = decode_action(model, output, env.game, obs, stochastic=False)
    hook.remove()
    assert calls == [1]  # decoding reuses the shared representation
    assert choice.trace.command.targets == expected
    assert [c.stage for c in choice.trace.choices] == ["kind", "hand"]
    restored = ActionTrace.from_state(choice.trace.to_state())
    logs, _ = evaluate_actions(model, output, [restored])
    torch.testing.assert_close(logs[0], choice.log_prob)
    assert env.step(choice.trace.command).accepted

    batch = BatchEnv([7, 8], small_blind_only=True)
    output = model(batch.snapshots)
    decoded = decode_action_batch(
        model, output, batch.games, batch.snapshots, batch.active, stochastic=False
    )
    for i, trace in enumerate(decoded.traces):
        assert (
            trace.command.targets
            == model.choose(batch.snapshots[i], trace.choices[1].candidates).targets
        )
    logs, entropy = evaluate_actions(model, output, decoded.traces)
    torch.testing.assert_close(logs, decoded.log_probs)
    torch.testing.assert_close(entropy, decoded.entropies)
    assert all(r.accepted for r in batch.step(decoded.commands).results)


def test_training_explores_hands_and_ppo_updates_hand_head_and_shared_encoder():
    model = hand_policy()
    env = GameEnv(small_blind_only=True)
    obs = env.reset(7)
    torch.manual_seed(51)
    output = model([obs])
    commands = {
        decode_action(
            model, output, env.game, obs, stochastic=True
        ).trace.command.targets
        for _ in range(20)
    }
    assert len(commands) > 1
    episodes = [collect_episode(paired_fixture(model), env, seed) for seed in [7, 8, 9]]
    before_head = model.hand_head.head[0].weight.detach().clone()
    before_encoder = model.attention[0].linear1.weight.detach().clone()
    pair = paired_fixture(model)
    update_policy(
        pair,
        policy_optimizers(pair, 1e-3),
        episodes,
        TrainingConfig(ppo_epochs=1, minibatch_size=8),
    )
    assert not torch.equal(before_head, model.hand_head.head[0].weight)
    assert not torch.equal(before_encoder, model.attention[0].linear1.weight)
    assert all(p.requires_grad for p in model.parameters())


def test_checkpoint_roundtrip_preserves_both_policies_and_blind_predictions(tmp_path):
    model = hand_policy()
    path = tmp_path / "shared.pt"
    pair = paired_fixture(model)
    save_checkpoint(
        path,
        pair,
        policy_optimizers(pair, 1e-3),
        0,
        None,
        TrainingConfig(model=model.config),
    )
    restored = load_policy(path)
    assert restored.config.use_hand_head
    assert sum(isinstance(m, GamePolicy) for m in restored.modules()) == 2
    game = engine.new(7)
    game.apply_action(engine.Action.SelectBlind, source=0)
    assert model.select_hand(game) == restored.policies["blind"].select_hand(game)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, restored.policies["blind"].state_dict()[key])


def test_required_cards_are_in_every_hand_candidate():
    root = {
        "target_mask": np.ones(3, dtype=bool),
        "required_targets": np.array([False, True, False]),
        "count_mask": np.array([False, True, True, False]),
    }
    assert hand_targets_from_constraints(root) == ((1,), (0, 1), (1, 2))
    root["count_mask"][:] = False
    with pytest.raises(ValueError, match="no legal"):
        hand_targets_from_constraints(root)


@pytest.mark.parametrize("value,expected", [("true", True), ("false", False)])
def test_model_hand_flag_parses_boolean_env(monkeypatch, value, expected):
    monkeypatch.setenv("BALATRO_MODEL_USE_HAND_HEAD", value)
    assert TrainingConfig.from_env().model.use_hand_head is expected


def test_ante_one_rewards_only_boss_win_and_death():
    assert asdict(ANTE1_REWARDS) == {
        "small_blind_entry": None,
        "optional_blind_entry": 0.0,
        "optional_blind_skip": 0.0,
        "unused_hand_bonus": 0.0,
        "small_blind": 0.0,
        "big_blind": 0.0,
        "boss_blind": 100.0,
        "loss": -100.0,
        "rejected_attempt": 0.0,
        "avoidable_discard": 0.0,
        "missed_winning_play": 0.0,
        "delayed_win": 0.0,
        "mistake_limit": 0,
        "strong_hand_discard": 0.0,
        "ante1_completion": None,
        "blind_reward_ante": None,
        "ante1_loss": None,
        "ante2_loss": None,
        "joker_inventory": 0.0,
    }
    game = engine.new(7)
    game.apply_action(engine.Action.SelectBlind, source=0)
    before = game.observe()
    after = {k: v.copy() for k, v in before.items()}
    assert transition_reward(before, after, True, ANTE1_REWARDS) == 0
    after["run.flags"][0] = True
    assert transition_reward(before, after, True, ANTE1_REWARDS) == -100
    after["run.flags"][0] = False
    after["run.counts"][1] += 1
    for kind, reward in enumerate((0, 0, 100)):
        before["blind.cat"][0] = kind
        assert transition_reward(before, after, True, ANTE1_REWARDS) == reward


def test_ante_reward_profile_is_selected_by_the_regular_trainer_too(monkeypatch):
    monkeypatch.setenv("BALATRO_REWARD_PROFILE", "ante1")
    assert TrainingConfig.from_env().rewards == ANTE1_REWARDS
    monkeypatch.setenv("BALATRO_REWARD_PROFILE", "ante2")
    monkeypatch.setenv("BALATRO_STOP_AFTER_ANTE", "2")
    assert TrainingConfig.from_env().rewards == ANTE2_REWARDS
    assert ANTE2_REWARDS.avoidable_discard == 0.0
    assert ANTE2_REWARDS.joker_inventory == 0.0
    assert TrainingConfig.from_env().stop_after_ante == 2
    monkeypatch.setenv("BALATRO_REWARD_PROFILE", "unknown")
    with pytest.raises(ValueError, match="reward profile"):
        TrainingConfig.from_env()


def test_archive_conversion_preserves_all_practice_weights_and_source(tmp_path):
    model = hand_policy()
    source, destination = tmp_path / "archive.pt", tmp_path / "single.pt"
    old_config = asdict(model.config)
    old_config.pop("use_hand_head")
    old_config["use_hand_ranker"] = False
    weights = {
        (
            "head." + key.removeprefix("hand_head.head.")
            if key.startswith("hand_head.")
            else "encoder." + key
        ): value
        for key, value in model.state_dict().items()
    }
    torch.save(
        {
            "schema_version": 1,
            "architecture": "hand_ranker_v2",
            "model_config": old_config,
            "resource_limits": asdict(model.limits),
            "state_dict": weights,
            "updates": 123,
            "data_metadata": {},
            "evaluation": {"accuracy": 0.9},
        },
        source,
    )
    original = source.read_bytes()
    converted = convert_checkpoint(source, destination)
    assert source.read_bytes() == original
    restored = load_policy(destination)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, converted.policies["blind"].state_dict()[key], rtol=0, atol=0)
        torch.testing.assert_close(value, restored.policies["blind"].state_dict()[key], rtol=0, atol=0)
    assert sum(isinstance(m, GamePolicy) for m in restored.modules()) == 2
    assert json_checkpoint(destination)["practice"]["updates"] == 123
    with pytest.raises(FileExistsError):
        convert_checkpoint(source, destination)
    with pytest.raises(ValueError, match="incompatible checkpoint"):
        load_policy(source)


def json_checkpoint(path):
    return torch.load(path, weights_only=True)


def test_adding_hand_head_preserves_existing_main_policy_weights():
    original = GamePolicy(ModelConfig(16, 2, 1))
    shared = original.with_hand_head()
    for key, value in original.state_dict().items():
        torch.testing.assert_close(value, shared.state_dict()[key], rtol=0, atol=0)
    assert shared.with_hand_head() is shared
    assert all(p.requires_grad for p in shared.parameters())


def test_shared_hand_replay_handles_different_hand_sizes_other_actions_and_inactive_slots():
    from simulation.decoder import Command, pack_commands

    model = hand_policy().eval()
    batch = BatchEnv(
        [7, 8, 9, 10],
        decks=[engine.Deck.Red, engine.Deck.Painted, engine.Deck.Red, engine.Deck.Red],
    )
    batch.step(pack_commands([Command(0, source=0), Command(0, source=0), None, None]))
    live_output = model(batch.snapshots[:3])
    expanded = live_output.expand([0, 1, 2], 4)
    active = np.array([True, True, True, False])
    decoded = decode_action_batch(
        model, expanded, batch.games, batch.snapshots, active, stochastic=False
    )
    assert [t.command.kind if t else None for t in decoded.traces] == [2, 2, 0, None]
    assert len(decoded.traces[0].choices[1].candidates) == 218
    assert len(decoded.traces[1].choices[1].candidates) == 637
    logs, entropies = evaluate_actions(model, live_output, decoded.traces[:3])
    torch.testing.assert_close(logs, decoded.log_probs[:3])
    torch.testing.assert_close(entropies, decoded.entropies[:3])
    results = batch.step(decoded.commands).results
    assert all(result.accepted for result in results[:3])


def test_plain_policy_archive_conversion_preserves_weights_and_rejects_bundles(
    tmp_path,
):
    original = GamePolicy(ModelConfig(16, 2, 1))
    dimensions = asdict(original.config)
    dimensions.pop("use_hand_head")
    dimensions["use_hand_ranker"] = False
    payload = {
        "schema_version": 1,
        "architecture": "shared_attention_v1",
        "model_config": dimensions,
        "resource_limits": asdict(original.limits),
        "state_dict": original.state_dict(),
    }
    source, target = tmp_path / "old.pt", tmp_path / "new.pt"
    torch.save(payload, source)
    converted = convert_checkpoint(source, target)
    assert converted.policies["blind"].hand_head is None
    for key, value in original.state_dict().items():
        torch.testing.assert_close(value, converted.policies["blind"].state_dict()[key], rtol=0, atol=0)
    dimensions["use_hand_ranker"] = True
    torch.save(payload, source)
    with pytest.raises(ValueError, match="original hand-practice archive"):
        convert_checkpoint(source, tmp_path / "bundle.pt")
    assert not (tmp_path / "bundle.pt").exists()
