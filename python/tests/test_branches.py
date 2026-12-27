import random
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch

import balatro_engine as engine
from simulation.agent import PairedPolicy, policy_optimizers
from simulation.boss_curriculum import observation_digest
from simulation.branches import (
    Position,
    collect_comparisons,
    compare_position,
    learn_comparisons,
    sample_positions,
)
from simulation.decoder import Command, pack_commands
from simulation.encoder import unbatch_observations
from simulation.env import EpisodeState
from simulation.policy import ModelConfig
from simulation.reward import ANTE1_REWARDS, ANTE2_TERMINAL_REWARDS
from simulation.training_config import TrainingConfig


@pytest.mark.parametrize("ante", [1, 2])
@pytest.mark.parametrize("blind", [0, 1, 2])
@pytest.mark.parametrize("death", [True, False])
def test_terminal_ante_two(monkeypatch, ante, blind, death):
    monkeypatch.setenv("BALATRO_REWARD_PROFILE", "ante2_terminal")
    monkeypatch.setenv("BALATRO_STOP_AFTER_ANTE", "2")
    config = TrainingConfig.from_env()
    game = engine.new(17)
    Command(0, source=0).apply(game)
    before = game.observe()
    before["run.counts"][0] = ante
    before["blind.cat"][0] = blind
    after = deepcopy(before)
    after["run.flags"][0] = death
    after["run.counts"][1] += int(not death)
    state = EpisodeState(20, 3, config.rewards, stop_after_ante=2)
    state.reset(before)
    result = state.finish(after, True, None, 2, 100, 600, winning_hand_available=True)
    won = not death and ante == 2 and blind == 2
    assert result.reward == (-100 if death else 100 if won else 0)
    assert result.terminated == (death or won)


def test_branch_profile_guard():
    with pytest.raises(ValueError, match="ante2_terminal"):
        TrainingConfig(branch_interval=10)
    with pytest.raises(ValueError, match="Ante 2"):
        TrainingConfig(rewards=ANTE2_TERMINAL_REWARDS)
    with pytest.raises(ValueError, match="branch_interval"):
        TrainingConfig(branch_interval=-1)


@pytest.mark.parametrize(
    "field,invalid",
    [
        ("branch_futures", 0),
        ("branch_actions", 2),
        ("branch_actions", 7),
        ("branch_positions_per_role", 0),
    ],
)
def test_branch_budget_validation(field, invalid):
    with pytest.raises(ValueError, match=field):
        TrainingConfig(**{field: invalid})


def test_branch_requires_value_head_and_full_ante():
    with pytest.raises(ValueError, match="use_action_value"):
        TrainingConfig(branch_interval=1, rewards=ANTE1_REWARDS)
    with pytest.raises(ValueError, match="full ante1"):
        TrainingConfig(branch_interval=1, rewards=ANTE1_REWARDS, small_blind_only=True)


def test_unopened_pack_is_resampled_without_changing_the_shop():
    games = engine.new_batch(np.zeros(3, dtype=np.uint64))
    games.step(pack_commands([Command(0, source=0)] * 3))
    for _ in range(4):
        result = games.step(pack_commands([Command(2, targets=(0, 1, 2, 3, 4))] * 3))
        if result["phases"][0] == 2:
            break
    assert list(result["phases"]) == [2] * 3
    before = list(map(observation_digest, unbatch_observations(games.observe())))
    games.resample_futures(np.array([42, 42, 43], dtype=np.uint64))
    assert before == list(
        map(observation_digest, unbatch_observations(games.observe()))
    )
    result = games.step(pack_commands([Command(7, source=0)] * 3))
    assert all(result["accepted"])
    options = games.observe()["pack_options.cat"]
    assert np.array_equal(options[0], options[1])
    assert not np.array_equal(options[0], options[2])


def test_resample_preserves_position_and_changes_draw():
    games = engine.new_batch(np.array([10] * 3, dtype=np.uint64))
    games.step(pack_commands([Command(0, source=0)] * 3))
    before = list(map(observation_digest, unbatch_observations(games.observe())))
    with pytest.raises(ValueError):
        games.resample_futures(np.array([42], dtype=np.uint64))
    games.resample_futures(np.array([42, 42, 43], dtype=np.uint64))
    assert before == list(
        map(observation_digest, unbatch_observations(games.observe()))
    )
    games.step(pack_commands([Command(3, targets=(0, 1, 2, 3))] * 3))
    after = list(map(observation_digest, unbatch_observations(games.observe())))
    assert after[0] == after[1] != after[2]


def test_counterfactuals_and_owner_gradient():
    torch.manual_seed(42)
    config = TrainingConfig(
        model=ModelConfig(16, 2, 1, use_blind_advice=True, use_action_value=True),
        rewards=ANTE2_TERMINAL_REWARDS,
        stop_after_ante=2,
        branch_interval=10,
        decks=("Red",),
    )
    agent = PairedPolicy(config.model).eval()
    position = Position(10, "Red", (), observation_digest(engine.new(10).observe()))
    with pytest.raises(RuntimeError, match="diverged"):
        compare_position(agent, replace(position, digest="bad"), config, 51)
    comparison = compare_position(agent, position, config, 51)
    assert comparison.completed == 8
    assert {t.command.kind for t in comparison.traces} == {0, 1}
    cutoff = compare_position(agent, position, replace(config, horizon=1), 51)
    assert cutoff.completed == 0
    before = {k: v.clone() for k, v in agent.state_dict().items()}
    optimizer = policy_optimizers(agent, 0.001)["shop"]
    assert not learn_comparisons(agent, "shop", [cutoff], optimizer, config)
    assert all(torch.equal(before[k], v) for k, v in agent.state_dict().items())
    tie = learn_comparisons(
        agent, "shop", [replace(comparison, wins=[4, 4])], optimizer, config
    )
    assert tie["preference_loss"] == 0 and "predicted_best" not in tie
    assert not torch.equal(
        before["policies.shop.action_value_head.2.bias"],
        agent.policies["shop"].action_value_head[2].bias,
    )
    policy = agent.policies["shop"]

    def predictions():
        with torch.no_grad():
            output, _ = agent.decision_output(policy, [comparison.observation] * 2)
            values = policy.action_win_logits(
                output, [t.command for t in comparison.traces]
            )
            actions = output.action_logits[
                0, [t.command.kind for t in comparison.traces]
            ]
            return float(values.diff().item()), float(actions.diff().item())

    initial = predictions()
    for _ in range(5):
        metrics = learn_comparisons(
            agent, "shop", [replace(comparison, wins=[0, 8])], optimizer, config
        )
    assert metrics["preference_loss"] > 0
    assert all(a > b for a, b in zip(predictions(), initial))
    changed = [
        k for k, v in agent.state_dict().items() if not torch.equal(before[k], v)
    ]
    assert changed and all(k.startswith("policies.shop.") for k in changed)


def test_rollout_prefix_replay_and_blind_update():
    from simulation.rollout import collect_runs
    from simulation.rollout_pool import RolloutPool

    torch.manual_seed(18)
    config = TrainingConfig(
        model=ModelConfig(16, 2, 1, use_hand_head=True, use_action_value=True),
        rewards=ANTE2_TERMINAL_REWARDS,
        stop_after_ante=2,
        branch_interval=10,
        decks=("Red",),
    )
    model = PairedPolicy(config.model).eval()
    seeds = [12, 13]
    episodes = collect_runs(
        model,
        seeds,
        [engine.Deck.Red] * 2,
        [engine.Stake.White] * 2,
        64,
        rewards=config.rewards,
        stop_after_ante=2,
    )
    config = replace(
        config, branch_positions_per_role=2, branch_actions=4, branch_futures=3
    )
    jobs = sample_positions(episodes, seeds, ["Red"] * 2, config, random.Random(2))
    assert jobs and len(jobs) <= 4
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with RolloutPool(1, config.model, config.limits) as pool:
        results = collect_comparisons(
            model, pool, episodes, seeds, ["Red"] * 2, config, 1
        )["blind"]
        torch.manual_seed(90)
        repeat = collect_comparisons(
            model, pool, episodes, seeds, ["Red"] * 2, config, 1
        )["blind"]
    assert results and all(
        torch.equal(before[k], v) for k, v in model.state_dict().items()
    )
    for a, b in zip(results, repeat, strict=True):
        assert a.completed == 3 and a.wins == b.wins
        assert [t.command for t in a.traces] == [t.command for t in b.traces]
        assert 2 <= len({t.command for t in a.traces}) == len(a.traces) <= 4
        if a.observation["action_kinds"][3]:
            assert {2, 3} <= {t.command.kind for t in a.traces}
    first = results[0]
    forced = replace(first, wins=[0] + [3] * (len(first.traces) - 1))
    opt = policy_optimizers(model, 0.001)
    assert (
        learn_comparisons(model, "blind", [forced], opt["blind"], config)[
            "gradient_norm"
        ]
        > 0
    )
    assert all(
        torch.equal(before[k], v)
        for k, v in model.state_dict().items()
        if k.startswith("policies.shop.")
    )


def test_action_value_checkpoint_transfer_and_resume(tmp_path):
    from simulation.training_evaluation import load_checkpoint, save_checkpoint

    torch.manual_seed(7)
    config = TrainingConfig(model=ModelConfig(16, 2, 1))
    source = PairedPolicy(config.model)
    path = tmp_path / "base.pt"
    save_checkpoint(path, source, policy_optimizers(source, 1e-3), 3, None, config)
    config = replace(
        config,
        model=replace(config.model, use_action_value=True),
        branch_interval=1,
        rewards=ANTE1_REWARDS,
    )
    model = PairedPolicy(config.model)
    optimizers = policy_optimizers(model, 1e-3)
    with pytest.raises(ValueError, match="configuration"):
        load_checkpoint(path, model, optimizers, True)
    load_checkpoint(path, model)
    assert all(
        torch.equal(v, model.state_dict()[k]) for k, v in source.state_dict().items()
    )
    path = tmp_path / "branch.pt"
    save_checkpoint(path, model, optimizers, 4, None, config)
    restored = PairedPolicy(config.model)
    assert (
        load_checkpoint(
            path, restored, policy_optimizers(restored, 1e-3), True
        ).iterations_completed
        == 4
    )
    assert all(
        torch.equal(v, restored.state_dict()[k]) for k, v in model.state_dict().items()
    )


def test_confident_shop_compares_both_packs_and_predicts_before_simulation():
    torch.manual_seed(32)
    config = TrainingConfig(
        model=ModelConfig(16, 2, 1, use_action_value=True),
        branch_interval=1,
        rewards=ANTE1_REWARDS,
        branch_futures=2,
    )
    model = PairedPolicy(config.model).eval()
    with torch.no_grad():
        model.policies["shop"].action_head.bias[12] = 100
    game = engine.new(0)
    prefix = [Command(0, source=0)]
    prefix[0].apply(game)
    for _ in range(4):
        prefix.append(Command(2, targets=(0, 1, 2, 3, 4)))
        prefix[-1].apply(game)
        if int(game.observe()["run.cat"][0]) == 2:
            break
    position = Position(0, "Red", tuple(prefix), observation_digest(game.observe()))
    first = compare_position(model, position, config, 42)
    second = compare_position(model, position, config, 43)
    actions = [t.command for t in first.traces]
    assert actions[0] == Command(12)
    assert {Command(7, source=0), Command(7, source=1), Command(6)} <= set(actions)
    assert first.predictions == second.predictions
    assert len(first.predictions) == len(actions)
    assert all(0 < p < 1 for p in first.predictions)
    assert (
        first.predictions[actions.index(Command(7, source=0))]
        != first.predictions[actions.index(Command(7, source=1))]
    )
