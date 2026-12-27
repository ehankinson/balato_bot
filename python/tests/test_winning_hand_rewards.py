from conftest import paired_fixture
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from simulation.decoder import Command, pack_commands
from simulation.env import BatchEnv, EpisodeState, GameEnv
from simulation.policy import GamePolicy, ModelConfig
from simulation.ppo import PPOUpdateMetrics
from simulation.reward import (
    ANTE1_FINISH_REWARDS,
    ANTE1_MILESTONE_REWARDS,
    ANTE1_REWARDS,
    ANTE2_REWARDS,
    ANTE4_REWARDS,
    transition_reward,
)
from simulation.rollout import collect_runs
from simulation.training_config import TrainingConfig
from simulation.training_logging import write_iteration_metrics

import balatro_engine as engine

FIXTURE = str(Path(__file__).parent / "fixtures/winning_hand_entries.json")
SHAPED_REWARDS = replace(ANTE1_REWARDS, avoidable_discard=-5.0, strong_hand_discard=-1.0)


@pytest.fixture(scope="module", autouse=True)
def single_threaded():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize(
    "action,available,outcome,accepted,expected",
    [
        (2, True, "win", True, 75),
        (2, False, "win", True, 75),
        (2, True, "continue", True, -15),
        (2, False, "continue", True, 0),
        (3, True, "continue", True, -15),
        (3, False, "continue", True, 0),
        (2, True, "loss", True, -40),
        (2, False, "loss", True, -25),
        (3, True, "continue", False, -0.1),
        (16, True, "continue", True, 0),
    ],
)
def test_flexible_rewards_only_penalize_missed_certified_wins(
    action, available, outcome, accepted, expected
):
    game = engine.new(0)
    Command(0, source=0).apply(game)
    before = game.observe()
    before["blind.cat"][0] = 2
    after = deepcopy(before)
    if outcome == "win":
        after["run.counts"][1] += 1
        after["run.cat"][0] = 2
    elif outcome == "loss":
        after["run.flags"][0] = True
    assert (
        transition_reward(
            before,
            after,
            accepted,
            command_kind=action,
            winning_hand_available=available,
        )
        == expected
    )


@pytest.mark.parametrize("blind,expected", [(0, 0), (1, 0), (2, 100)])
def test_ante_profile_keeps_clear_and_death_rewards(blind, expected):
    game = engine.new(0)
    Command(0, source=0).apply(game)
    before = game.observe()
    before["blind.cat"][0] = blind
    after = deepcopy(before)
    after["run.counts"][1] += 1
    after["run.cat"][0] = 2
    assert (
        transition_reward(
            before,
            after,
            True,
            ANTE1_REWARDS,
            command_kind=2,
            winning_hand_available=True,
        )
        == expected
    )
    after = deepcopy(before)
    after["run.flags"][0] = True
    assert (
        transition_reward(
            before,
            after,
            True,
            ANTE1_REWARDS,
            command_kind=2,
            winning_hand_available=True,
        )
        == -100
    )


@pytest.mark.parametrize("ante,rewards", [(0, (0, 0, 0)), (1, (0, 0, 10)), (2, (25, 50, 75))])
@pytest.mark.parametrize("blind", [0, 1, 2])
def test_ante_two_profile_rewards_only_completion_of_first_ante(ante, rewards, blind):
    game = engine.new(0)
    Command(0, source=0).apply(game)
    before = game.observe()
    before["run.counts"][0] = ante
    before["blind.cat"][0] = blind
    after = deepcopy(before)
    after["run.counts"][1] += 1
    after["run.cat"][0] = 2
    assert transition_reward(before, after, True, ANTE2_REWARDS) == rewards[blind]
    assert transition_reward(before, after, False, ANTE2_REWARDS) == 0
    after["run.flags"][0] = True
    assert transition_reward(before, after, True, ANTE2_REWARDS) == -100


@pytest.mark.parametrize("ante,terminal,reward", [(1, False, 10), (2, True, 75)])
def test_ante_two_objective_continues_after_first_boss_and_stops_after_second(ante, terminal, reward):
    game = engine.new(0)
    Command(0, source=0).apply(game)
    before = game.observe()
    before["run.counts"][0] = ante
    before["blind.cat"][0] = 2
    after = deepcopy(before)
    after["run.counts"][1] += 1
    after["run.cat"][0] = 2
    state = EpisodeState(20, 3, ANTE2_REWARDS, stop_after_ante=2)
    state.reset(before)
    result = state.finish(after, True, None, 2, 2000, 1600)
    assert result.reward == reward
    assert result.terminated == terminal
    assert result.end_reason == ("win" if terminal else None)


@pytest.mark.parametrize("batched", [False, True])
def test_known_winning_hand_is_rewarded_and_missed_wins_are_penalized(batched):
    def start():
        if batched:
            env = BatchEnv([0], boss_dataset=FIXTURE)
            return env, lambda c: env.step(pack_commands([c])).results[0]
        env = GameEnv(boss_dataset=FIXTURE)
        env.reset(0)
        return env, env.step

    _env, step = start()
    rejected = step(Command(2, targets=(99,)))
    assert not rejected.accepted and rejected.reward == -0.1
    discard = step(Command(3, targets=(0,)))
    assert discard.accepted and discard.winning_hand_available and discard.reward == -15
    _env, step = start()
    missed = step(Command(2, targets=(0,)))
    assert missed.accepted and missed.winning_hand_available and missed.reward == -15
    assert not missed.terminated
    _env, step = start()
    won = step(Command(2, targets=(1, 2, 3, 5)))
    assert won.completed_blind_score == 744 and won.completed_blind_target == 600
    assert won.reward == 75 and won.terminated and won.end_reason == "win"


def test_discard_and_play_remain_neutral_without_a_known_winner():
    env = GameEnv(boss_dataset=FIXTURE)
    env.reset(1)
    assert not env.game.has_certain_winning_hand()
    discarded = env.step(Command(3, targets=(0,)))
    assert discarded.reward == 0 and not discarded.winning_hand_available
    env.reset(1)
    played = env.step(Command(2, targets=(0,)))
    assert played.reward == 0 and not played.winning_hand_available


def test_native_queries_preserve_game_state_and_validate_active_slots():
    games = engine.new_batch(np.array([0, 1], dtype=np.uint64))
    games.step(pack_commands([Command(0, source=0), None]))
    before = games.observe()
    queried = games.certain_winning_hands(np.array([True, False], dtype=np.bool_))
    assert queried.shape == (2,) and not queried[1]
    for key in before:
        np.testing.assert_array_equal(games.observe()[key], before[key], err_msg=key)
    with pytest.raises(ValueError):
        games.certain_winning_hands(np.array([True], dtype=np.bool_))
    with pytest.raises(ValueError):
        games.certain_winning_hands(np.array([True, True], dtype=np.bool_))


def test_single_and_batch_feedback_match_and_inactive_slots_are_untouched():
    batch = BatchEnv([0, 1], boss_dataset=FIXTURE)
    before = batch.snapshots[1]
    result = batch.step(pack_commands([Command(3, targets=(0,)), None]))
    assert result.results[0].reward == -15 and result.results[1] is None
    for key, value in before.items():
        np.testing.assert_array_equal(batch.snapshots[1][key], value)
    single = GameEnv(boss_dataset=FIXTURE)
    single.reset(0)
    expected = single.step(Command(3, targets=(0,)))
    assert result.results[0].reward == expected.reward
    for key in expected.observation:
        np.testing.assert_array_equal(
            batch.snapshots[0][key], expected.observation[key]
        )


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("rewards", [ANTE1_REWARDS, ANTE2_REWARDS])
@pytest.mark.parametrize("seed,expected", [(193, -5), (0, 0)])
def test_ante_rewards_detect_winning_discards_without_a_boss_dataset(
    batched, rewards, seed, expected
):
    winning = expected == -5
    expected = rewards.avoidable_discard if winning else 0
    if batched:
        env = BatchEnv([seed, 1], rewards=rewards)
        untouched = deepcopy(env.snapshots[1])

        def step(command):
            result = env.step(pack_commands([command, None]))
            assert result.results[1] is None
            return result.results[0]

    else:
        env = GameEnv(rewards=rewards)
        env.reset(seed)
        step = env.step
    assert step(Command(0, source=0)).reward == 0
    rejected = step(Command(3, targets=(99,)))
    assert not rejected.accepted and rejected.reward == 0
    result = step(Command(3, targets=(0,)))
    assert result.accepted and result.reward == expected
    assert result.winning_hand_available == (winning and rewards.avoidable_discard != 0)
    if batched:
        for key, value in untouched.items():
            np.testing.assert_array_equal(env.snapshots[1][key], value)


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("blind,prefix_length", [(0, 2), (1, 5), (2, 11)])
def test_ante_discard_penalty_applies_to_every_blind(batched, blind, prefix_length):
    commands = [
        Command(0, source=0),
        Command(2, targets=(0, 1, 4, 5, 6)),
        Command(2, targets=(0, 1, 3, 6, 7)),
        Command(12),
        Command(0, source=1),
        Command(2, targets=(0, 1, 3, 4, 7)),
        Command(2, targets=(0, 1, 2, 3, 5)),
        Command(12),
        Command(0, source=2),
        Command(3, targets=(1, 2, 3, 6)),
        Command(2, targets=(0, 1, 2, 3, 4)),
    ]
    if batched:
        env = BatchEnv([0], decks=[engine.Deck.Checkered], rewards=SHAPED_REWARDS)

        def step(command):
            return env.step(pack_commands([command])).results[0]

    else:
        env = GameEnv(deck=engine.Deck.Checkered, rewards=SHAPED_REWARDS)
        env.reset(0)
        step = env.step
    for command in commands[:prefix_length]:
        assert step(command).accepted
    result = step(Command(3, targets=(0,)))
    assert result.accepted and result.reward == -5
    assert result.winning_hand_available
    assert result.observation["blind.cat"][0] == blind


@pytest.mark.parametrize("batched", [False, True])
def test_disabling_teacher_rewards_leaves_winning_discards_neutral(batched):
    rewards = replace(ANTE1_REWARDS, avoidable_discard=0, strong_hand_discard=0)
    if batched:
        env = BatchEnv([193], small_blind_only=True, rewards=rewards)
        result = env.step(pack_commands([Command(3, targets=(0,))])).results[0]
    else:
        env = GameEnv(small_blind_only=True, rewards=rewards)
        env.reset(193)
        result = env.step(Command(3, targets=(0,)))
    assert result.accepted and result.reward == 0
    assert not result.winning_hand_available


@pytest.mark.parametrize("batched", [False, True])
def test_ante_profile_does_not_add_a_missed_play_penalty(batched):
    if batched:
        env = BatchEnv([193], small_blind_only=True, rewards=ANTE1_REWARDS)
        result = env.step(pack_commands([Command(2, targets=(0,))])).results[0]
    else:
        env = GameEnv(small_blind_only=True, rewards=ANTE1_REWARDS)
        env.reset(193)
        assert env.game.has_certain_winning_hand()
        result = env.step(Command(2, targets=(0,)))
    assert result.accepted and not result.terminated and result.reward == 0


@pytest.mark.parametrize(
    "winning,strong,hands,action,accepted,expected",
    [
        (True, True, 2, 3, True, -5),
        (True, True, 1, 3, True, -5),
        (False, True, 2, 3, True, -1),
        (False, True, 1, 3, True, 0),
        (False, False, 4, 3, True, 0),
        (False, True, 4, 2, True, 0),
        (False, True, 4, 3, False, 0),
    ],
)
@pytest.mark.parametrize("config", [ANTE1_REWARDS, ANTE2_REWARDS])
def test_strong_discard_rewards_are_conditional_and_never_stack(
    winning, strong, hands, action, accepted, expected, config
):
    if winning:
        expected = config.avoidable_discard
    elif expected == -1:
        expected = config.strong_hand_discard
    game = engine.new(2)
    Command(0, source=0).apply(game)
    before = game.observe()
    before["blind.counts"][0] = hands
    assert transition_reward(
        before,
        before,
        accepted,
        config,
        command_kind=action,
        winning_hand_available=winning,
        strong_hand_available=strong,
    ) == expected


@pytest.mark.parametrize("batched", [False, True])
def test_discarding_a_strong_nonwinning_hand_gets_one_point_penalty(batched):
    # Red/White seed 2 starts with a 240-point hand against 300.
    if batched:
        env = BatchEnv([2, 0], rewards=SHAPED_REWARDS, small_blind_only=True)
        untouched = deepcopy(env.snapshots[1])

        def step(command):
            result = env.step(pack_commands([command, None]))
            assert result.results[1] is None
            return result.results[0]

    else:
        env = GameEnv(rewards=SHAPED_REWARDS, small_blind_only=True)
        env.reset(2)
        assert env.game.has_certain_strong_hand()
        assert not env.game.has_certain_winning_hand()
        step = env.step
    rejected = step(Command(3, targets=(99,)))
    assert not rejected.accepted and rejected.reward == 0
    result = step(Command(3, targets=(0,)))
    assert result.accepted and result.reward == -1
    assert result.strong_hand_available and not result.winning_hand_available
    if batched:
        for key, value in untouched.items():
            np.testing.assert_array_equal(env.snapshots[1][key], value)


@pytest.mark.parametrize("batched", [False, True])
def test_strong_hand_penalty_is_disabled_with_one_hand_remaining(batched):
    if batched:
        env = BatchEnv([5], rewards=SHAPED_REWARDS, small_blind_only=True)

        def step(command):
            return env.step(pack_commands([command])).results[0]

    else:
        env = GameEnv(rewards=SHAPED_REWARDS, small_blind_only=True)
        env.reset(5)
        step = env.step
    for _ in range(3):
        assert step(Command(2, targets=(0,))).accepted
    # There is a 200-point hand against 263 remaining, but it cannot win now.
    if not batched:
        assert env.game.has_certain_strong_hand()
        assert not env.game.has_certain_winning_hand()
    result = step(Command(3, targets=(0,)))
    assert result.accepted and result.reward == 0
    assert not result.strong_hand_available and not result.winning_hand_available


def test_strong_batch_queries_validate_slots_and_preserve_live_state():
    games = engine.new_batch(np.array([2, 0], dtype=np.uint64))
    games.step(pack_commands([Command(0, source=0), None]))
    before = games.observe()
    assert games.certain_strong_hands(np.array([True, False])).tolist() == [True, False]
    for key in before:
        np.testing.assert_array_equal(games.observe()[key], before[key], err_msg=key)
    with pytest.raises(ValueError):
        games.certain_strong_hands(np.array([True]))
    with pytest.raises(ValueError):
        games.certain_strong_hands(np.array([True, True]))


@pytest.mark.parametrize("batched", [False, True])
def test_ante_death_penalty_applies_to_real_losses(batched):
    if batched:
        env = BatchEnv([1], rewards=ANTE1_REWARDS, small_blind_only=True)

        def step(command):
            return env.step(pack_commands([command])).results[0]

    else:
        env = GameEnv(rewards=ANTE1_REWARDS, small_blind_only=True)
        env.reset(1)
        step = env.step
    for _ in range(4):
        result = step(Command(2, targets=(0, 1, 2, 3, 4)))
    assert result.accepted and result.terminated and result.end_reason == "loss"
    assert result.reward == -100


@pytest.mark.parametrize("strong", [False, True])
def test_rollout_retains_feedback_and_logs_avoidable_decisions(strong):
    torch.manual_seed(11)
    model = GamePolicy(ModelConfig(16, 2, 1))
    with torch.no_grad():
        model.action_head.weight.zero_()
        model.action_head.bias.fill_(-1000)
        model.action_head.bias[3] = 1000
    episodes = collect_runs(
        paired_fixture(model),
        [2 if strong else 0],
        [engine.Deck.Red],
        [engine.Stake.White],
        1,
        1,
        boss_dataset=None if strong else FIXTURE,
        rewards=SHAPED_REWARDS if strong else None,
        small_blind_only=strong,
        stochastic=False,
    )
    transition = episodes[0].transitions[0]
    expected = -1 if strong else -15
    assert transition.winning_hand_available == (not strong)
    assert transition.strong_hand_available == strong
    assert transition.reward == expected
    values = {}
    summary = write_iteration_metrics(
        SimpleNamespace(add_scalar=lambda k, v, step: values.update({k: v})),
        1,
        episodes,
        PPOUpdateMetrics(0, 0, 0, 1),
        rollout_seconds=1,
        train_seconds=0,
        eval_seconds=0,
        save_seconds=0,
        total_seconds=1,
        track_delayed_wins=True,
    )
    assert summary["rollout/delayed_wins"] == int(not strong)
    assert summary["rollout/avoidable_discards"] == int(not strong)
    assert summary["rollout/strong_hand_discards"] == int(strong)
    assert summary["rollout/missed_winning_plays"] == 0
    assert summary["rollout/average_reward"] == expected


@pytest.mark.parametrize("ante", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("blind,points", [(0, 25), (1, 50), (2, 75)])
def test_ante_four_reward_and_success(monkeypatch, ante, blind, points):
    monkeypatch.setenv("BALATRO_REWARD_PROFILE", "ante4")
    monkeypatch.setenv("BALATRO_STOP_AFTER_ANTE", "4")
    config = TrainingConfig.from_env()
    assert config.rewards == ANTE4_REWARDS
    game = engine.new(0)
    Command(0, source=0).apply(game)
    before = game.observe()
    before["run.counts"][0] = ante
    before["blind.cat"][0] = blind
    after = deepcopy(before)
    after["run.counts"][1] += 1
    after["run.cat"][0] = 2
    if blind == 2:
        after["run.counts"][0] += 1
    state = EpisodeState(20, 3, config.rewards, stop_after_ante=config.stop_after_ante)
    state.reset(before)
    result = state.finish(after, True, None, 2, 2000, 1600)
    assert result.reward == (points if ante == 4 else 0)
    won = ante == 4 and blind == 2
    assert result.terminated == won
    assert result.end_reason == ("win" if won else None)
    assert transition_reward(before, after, False, config.rewards) == 0


@pytest.mark.parametrize("ante,penalty", [(0, -100), (1, -100), (2, -75), (3, -50), (4, -50)])
def test_ante_four_death_uses_current_ante_without_shaping(ante, penalty):
    game = engine.new(0)
    Command(0, source=0).apply(game)
    before = game.observe()
    before["run.counts"][0] = ante
    after = deepcopy(before)
    after["run.flags"][0] = True
    state = EpisodeState(20, 3, ANTE4_REWARDS, stop_after_ante=4)
    state.reset(before)
    result = state.finish(after, True, None, 2, 100, 1600, winning_hand_available=True)
    assert result.reward == penalty
    assert result.terminated and result.end_reason == "loss"


@pytest.mark.parametrize("batched", [False, True])
def test_finish_profile_charges_each_delay_until_the_blind_clears(monkeypatch, batched):
    monkeypatch.setenv("BALATRO_REWARD_PROFILE", "ante1_finish")
    rewards = TrainingConfig.from_env().rewards
    assert rewards == ANTE1_FINISH_REWARDS
    if batched:
        env = BatchEnv([193, 0], rewards=rewards)

        def step(command):
            result = env.step(pack_commands([command, None]))
            assert result.results[1] is None
            return result.results[0]

    else:
        env = GameEnv(rewards=rewards)
        env.reset(193)
        step = env.step

    assert step(Command(0, source=0)).reward == 0
    invalid = step(Command(3, targets=(99,)))
    assert not invalid.accepted and invalid.reward == 0
    for command in (
        Command(16, order=tuple(reversed(range(8)))),
        Command(3, targets=(0,)),
        Command(2, targets=(0,)),
    ):
        result = step(command)
        assert result.accepted and result.winning_hand_available
        assert result.reward == -25
    clear = step(Command(2, targets=(1, 2, 3, 4, 5)))
    assert clear.accepted and clear.completed_blind_target == 300
    assert clear.reward == 0


@pytest.mark.parametrize("batched", [False, True])
def test_finish_profile_stops_charging_when_winner_is_gone(batched):
    commands = [Command(0, source=0), Command(3, targets=(0,)), Command(2, targets=(0,))]
    if batched:
        env = BatchEnv([193], rewards=ANTE1_FINISH_REWARDS)
        results = [env.step(pack_commands([c])).results[0] for c in commands]
    else:
        env = GameEnv(rewards=ANTE1_FINISH_REWARDS)
        env.reset(193)
        results = [env.step(c) for c in commands]
    assert all(r.accepted for r in results)
    assert [r.reward for r in results] == [0, -25, 0]
    assert not results[-1].winning_hand_available


@pytest.mark.parametrize(
    "clear,available,expected",
    [(True, True, 100), (False, True, -125), (False, False, -100)],
)
def test_finish_profile_boss_outcome(clear, available, expected):
    game = engine.new(193)
    Command(0, source=0).apply(game)
    before = game.observe()
    before["blind.cat"][0] = 2
    after = deepcopy(before)
    if clear:
        after["run.counts"][1] += 1
    else:
        after["run.flags"][0] = True
    assert transition_reward(
        before,
        after,
        True,
        ANTE1_FINISH_REWARDS,
        command_kind=2,
        winning_hand_available=available,
    ) == expected


@pytest.mark.parametrize(
    "options",
    [
        {"stop_after_ante": 2},
        {"stop_after_ante": 4},
        {"stop_after_ante": 0},
        {"small_blind_only": True},
        {"boss_dataset": FIXTURE},
    ],
)
def test_finish_profile_is_only_for_full_ante_one(options):
    with pytest.raises(ValueError, match="full Ante 1"):
        TrainingConfig(rewards=ANTE1_FINISH_REWARDS, **options)


def test_milestone_profile_is_only_for_full_ante_one(monkeypatch):
    monkeypatch.setenv("BALATRO_REWARD_PROFILE", "ante1_milestone")
    config = TrainingConfig.from_env()
    assert config.rewards == ANTE1_MILESTONE_REWARDS
    for options in (
        dict(stop_after_ante=4),
        dict(small_blind_only=True),
        dict(boss_dataset=FIXTURE),
    ):
        with pytest.raises(ValueError, match="full Ante 1"):
            replace(config, **options)


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("seed,expected", [(18, 0), (19, -10), (0, 0)])
def test_milestone_discard_checks_every_winner_before_drawing(batched, seed, expected):
    # Seed 18 has two winners, only one containing card 0. Seed 19 needs
    # card 0 for every winner. Seed 0 has no guaranteed win.
    if batched:
        env = BatchEnv([seed, 193], rewards=ANTE1_MILESTONE_REWARDS)

        def step(command):
            result = env.step(pack_commands([command, None]))
            assert result.results[1] is None
            return result.results[0]

    else:
        env = GameEnv(rewards=ANTE1_MILESTONE_REWARDS)
        env.reset(seed)
        step = env.step
    assert step(Command(0, source=0)).reward == 0
    rejected = step(Command(3, targets=(99,)))
    assert not rejected.accepted and rejected.reward == 0
    result = step(Command(3, targets=(0,)))
    assert result.accepted and result.reward == expected


def test_milestone_cap_is_shared_and_resets_at_blind_entry_and_episode_reset():
    env = GameEnv(rewards=ANTE1_MILESTONE_REWARDS)
    env.reset(193)
    env.step(Command(0, source=0))
    state = env.state
    obs = state.observation

    def finish(kind, accepted=True):
        return state.finish(
            obs, accepted, None, kind, 0, 300, winning_hand_available=True
        )

    assert finish(16).reward == 0
    assert finish(2, accepted=False).reward == 0
    assert finish(3).reward == -10
    assert finish(2).reward == -10
    assert finish(0, accepted=False).reward == 0
    capped = finish(3)
    assert capped.winning_hand_available and capped.reward == 0
    assert finish(0).reward == 0
    assert finish(2).reward == -10
    assert finish(2).reward == -10
    state.reset(obs)
    assert finish(3).reward == -10


@pytest.mark.parametrize("blind,points", [(0, 10), (1, 20), (2, 100)])
def test_milestone_clear_and_final_miss(blind, points):
    env = GameEnv(rewards=ANTE1_MILESTONE_REWARDS)
    env.reset(193)
    before = env.step(Command(0, source=0)).observation
    before["blind.cat"][0] = blind
    after = deepcopy(before)
    after["run.counts"][1] += 1
    after["run.cat"][0] = 2
    result = env.state.finish(
        after, True, None, 2, 600, 600, winning_hand_available=True
    )
    assert result.reward == points
    assert result.terminated == (blind == 2)
    for available, expected in [(True, -110), (False, -100)]:
        env.state.reset(before)
        lost = deepcopy(before)
        lost["run.flags"][0] = True
        result = env.state.finish(
            lost, True, None, 2, 1, 600, winning_hand_available=available
        )
        assert result.end_reason == "loss" and result.reward == expected


def test_milestone_four_missed_plays_only_cost_twenty_on_top_of_death():
    env = GameEnv(rewards=ANTE1_MILESTONE_REWARDS)
    env.reset(193)
    env.step(Command(0, source=0))
    results = [env.step(Command(2, targets=(5,))) for _ in range(4)]
    assert all(r.winning_hand_available for r in results)
    assert [r.reward for r in results] == [-10, -10, 0, -100]
    assert results[-1].end_reason == "loss"


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize(
    "seed,command,expected",
    [
        (193, Command(2, targets=(0, 1, 2, 3, 4)), 50),
        (193, Command(2, targets=(5,)), -5),
        (0, Command(2, targets=(5,)), 0),
        (18, Command(3, targets=(0,)), -5),
        (193, Command(16, order=tuple(reversed(range(8)))), -5),
        (19, Command(3, targets=(0,)), -5),
        (0, Command(3, targets=(0,)), 0),
    ],
)
def test_small_blind_finish_charges_each_delay(
    monkeypatch, batched, seed, command, expected
):
    monkeypatch.setenv("BALATRO_REWARD_PROFILE", "small_blind_finish")
    monkeypatch.setenv("BALATRO_SMALL_BLIND_ONLY", "true")
    config = TrainingConfig.from_env()
    with pytest.raises(ValueError, match="small_blind_only"):
        replace(config, small_blind_only=False)
    if batched:
        env = BatchEnv([seed], small_blind_only=True, rewards=config.rewards)

        def step(action):
            return env.step(pack_commands([action])).results[0]
    else:
        env = GameEnv(small_blind_only=True, rewards=config.rewards)
        env.reset(seed)
        step = env.step
    assert step(Command(0, source=0)).reward == 5
    result = step(command)
    assert result.accepted and result.reward == expected
    assert result.terminated == (expected == 50)


def test_small_blind_finish_delays_are_uncapped_and_stack_with_death():
    from simulation.reward import SMALL_BLIND_FINISH_REWARDS

    env = GameEnv(small_blind_only=True, rewards=SMALL_BLIND_FINISH_REWARDS)
    env.reset(193)
    assert env.step(Command(0, source=0)).reward == 5
    results = [env.step(Command(2, targets=(5,))) for _ in range(4)]
    assert [r.reward for r in results] == [-5, -5, -5, -105]
    assert results[-1].end_reason == "loss"
    env.reset(193)
    skip = env.step(Command(1, source=0))
    assert skip.terminated and skip.reward == 0
