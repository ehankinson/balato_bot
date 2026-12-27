from dataclasses import replace

import numpy as np
import pytest
import torch
from conftest import paired_fixture

import balatro_engine as engine
from simulation.agent import policy_optimizers
from simulation.decoder import Command, evaluate_actions
from simulation.env import EpisodeState, GameEnv
from simulation.policy import GamePolicy, ModelConfig
from simulation.ppo import compute_gae, update_policy
from simulation.reward import (
    ANTE1_REWARDS,
    ANTE2_REWARDS,
    RewardConfig,
    transition_reward,
)
from simulation.rollout import collect_episode
from simulation.training_config import TrainingConfig


@pytest.fixture(scope="module", autouse=True)
def single_threaded():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_seeded_baseline_traverses_full_game_boundaries_with_retained_snapshots():
    env = GameEnv(horizon=30)
    first = env.reset(0)
    assert env.step(Command(0, source=0)).observation["run.cat"][0] == 1
    before = env.observation
    expected = {key: array.copy() for key, array in before.items()}
    for _ in range(4):
        result = env.step(Command(2, targets=(0, 1, 2, 3, 4)))
        if result.observation["run.cat"][0] != 1:
            break
    assert result.observation["run.cat"][0] == 2
    assert result.reward == pytest.approx(25.0)
    assert not result.terminated
    assert env.step(Command(7, source=0)).observation["run.cat"][0] == 3
    assert env.step(Command(13)).observation["run.cat"][0] == 2
    assert env.step(Command(12)).observation["run.cat"][0] == 0
    env.step(Command(0, source=1))
    for _ in range(4):
        result = env.step(Command(2, targets=(0,)))
        if result.terminated:
            break
    assert result.terminated and not result.truncated
    assert result.end_reason == "loss" and result.reward == pytest.approx(-25.0)
    assert first["run.cat"][0] == 0
    for key, value in expected.items():
        np.testing.assert_array_equal(before[key], value)
    with pytest.raises(RuntimeError, match="reset"):
        env.step(Command(15, order=()))


@pytest.mark.parametrize("seed, final_score", [(0, 472), (1, 252)])
def test_completed_blind_score_includes_final_hand_once(seed, final_score):
    env = GameEnv(horizon=20)
    env.reset(seed)
    assert env.step(Command(0, source=0)).completed_blind_score is None
    for _ in range(3):
        assert (
            env.step(Command(2, targets=tuple(range(5)))).completed_blind_score is None
        )
    result = env.step(Command(2, targets=tuple(range(5))))
    assert result.completed_blind_score == final_score
    assert type(result.completed_blind_score) is int
    assert result.completed_blind_target == env.game.blind_target
    assert type(result.completed_blind_target) is int
    assert result.completed_blind_target > 0
    assert not result.observation["blind.visible"].any()
    if not result.terminated:
        # Shop actions retain the engine's last score, but must not count it again.
        rejected = env.step(Command(4, source=1000))
        assert not rejected.accepted and rejected.completed_blind_score is None
        assert env.step(Command(7, source=0)).completed_blind_score is None
        assert env.step(Command(13)).completed_blind_score is None
        assert env.step(Command(12)).completed_blind_score is None
        assert env.step(Command(1, source=1)).completed_blind_score is None


def test_unfinished_blinds_at_horizon_are_not_completed_scores():
    env = GameEnv(horizon=2)
    env.reset(0)
    env.step(Command(0, source=0))
    result = env.step(Command(2, targets=tuple(range(5))))
    assert env.game.blind_score == 44
    assert result.truncated and result.end_reason == "horizon"
    assert result.completed_blind_score is None


def test_immediate_blind_loss_counts_zero_score_not_a_missing_score():
    before = engine.new(0).observe()
    after = {key: value.copy() for key, value in before.items()}
    after["run.cat"][0] = 5
    after["run.flags"][0] = True
    state = EpisodeState(10, 3, RewardConfig())
    state.reset(before)
    result = state.finish(
        after, True, None, command_kind=0, blind_score=0, blind_target=1
    )
    assert result.terminated and result.completed_blind_score == 0


def test_rejected_commands_do_not_count_toward_horizon_or_mutate_state():
    env = GameEnv(horizon=1)
    before = env.reset(0)
    failed = env.step(Command(0, source=2))
    assert not failed.accepted and not failed.truncated and not failed.terminated
    assert env.accepted_commands == 0
    assert failed.reward == -0.1
    for key in before:
        np.testing.assert_array_equal(before[key], failed.observation[key])
    accepted = env.step(Command(0, source=0))
    assert accepted.accepted and accepted.truncated and not accepted.terminated
    assert accepted.observation["run.cat"][0] == 1
    assert accepted.end_reason == "horizon"


@pytest.mark.parametrize("horizon", [1, 10])
@pytest.mark.parametrize(
    "lost,won,reason",
    [(False, True, "win"), (True, False, "loss"), (True, True, "loss")],
)
def test_episode_outcomes_are_terminal_even_at_the_horizon(horizon, lost, won, reason):
    before = engine.new(0).observe()
    after = {key: value.copy() for key, value in before.items()}
    after["run.flags"][:2] = [lost, won]
    state = EpisodeState(horizon, 3, RewardConfig(), stop_after_ante=8)
    state.reset(before)
    result = state.finish(
        after, True, None, command_kind=0, blind_score=0, blind_target=1
    )
    assert result.terminated and not result.truncated
    assert result.end_reason == reason and state.done
    assert state.accepted_commands == 1
    assert result.reward == pytest.approx(0.0 if reason == "win" else -25.0)
    assert not before["run.flags"][:2].any()
    state.reset(before)
    assert not state.done and state.accepted_commands == 0


def test_direct_identity_reorders_remain_legal_without_reward_or_progress():
    env = GameEnv(horizon=3)
    env.reset(0)
    env.step(Command(0, source=0))
    before = env.observation
    identity = tuple(range(len(before["hand.present"])))
    results = [env.step(Command(16, order=identity)) for _ in range(2)]
    assert all(result.accepted and result.reward == 0 for result in results)
    assert results[-1].truncated and results[-1].end_reason == "horizon"
    np.testing.assert_array_equal(before["hand.cat"], env.observation["hand.cat"])
    np.testing.assert_array_equal(before["run.counts"], env.observation["run.counts"])


def test_single_env_reorder_allowance_survives_rejection_and_resets_on_progress():
    env = GameEnv(horizon=20)
    env.reset(0)
    env.step(Command(0, source=0))
    before = env.observation
    assert before["action_kinds"][16]
    assert not before["action_kinds"][15]  # No Jokers to rearrange.
    result = env.step(Command(16, order=tuple(range(7, -1, -1))))
    assert result.accepted and result.reward == 0
    assert not result.observation["action_kinds"][16]
    assert before["action_kinds"][16]  # Retained masks are not mutated.
    assert env.game.observe()["action_kinds"][16]  # Still legal in Rust.

    rejected = env.step(Command(3, targets=(99,)))
    assert not rejected.accepted
    assert not rejected.observation["action_kinds"][16]
    progressed = env.step(Command(3, targets=(0,)))
    assert progressed.accepted and progressed.reward == 0
    assert progressed.observation["action_kinds"][16]

    env.step(Command(16, order=tuple(range(7, -1, -1))))
    env.reset(0)
    assert env.step(Command(0, source=0)).observation["action_kinds"][16]


def test_loss_takes_precedence_over_accepted_command_horizon():
    env = GameEnv(horizon=5)
    env.reset(1)
    env.step(Command(0, source=0))
    for _ in range(4):
        result = env.step(Command(2, targets=(0,)))
    assert result.terminated and not result.truncated


class RejectingGame:
    def __init__(self, game, known):
        self.game, self.known = game, known

    def observe(self):
        return self.game.observe()

    def action_constraints(self, action, source=None):
        result = self.game.action_constraints(action, source=source)
        result["source_known"][:] = self.known
        return result

    def apply_action(self, *args, **kwargs):
        raise ValueError("unavailable action")


class RejectionEnv(GameEnv):
    def __init__(self, known=False):
        super().__init__(horizon=1, max_consecutive_rejections=3)
        self.known = known

    def reset(self, seed):
        observation = super().reset(seed)
        self.game = RejectingGame(self.game, self.known)
        return observation


def selecting_model():
    model = GamePolicy(ModelConfig(16, 2, 1))
    with torch.no_grad():
        model.action_head.weight.zero_()
        model.action_head.bias.fill_(-1000)
        model.action_head.bias[0] = 1000
    return model


def test_uncertain_rejections_are_recorded_with_original_likelihood_and_bounded():
    torch.manual_seed(42)
    model = selecting_model()
    episode = collect_episode(paired_fixture(model), RejectionEnv(), 0, stochastic=False)
    assert episode.end_reason == "rejection_limit"
    assert episode.accepted_commands == 0
    assert len(episode.transitions) == 3
    assert episode.transitions[-1].truncated
    assert all(
        not step.accepted and not step.trace.source_known and step.reward == -0.1
        for step in episode.transitions
    )
    output = model([step.observation for step in episode.transitions])
    logs, _ = evaluate_actions(
        model, output, [step.trace for step in episode.transitions]
    )
    torch.testing.assert_close(
        logs, torch.tensor([step.old_log_prob for step in episode.transitions])
    )
    assert all(
        step.trace.command == Command(0, source=0) for step in episode.transitions
    )
    # Inference and grad-enabled transformer kernels differ at float32 precision.
    torch.testing.assert_close(
        torch.tensor(episode.bootstrap_value),
        model([episode.final_observation]).value[0].detach(),
    )


def test_guaranteed_legal_rejection_is_reported_as_a_contract_error():
    with pytest.raises(RuntimeError, match="guaranteed-legal"):
        collect_episode(
            paired_fixture(selecting_model()), RejectionEnv(known=True), 0, stochastic=False
        )


@pytest.mark.parametrize("end_reason", ["loss", "win"])
def test_gae_bootstraps_truncations_but_not_terminal_outcomes(end_reason):
    model = selecting_model()
    truncated = collect_episode(paired_fixture(model), GameEnv(horizon=1), 0, stochastic=False)
    transition = replace(truncated.transitions[0], old_value=2, reward=3)
    truncated = replace(truncated, transitions=(transition,), bootstrap_value=4)
    terminal = replace(
        truncated,
        transitions=(replace(transition, terminated=True, truncated=False),),
        bootstrap_value=999,
        end_reason=end_reason,
    )
    _, returns, _ = compute_gae([truncated, terminal], gamma=0.5, gae_lambda=1)
    torch.testing.assert_close(returns, torch.tensor([5.0, 3.0]))


def test_small_training_update_has_finite_losses_gradients_and_changes_weights():
    torch.manual_seed(11)
    model = GamePolicy(ModelConfig(16, 2, 1))
    episodes = [
        collect_episode(paired_fixture(model), GameEnv(horizon=12, deck=deck), seed)
        for seed, deck in [(0, engine.Deck.Magic), (3, engine.Deck.Painted)]
    ]
    before = model.attention[0].self_attn.in_proj_weight.detach().clone()
    pair = paired_fixture(model)
    metrics = update_policy(
        pair,
        policy_optimizers(pair, 1e-3),
        episodes,
        TrainingConfig(ppo_epochs=1, minibatch_size=4),
    )
    assert metrics.update_count > 0
    assert np.isfinite([metrics.policy_loss, metrics.value_loss, metrics.entropy]).all()
    assert not torch.equal(before, model.attention[0].self_attn.in_proj_weight)
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.grad is not None
    )
    assert any(
        step.trace.command.source is not None
        for episode in episodes
        for step in episode.transitions
    )


@pytest.mark.parametrize("kind, expected", [(0, 25.0), (1, 50.0), (2, 75.0)])
@pytest.mark.parametrize("phase", [0, 1])
def test_blind_rewards_use_pre_action_kind_including_instant_clears(
    kind, expected, phase
):
    before = engine.new(0).observe()
    before["run.cat"][0] = phase
    before["run.cat"][3] = kind
    before["blind.cat"][0] = kind
    after = {key: value.copy() for key, value in before.items()}
    after["run.cat"][0] = 2
    after["blind.cat"][0] = -1
    after["run.counts"][1] += 1
    assert transition_reward(before, after, True) == expected
    assert transition_reward(after, after, True) == 0
    assert transition_reward(before, after, False) == -0.1
    assert (
        transition_reward(
            before, after, True, RewardConfig(small_blind=2, big_blind=3, boss_blind=4)
        )
        == (2, 3, 4)[kind]
    )
    after["run.flags"][0] = True
    assert transition_reward(before, after, True) == -25.0


def test_skipping_blinds_has_no_clear_reward():
    env = GameEnv()
    env.reset(0)
    for kind in (0, 1):
        result = env.step(Command(1, source=kind))
        assert result.accepted and result.reward == 0
        assert not env.done


class WinningGame:
    """Exercise the rollout boundary with a synthetic public success signal."""

    def __init__(self, game):
        self.game = game
        self.won = False

    def __getattr__(self, name):
        return getattr(self.game, name)

    def apply_action(self, *args, **kwargs):
        result = self.game.apply_action(*args, **kwargs)
        self.won = True
        return result

    def observe(self):
        observation = self.game.observe()
        observation["run.flags"][1] = self.won
        return observation


class WinningEnv(GameEnv):
    def reset(self, seed):
        observation = super().reset(seed)
        self.game = WinningGame(self.game)
        return observation


def test_success_stops_single_rollout_without_bootstrapping_or_advancing_endless():
    env = WinningEnv(horizon=10, stop_after_ante=8)
    episode = collect_episode(paired_fixture(selecting_model()), env, 0, stochastic=False)
    assert episode.end_reason == "win"
    assert episode.accepted_commands == 1 and len(episode.transitions) == 1
    assert episode.bootstrap_value == 0
    assert episode.transitions[-1].terminated and not episode.transitions[-1].truncated
    assert episode.transitions[-1].reward == pytest.approx(0.0)
    assert episode.final_observation["run.flags"][1]
    assert not episode.final_observation["run.flags"][0]
    assert env.game.decision_point != 5  # Python success does not terminate Rust.
    with pytest.raises(RuntimeError, match="reset"):
        env.step(Command(16, order=tuple(range(8))))


@pytest.mark.parametrize(
    "horizon, lost, expected_reason",
    [(2, False, None), (1, False, "horizon"), (2, True, "loss"), (1, True, "loss")],
)
def test_endless_milestone_respects_loss_and_external_cutoffs(
    horizon, lost, expected_reason
):
    before = engine.new(0).observe()
    after = {key: value.copy() for key, value in before.items()}
    after["run.flags"][:2] = [lost, True]
    state = EpisodeState(horizon, 3, RewardConfig(), stop_after_ante=0)
    state.reset(before)
    result = state.finish(after, True, None, 0, 0, 1)
    assert result.end_reason == expected_reason
    assert result.terminated == lost
    assert result.truncated == (expected_reason == "horizon")
    assert state.done == (expected_reason is not None)
    assert result.reward == (-25.0 if lost else 0.0)


def test_endless_single_rollout_keeps_milestone_and_bootstraps_at_horizon():
    torch.manual_seed(17)
    policy = selecting_model()
    env = WinningEnv(horizon=3, stop_after_ante=0)
    episode = collect_episode(paired_fixture(policy), env, 0, stochastic=False)
    assert episode.end_reason == "horizon" and episode.accepted_commands == 3
    assert episode.ante_eight_cleared
    assert episode.transitions[0].reward == 0.0
    assert sum(step.reward for step in episode.transitions) == 0.0
    assert not any(step.terminated for step in episode.transitions)
    assert episode.transitions[-1].truncated
    with torch.no_grad():
        expected = float(policy([episode.final_observation]).value[0])
    assert episode.bootstrap_value == pytest.approx(expected)
    assert env.state.stop_after_ante == 0
    env.reset(1)
    assert not env.done and env.state.stop_after_ante == 0


def test_ante_eight_milestone_has_no_bonus_and_later_loss_is_penalized():
    before = engine.new(0).observe()
    cleared = {key: value.copy() for key, value in before.items()}
    cleared["run.flags"][1] = True
    lost = {key: value.copy() for key, value in cleared.items()}
    lost["run.flags"][0] = True
    assert transition_reward(before, cleared, True) == 0.0
    assert transition_reward(cleared, cleared, True) == 0.0
    assert transition_reward(cleared, lost, True) == -25.0


def test_same_policy_decoder_traverses_play_shop_pack_and_terminal_boundaries():
    # Deterministic head initialization provides a simple legal-action baseline.
    # Selection still goes through the production conditional decoder and Rust.
    model = GamePolicy(ModelConfig(16, 2, 1))
    with torch.no_grad():
        model.action_head.weight.zero_()
        model.action_head.bias.fill_(-1000)
        for priority, kind in enumerate([0, 2, 7, 13, 12]):
            model.action_head.bias[kind] = 1000 - priority * 100
        model.source_query.weight.zero_()
        model.source_query.bias.zero_()
        model.target_query.weight.zero_()
        model.target_query.bias.zero_()
        model.stop_head.weight.zero_()
        model.stop_head.bias.fill_(-1000)
    episode = collect_episode(paired_fixture(model), GameEnv(horizon=100), 0, stochastic=False)
    phases = {
        int(transition.observation["run.cat"][0]) for transition in episode.transitions
    }
    assert phases == {0, 1, 2, 3}
    assert episode.end_reason == "loss"
    assert episode.final_observation["run.flags"][0]
    assert all(transition.accepted for transition in episode.transitions)
    scores = [
        step.completed_blind_score
        for step in episode.transitions
        if step.completed_blind_score is not None
    ]
    assert scores[0] == 472
    assert len(scores) == sum(
        step.observation["run.cat"][0] == 1 and step.next_observation["run.cat"][0] != 1
        for step in episode.transitions
    )


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("target", [0, 1, 2, 8])
def test_seeded_ante_one_clear_ends_only_the_selected_curriculum(batched, target):
    from simulation.decoder import pack_commands
    from simulation.env import BatchEnv

    # Seeded Checkered deck: two flushes per blind, with one boss-blind discard.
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
        Command(2, targets=(1, 2, 3, 4, 6)),
    ]
    options = {"horizon": len(commands), "stop_after_ante": target}
    if batched:
        env = BatchEnv([0, 1], decks=[engine.Deck.Checkered] * 2, **options)

        def step(command):
            return env.step(pack_commands([command, None])).results[0]

    else:
        env = GameEnv(deck=engine.Deck.Checkered, **options)
        env.reset(0)
        step = env.step
    rewards = []
    for index, command in enumerate(commands):
        result = step(command)
        assert result.accepted
        rewards.append(result.reward)
        if index < len(commands) - 1:
            assert not result.terminated and not result.truncated
    assert [reward for reward in rewards if reward] == [25.0, 50.0, 75.0]
    assert sum(rewards) == 150.0
    assert result.terminated == (target == 1)
    assert result.truncated == (target != 1)
    assert result.end_reason == ("win" if target == 1 else "horizon")
    assert result.observation["run.counts"][0] == 1
    assert result.observation["run.cat"][0] == 2  # Stop before the boss shop.
    assert result.completed_blind_score >= result.completed_blind_target
    with pytest.raises(RuntimeError, match="reset"):
        step(Command(12))
    if batched:
        assert env.active.tolist() == [False, True]
        env.reset([0], [0])
        assert env.active.tolist() == [True, True]
        assert env.states[0].stop_after_ante == target
    else:
        env.reset(0)
        assert not env.done and env.state.stop_after_ante == target


@pytest.mark.parametrize("target", [-1, 1.5, True])
def test_invalid_episode_ante_target_is_rejected(target):
    with pytest.raises(ValueError, match="stop_after_ante"):
        GameEnv(stop_after_ante=target)


@pytest.mark.parametrize("lost,expected", [(False, "win"), (True, "loss")])
def test_target_boss_outcome_takes_precedence_over_horizon(lost, expected):
    before = engine.new(0).observe()
    before["run.cat"][0] = 1
    before["blind.cat"][0] = 2
    after = {key: value.copy() for key, value in before.items()}
    after["run.counts"][1] += 1
    after["run.cat"][0] = 5 if lost else 2
    after["run.flags"][0] = lost
    state = EpisodeState(1, 3, RewardConfig())
    state.reset(before)
    result = state.finish(after, True, None, 2, 800, 800)
    assert result.terminated and not result.truncated
    assert result.end_reason == expected
    assert result.reward == (-25.0 if lost else 75.0)


@pytest.mark.parametrize(
    "seed, hands, outcome", [(0, 4, "win"), (1, 4, "loss"), (193, 1, "win")]
)
def test_small_blind_only_starts_in_play_and_stops_on_clear_or_death(
    seed, hands, outcome
):
    env = GameEnv(small_blind_only=True, horizon=4)
    first = env.reset(seed)
    assert first["run.cat"][0] == 1
    assert first["blind.cat"][0] == 0
    assert first["run.counts"][0] == 1
    assert not first["action_kinds"][[0, 1]].any()
    assert env.accepted_commands == 0
    rejected = env.step(Command(1, source=0))
    assert not rejected.accepted and not env.done
    assert env.accepted_commands == 0
    for index in range(hands):
        result = env.step(Command(2, targets=(0, 1, 2, 3, 4)))
        assert result.accepted
        assert result.terminated == (index == hands - 1)
        assert not result.truncated
        if index < hands - 1:
            assert result.reward == 0
    assert result.end_reason == outcome
    assert result.reward == (25.0 if outcome == "win" else -25.0)
    assert env.accepted_commands == hands
    assert result.completed_blind_score is not None
    assert result.completed_blind_target == 300
    with pytest.raises(RuntimeError, match="reset"):
        env.step(Command(12))
    reset = env.reset(seed)
    assert not env.done and env.accepted_commands == 0
    np.testing.assert_array_equal(reset["hand.cat"], first["hand.cat"])


def test_small_blind_batch_tracks_independent_outcomes_and_partial_resets():
    from simulation.decoder import pack_commands
    from simulation.env import BatchEnv

    env = BatchEnv([0, 1, 193], small_blind_only=True, horizon=4)
    assert [int(o["run.cat"][0]) for o in env.snapshots] == [1, 1, 1]
    completed = {}
    for _ in range(4):
        commands = [
            Command(2, targets=(0, 1, 2, 3, 4)) if active else None
            for active in env.active
        ]
        results = env.step(pack_commands(commands)).results
        for slot, result in enumerate(results):
            if result is not None and result.terminated:
                completed[slot] = result
                assert not result.truncated
    assert not env.active.any()
    assert [completed[i].end_reason for i in range(3)] == ["win", "loss", "win"]
    assert [completed[i].reward for i in range(3)] == [25, -25, 25]
    retained = env.snapshots[1]
    env.reset([0], [193])
    assert env.active.tolist() == [True, False, False]
    assert env.snapshots[0]["run.cat"][0] == 1
    assert not env.snapshots[0]["action_kinds"][[0, 1]].any()
    for key in retained:
        np.testing.assert_array_equal(env.snapshots[1][key], retained[key])
    result = env.step(
        pack_commands([Command(2, targets=(0, 1, 2, 3, 4)), None, None])
    ).results[0]
    assert result.end_reason == "win" and result.reward == 25


def small_blind_playing_policy():
    torch.manual_seed(12)
    model = selecting_model()
    with torch.no_grad():
        model.action_head.bias[2] = 2000
        model.target_query.weight.zero_()
        model.target_query.bias.zero_()
        model.stop_head.weight.zero_()
        model.stop_head.bias.fill_(-1000)
    return model


def test_small_blind_rollouts_and_evaluation_report_success_without_bootstrapping():
    from simulation.rollout import collect_runs
    from simulation.training_evaluation import evaluate_model

    policy = small_blind_playing_policy()
    episodes = collect_runs(
        paired_fixture(policy),
        [0, 1, 193],
        [engine.Deck.Red] * 3,
        [engine.Stake.White] * 3,
        4,
        batch_size=2,
        stochastic=False,
        small_blind_only=True,
    )
    assert [ep.end_reason for ep in episodes] == ["win", "loss", "win"]
    for episode in episodes:
        assert episode.bootstrap_value == 0
        assert episode.transitions[-1].terminated
        assert all(t.observation["run.cat"][0] == 1 for t in episode.transitions)
        assert all(t.trace.command.kind == 2 for t in episode.transitions)
    single = collect_episode(
        paired_fixture(policy), GameEnv(small_blind_only=True), 0, stochastic=False
    )
    assert single.end_reason == "win" and single.bootstrap_value == 0
    metrics = evaluate_model(
        paired_fixture(policy),
        episodes=2,
        seed=0,
        horizon=4,
        decks=(engine.Deck.Red,),
        small_blind_only=True,
    )
    assert metrics.win_rate == 0.5
    assert metrics.losses == 1 and metrics.truncations == 0
    assert metrics.ante_eight_rate == 0


def test_small_blind_horizon_is_unsuccessful_and_bootstraps():
    policy = small_blind_playing_policy()
    episode = collect_episode(
        paired_fixture(policy), GameEnv(small_blind_only=True, horizon=1), 0, stochastic=False
    )
    assert episode.end_reason == "horizon"
    assert episode.transitions[-1].truncated and not episode.transitions[-1].terminated
    assert episode.transitions[-1].reward == 0
    with torch.no_grad():
        expected = float(policy([episode.final_observation]).value[0])
    assert episode.bootstrap_value == pytest.approx(expected)


@pytest.mark.parametrize(
    "before_count,after_count,expected",
    [(0, 1, 0.5), (2, 5, 1.5), (3, 3, 0), (4, 2, -1), (5, 5, 0)],
)
def test_joker_inventory_reward_tracks_net_count(before_count, after_count, expected):
    before = engine.new(0).observe()
    after = {key: value.copy() for key, value in before.items()}
    before["run.counts"][5] = before_count
    after["run.counts"][5] = after_count
    rewards = replace(ANTE2_REWARDS, joker_inventory=0.5)
    assert transition_reward(before, after, True, rewards) == expected
    assert transition_reward(before, after, True, ANTE2_REWARDS) == 0
    assert transition_reward(before, after, False, ANTE2_REWARDS) == 0
    assert transition_reward(before, after, True, RewardConfig()) == 0


@pytest.mark.parametrize("kind", [0, 4, 8, 9, 14])
def test_joker_inventory_reward_applies_to_all_acquisition_sources(kind):
    before = engine.new(0).observe()
    after = {key: value.copy() for key, value in before.items()}
    after["run.counts"][5] += 1
    rewards = replace(ANTE2_REWARDS, joker_inventory=0.5)
    assert transition_reward(
        before, after, True, rewards, command_kind=kind
    ) == 0.5


def test_joker_inventory_reward_cannot_be_farmed_by_sell_and_rebuy():
    held = engine.new(0).observe()
    held["run.counts"][5] = 1
    empty = {key: value.copy() for key, value in held.items()}
    empty["run.counts"][5] = 0
    rewards = replace(ANTE2_REWARDS, joker_inventory=0.5)
    sold = transition_reward(held, empty, True, rewards, command_kind=10)
    bought = transition_reward(empty, held, True, rewards, command_kind=4)
    assert sold == -0.5 and bought == 0.5 and sold + bought == 0
    assert transition_reward(held, held, True, ANTE2_REWARDS) == 0


def test_joker_inventory_reward_combines_with_clear_rewards():
    game = engine.new(0)
    Command(0, source=0).apply(game)
    before = game.observe()
    before["run.counts"][0] = 2
    before["blind.cat"][0] = 2
    before["run.counts"][5] = 1
    after = {key: value.copy() for key, value in before.items()}
    after["run.counts"][1] += 1
    after["run.cat"][0] = 2
    after["run.counts"][5] = 0
    rewards = replace(ANTE2_REWARDS, joker_inventory=0.5)
    assert transition_reward(before, after, True, rewards) == 74.5
    assert transition_reward(before, after, True, ANTE2_REWARDS) == 75


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("bonus", [0.0, 0.5])
def test_real_joker_purchases_and_sales_get_inventory_reward(batched, bonus):
    from simulation.decoder import pack_commands
    from simulation.env import BatchEnv

    rewards = replace(ANTE2_REWARDS, joker_inventory=bonus)
    if batched:
        env = BatchEnv([0], rewards=rewards)

        def step(command):
            return env.step(pack_commands([command])).results[0]

    else:
        env = GameEnv(rewards=rewards)
        env.reset(0)
        step = env.step
    reference = engine.new(0)
    command = Command(0, source=0)
    command.apply(reference)
    assert step(command).accepted
    while reference.observe()["run.cat"][0] == 1:
        scores = reference.certain_hand_scores()
        command = Command(2, targets=tuple(max(scores, key=lambda s: s["score"])["targets"]))
        command.apply(reference)
        assert step(command).accepted
    assert reference.observe()["shop_items.cat"][0, 0] == 1
    rejected = step(Command(4, source=999))
    assert not rejected.accepted and rejected.reward == 0
    bought = step(Command(4, source=0))
    assert bought.accepted and bought.reward == bonus
    held = step(Command(6))  # Rerolling with unchanged inventory gives no bonus.
    assert held.reward == 0
    sold = step(Command(10, source=0))
    assert sold.accepted and sold.reward == -bonus


@pytest.mark.parametrize("batched", [False, True])
def test_ante_one_only_rewards_final_clear_and_stops_before_boss_shop(batched):
    from simulation.decoder import pack_commands
    from simulation.env import BatchEnv

    if batched:
        env = BatchEnv([0], decks=[engine.Deck.Checkered], rewards=ANTE1_REWARDS, stop_after_ante=1)

        def step(command):
            return env.step(pack_commands([command])).results[0]

    else:
        env = GameEnv(deck=engine.Deck.Checkered, rewards=ANTE1_REWARDS, stop_after_ante=1)
        env.reset(0)
        step = env.step
    rewards = []
    for command in [
        Command(0, source=0),
        Command(2, targets=(0, 1, 4, 5, 6)),
        Command(2, targets=(0, 1, 3, 6, 7)),
        Command(12), Command(0, source=1),
        Command(2, targets=(0, 1, 3, 4, 7)),
        Command(2, targets=(0, 1, 2, 3, 5)),
        Command(12), Command(0, source=2),
        Command(3, targets=(1, 2, 3, 6)),
        Command(2, targets=(0, 1, 2, 3, 4)),
        Command(2, targets=(1, 2, 3, 4, 6)),
    ]:
        result = step(command)
        assert result.accepted
        rewards.append(result.reward)
    assert all(reward == 0 for reward in rewards[:-1])
    assert rewards[-1] == 100
    assert result.terminated and result.end_reason == "win"
    assert result.observation['run.counts'][0] == 1
    assert result.observation['run.cat'][0] == 2
    with pytest.raises(RuntimeError, match='reset'):
        step(Command(12))


@pytest.mark.parametrize("seed, hands, net", [(193, 1, 53), (0, 4, 50), (1, 4, -100)])
def test_small_blind_practice_rewards_selection_and_clear(monkeypatch, seed, hands, net):
    monkeypatch.setenv("BALATRO_REWARD_PROFILE", "small_blind")
    monkeypatch.setenv("BALATRO_SMALL_BLIND_ONLY", "true")
    config = TrainingConfig.from_env()
    env = GameEnv(small_blind_only=True, rewards=config.rewards)
    for _ in range(2):
        env.reset(seed)
        rejected = env.step(Command(0, source=1))
        assert not rejected.accepted and rejected.reward == 0
        entry = env.step(Command(0, source=0))
        assert entry.accepted and entry.reward == 5 and not entry.terminated
        results = [
            env.step(Command(2, targets=(0, 1, 2, 3, 4))) for _ in range(hands)
        ]
        assert results[-1].terminated
        assert results[-1].completed_blind_target == 300
        assert sum(step.reward for step in results) == net
        assert all(step.reward == 0 for step in results[:-1])


def test_small_blind_rewards_require_practice_mode(monkeypatch):
    monkeypatch.setenv("BALATRO_REWARD_PROFILE", "small_blind")
    monkeypatch.setenv("BALATRO_SMALL_BLIND_ONLY", "false")
    with pytest.raises(ValueError, match="small_blind_only"):
        TrainingConfig.from_env()
