import math
from copy import deepcopy
from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

import balatro_engine as engine
from simulation.agent import PairedPolicy, policy_optimizers
from simulation.hand_ranking import CandidatePredictions
from simulation.hand_ranking_data import HandQuestion
from simulation.hand_recognition import (
    RecognitionExample,
    collect_examples,
    recognition_loss,
    report_recognition,
    report_selection,
)
from simulation.policy import ModelConfig
from simulation.ppo import update_policy
from simulation.reward import ANTE1_REWARDS, SMALL_BLIND_FINISH_REWARDS
from simulation.rollout import collect_runs
from simulation.training_config import TrainingConfig


@pytest.mark.parametrize("scores", [(99, 100, 150), (10, 20, 30), (100, 100, 100)])
def test_recognition_teaches_every_winner_and_leaves_preferences_free(scores):
    q = HandQuestion({}, ((0,), (1,), (2,)), scores, 1, 0)
    scores_out = torch.full((3,), math.log1p(99.5), requires_grad=True)
    logits = torch.zeros(3, requires_grad=True)
    loss = recognition_loss(
        [CandidatePredictions(logits, scores_out)], [RecognitionExample(q, 100)]
    )
    assert torch.isfinite(loss).all()
    loss.sum().backward()
    assert logits.grad is None
    for score, grad in zip(scores, scores_out.grad, strict=True):
        assert grad < 0 if score >= 100 else grad > 0


@pytest.fixture
def pair():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = PairedPolicy(ModelConfig(16, 2, 1, use_hand_head=True))
    with torch.no_grad():
        model.policies["shop"].action_head.bias[0] = 1000
        model.policies["blind"].action_head.bias[3] = 1000
    yield model
    torch.set_num_threads(previous)


def runs(pair):
    return collect_runs(
        pair,
        [18, 0],
        [engine.Deck.Red] * 2,
        [engine.Stake.White] * 2,
        2,
        2,
        stochastic=False,
        rewards=SMALL_BLIND_FINISH_REWARDS,
        small_blind_only=True,
    )


def test_replay_keeps_discard_positions_and_guards_alignment(pair):
    episodes = runs(pair)
    examples = collect_examples(episodes, [18, 0], ["Red"] * 2, "White")
    assert list(examples) == [1, 3]
    assert examples[1].remaining == 300
    assert len(examples[1].question.targets) == 218
    assert max(examples[1].question.scores) >= 300
    assert max(examples[3].question.scores) < 300
    writer = Mock()
    report_recognition(pair.policies["blind"], examples, writer, 1)
    writer.add_scalar.assert_any_call("recognition/opportunities", 1, 1)
    with pytest.raises(RuntimeError, match="diverged"):
        collect_examples(episodes, [0, 18], ["Red"] * 2, "White")
    with torch.no_grad():
        pair.policies["shop"].action_head.bias[1] = 2000
    assert not collect_examples(runs(pair), [18, 0], ["Red"] * 2, "White")


def test_recognition_trains_blind_score_on_discards_only(pair):
    episodes = runs(pair)
    examples = collect_examples(episodes, [18, 0], ["Red"] * 2, "White")
    config = TrainingConfig(
        small_blind_only=True,
        rewards=SMALL_BLIND_FINISH_REWARDS,
        model=pair.config,
        ppo_epochs=1,
        hand_recognition_weight=0.1,
    )
    baseline = deepcopy(pair)
    update_policy(
        baseline,
        policy_optimizers(baseline, 1e-4),
        episodes,
        replace(config, hand_recognition_weight=0),
    )
    update_policy(pair, policy_optimizers(pair, 1e-4), episodes, config, examples)
    torch.testing.assert_close(
        pair.policies["shop"].state_dict(), baseline.policies["shop"].state_dict()
    )
    trained = pair.policies["blind"].hand_head.head[-1].weight
    original = baseline.policies["blind"].hand_head.head[-1].weight
    torch.testing.assert_close(trained[0], original[0])
    assert not torch.equal(trained[1], original[1])


@pytest.mark.parametrize("weight", [-1, float("nan"), float("inf"), 0.1])
def test_invalid_recognition_config(weight):
    with pytest.raises(ValueError, match="hand.recognition"):
        TrainingConfig(hand_recognition_weight=weight)


def test_later_draw_uses_remaining_chips(pair):
    with torch.no_grad():
        pair.policies["blind"].action_head.bias[2] = 2000
    episodes = collect_runs(
        pair,
        [0],
        [engine.Deck.Red],
        [engine.Stake.White],
        3,
        stochastic=False,
        rewards=SMALL_BLIND_FINISH_REWARDS,
        small_blind_only=True,
    )
    example = collect_examples(episodes, [0], ["Red"], "White")[2]
    game = engine.new(0, deck=engine.Deck.Red, stake=engine.Stake.White)
    for transition in episodes[0].transitions[:2]:
        transition.trace.command.apply(game)
    assert 0 < example.remaining == 300 - game.blind_score < 300


def test_ante_one_recognition_replays_skips_to_boss(pair):
    config = TrainingConfig(
        model=pair.config, rewards=ANTE1_REWARDS, hand_recognition_weight=0.1
    )
    with torch.no_grad():
        pair.policies["shop"].action_head.bias[1] = 2000
    episodes = collect_runs(
        pair,
        [0],
        [engine.Deck.Red],
        [engine.Stake.White],
        4,
        rewards=config.rewards,
        stochastic=False,
    )
    steps = episodes[0].transitions
    assert [step.trace.command.kind for step in steps] == [1, 1, 0, 3]
    assert all(step.reward == 0 for step in steps)
    examples = collect_examples(episodes, [0], ["Red"], "White")
    assert examples[3].remaining == 600


@pytest.mark.parametrize(
    "options",
    [
        {"stop_after_ante": 2},
        {"small_blind_only": True},
        {"boss_dataset": "entries.json", "decks": ("Red",), "stake": "White"},
    ],
)
def test_recognition_rejects_unsupported_starts(options):
    with pytest.raises(ValueError, match="hand recognition"):
        TrainingConfig(
            model=ModelConfig(16, 2, 1, use_hand_head=True),
            hand_recognition_weight=0.1,
            **options,
        )


@pytest.mark.parametrize("weight", [-0.01, float("nan"), float("inf"), 0.05])
def test_selection_requires_recognition_and_valid_weight(weight):
    with pytest.raises(ValueError, match="winning.selection"):
        TrainingConfig(winning_selection_weight=weight)


def test_selection_includes_reorders_preserving_score_sample(pair):
    with torch.no_grad():
        pair.policies["blind"].action_head.bias[16] = 2000
    episodes = collect_runs(
        pair,
        [18],
        [engine.Deck.Red],
        [engine.Stake.White],
        3,
        stochastic=False,
        rewards=SMALL_BLIND_FINISH_REWARDS,
        small_blind_only=True,
    )
    assert [s.trace.command.kind for s in episodes[0].transitions] == [0, 16, 3]
    baseline = collect_examples(episodes, [18], ["Red"], "White")
    examples = collect_examples(
        episodes, [18], ["Red"], "White", winning_selection=True
    )
    assert list(examples) == [1, 2]
    assert list(baseline) == [i for i, e in examples.items() if e.train_score] == [2]
    assert all(e.has_winner and not e.played_winner for e in examples.values())
    assert baseline[2].question.scores == examples[2].question.scores


@pytest.mark.parametrize("stop", [False, True])
def test_winning_selection_trains_both_choices_and_respects_kl(pair, stop):
    episodes = runs(pair)
    cfg = TrainingConfig(
        model=pair.config,
        small_blind_only=True,
        rewards=SMALL_BLIND_FINISH_REWARDS,
        ppo_epochs=1,
        hand_recognition_weight=0.1,
        winning_selection_weight=0.05,
        target_kl=0.01,
    )
    if stop:
        episodes = [
            replace(
                e,
                transitions=(
                    e.transitions[0],
                    replace(
                        e.transitions[1], old_log_prob=e.transitions[1].old_log_prob + 1
                    ),
                ),
            )
            for e in episodes
        ]
    examples = collect_examples(
        episodes, [18, 0], ["Red"] * 2, "White", winning_selection=True
    )
    baseline = deepcopy(pair)
    update_policy(
        baseline,
        policy_optimizers(baseline, 1e-4),
        episodes,
        replace(cfg, winning_selection_weight=0),
        examples,
    )
    metrics = update_policy(
        pair, policy_optimizers(pair, 1e-4), episodes, cfg, examples
    )
    torch.testing.assert_close(
        pair.policies["shop"].state_dict(), baseline.policies["shop"].state_dict()
    )
    blind = pair.policies["blind"]
    ref = baseline.policies["blind"]
    assert metrics.blind_kl_stopped == stop
    if stop:
        torch.testing.assert_close(blind.state_dict(), ref.state_dict())
        return
    assert blind.action_head.bias[2] > ref.action_head.bias[2]
    assert not torch.equal(
        blind.hand_head.head[-1].weight[0], ref.hand_head.head[-1].weight[0]
    )
    assert all(e.transitions[1].trace.command.kind == 3 for e in episodes)


def test_selection_report_counts_actual_immediate_wins_per_decision():
    q = HandQuestion({}, ((0,),), (300,), 1, 0)
    eligible = RecognitionExample(q, 300)
    examples = {
        0: eligible,
        1: replace(eligible, played_winner=True, train_score=False),
        2: replace(eligible, remaining=301),
    }
    writer = Mock()
    report_selection(examples, writer, 1)
    writer.add_scalar.assert_any_call("selection/opportunities", 2, 1)
    writer.add_scalar.assert_any_call("selection/played_winner", 0.5, 1)
    writer.reset_mock()
    report_selection({2: examples[2]}, writer, 2)
    writer.add_scalar.assert_called_once_with("selection/opportunities", 0, 2)
