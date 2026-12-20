"""Candidate batching preserves features, ordering, and gradients."""

from copy import deepcopy

import pytest
import torch
import balatro_engine as engine

from simulation.env import GameEnv
from simulation.policy import GamePolicy, ModelConfig


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="MPS unavailable"
            ),
        ),
    ]
)
def policy(request):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(72)
    yield GamePolicy(ModelConfig(16, 2, 1, use_hand_head=True)).to(request.param)
    torch.set_num_threads(previous_threads)


def individual_predictions(model, encoded, selections, slot):
    """Reference features for one candidate at a time, without batch padding."""
    cards = encoded.objects(slot, "hand")
    counts = encoded.hand_counts[slot, :len(cards)]
    predictions = []
    for targets in selections:
        selected = cards[list(targets)]
        selected_counts = counts[list(targets)].sum(0)
        features = torch.cat((
            encoded.state[slot],
            torch.cat((
                selected, cards.new_zeros(5 - len(targets), cards.shape[1])
            )).flatten(),
            cards.sum(0) - selected.sum(0),
            cards.new_tensor([len(targets) / 5]),
            selected_counts,
            counts.sum(0) - selected_counts,
        ))
        predictions.append(model.hand_head.head(features))
    return torch.stack(predictions)


@pytest.mark.parametrize("slots", [None, [1, 0], [1]])
def test_candidate_batching_preserves_scores_order_and_gradients(policy, slots):
    reference = deepcopy(policy)
    observations = [
        GameEnv(small_blind_only=True).reset(7),
        GameEnv(deck=engine.Deck.Painted, small_blind_only=True).reset(9),
    ]
    assert len(observations[0]["hand.present"]) != len(observations[1]["hand.present"])
    candidates = [((0,), (1, 3), (0, 2, 3, 6, 7)), ((2, 4, 5), (0, 7))]
    questions = candidates if slots is None else candidates[:len(slots)]
    if slots is None:
        predictions = policy.rank_hands(observations, questions)
    else:
        predictions = policy.hand_head(policy(observations), questions, slots=slots)
    encoded = reference(observations)
    owners = range(len(observations)) if slots is None else slots
    expected = [
        individual_predictions(reference, encoded, selections, slot)
        for selections, slot in zip(questions, owners)
    ]
    for actual, wanted in zip(predictions, expected):
        torch.testing.assert_close(actual.logits, wanted[:, 0])
        torch.testing.assert_close(actual.log_scores, wanted[:, 1])
    sum((p.logits.square().sum() + p.log_scores.sum()) for p in predictions).backward()
    sum((p[:, 0].square().sum() + p[:, 1].sum()) for p in expected).backward()
    for actual, wanted in zip(policy.parameters(), reference.parameters()):
        assert (actual.grad is None) == (wanted.grad is None)
        if actual.grad is not None:
            torch.testing.assert_close(actual.grad, wanted.grad, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize(
    "targets",
    [(), ((0, 0),), ((1, 0),), ((8,),), ((True,),), ((0, 1, 2, 3, 4, 5),)],
)
def test_candidate_batching_rejects_invalid_questions(policy, targets):
    observation = GameEnv(small_blind_only=True).reset(7)
    with pytest.raises(ValueError):
        policy.rank_hands([observation], [targets])


def test_cached_layout_checks_type_and_hand_size(policy):
    large = GameEnv(deck=engine.Deck.Painted, small_blind_only=True).reset(9)
    small = GameEnv(small_blind_only=True).reset(7)
    policy.rank_hands([large], [((1,), (8,))])
    with pytest.raises(ValueError):
        policy.rank_hands([large], [((True,), (8,))])
    with pytest.raises(ValueError):
        policy.rank_hands([small], [((1,), (8,))])
