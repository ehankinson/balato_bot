import math

import pytest
import torch

from simulation.hand_recognition import winning_selection_loss


def test_joint_probability_counts_all_winners_and_only_legal_actions():
    actions = torch.tensor([1000.0, 0.0, 0.0, 0.0], requires_grad=True)
    hands = torch.zeros(4, requires_grad=True)
    loss = winning_selection_loss(
        actions, torch.tensor([False, False, True, True]), hands, (99, 100, 300, 1), 100
    )
    # Play has probability 1/2 and the two winning hands together have 1/2.
    assert loss.item() == pytest.approx(-math.log(0.25))
    loss.backward()
    torch.testing.assert_close(actions.grad, torch.tensor([0.0, 0.0, -0.5, 0.5]))
    torch.testing.assert_close(hands.grad, torch.tensor([0.25, -0.25, -0.25, 0.25]))


def test_no_winner_provides_no_policy_target():
    assert (
        winning_selection_loss(
            torch.zeros(4),
            torch.ones(4, dtype=torch.bool),
            torch.zeros(2),
            (299, 100),
            300,
        )
        is None
    )


def test_all_winners_leave_card_preference_unchanged():
    hands = torch.tensor([0.0, 2.0], requires_grad=True)
    loss = winning_selection_loss(
        torch.zeros(4), torch.ones(4, dtype=torch.bool), hands, (300, 900), 300
    )
    assert loss.item() == pytest.approx(math.log(4))
    loss.backward()
    torch.testing.assert_close(hands.grad, torch.zeros_like(hands))


def test_very_unlikely_play_and_winning_hand_have_finite_gradients():
    actions = torch.tensor([0.0, 0.0, -10000.0, 10000.0], requires_grad=True)
    hands = torch.tensor([10000.0, -10000.0], requires_grad=True)
    loss = winning_selection_loss(
        actions, torch.ones(4, dtype=torch.bool), hands, (99, 100), 100
    )
    assert loss.item() == pytest.approx(40000.0)
    loss.backward()
    assert torch.isfinite(actions.grad).all() and torch.isfinite(hands.grad).all()
    assert actions.grad[2] < 0 and hands.grad[1] < 0
