"""Learned scores and rankings for complete, legal card subsets.

The hand head consumes the main policy's shared representation. Native scores
are training labels only; there is no second encoder or frozen selector.
"""

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import balatro_engine as engine


@dataclass
class CandidatePredictions:
    logits: torch.Tensor
    log_scores: torch.Tensor

    def check_finite(self):
        if (
            not torch.isfinite(self.logits).all()
            or not torch.isfinite(self.log_scores).all()
        ):
            raise FloatingPointError("non-finite hand predictions")


@dataclass(frozen=True)
class HandPrediction:
    targets: tuple[int, ...]
    predicted_score: float


def legal_hand_targets(game):
    """Enumerate Rust-legal plays without scoring or advancing the game."""
    root = game.action_constraints(engine.Action.PlayCards)
    return hand_targets_from_constraints(root)


def hand_targets_from_constraints(constraints):
    """PlayCards legality is defined by Rust's allowed counts and required slots."""
    indices = np.flatnonzero(constraints["target_mask"]).tolist()
    required = set(np.flatnonzero(constraints["required_targets"]).tolist())
    targets = []
    for size in range(1, min(5, len(indices)) + 1):
        if (
            size >= len(constraints["count_mask"])
            or not constraints["count_mask"][size]
        ):
            continue
        for selection in combinations(indices, size):
            if required.issubset(selection):
                targets.append(selection)
    if not targets:
        raise ValueError("no legal hand selections are available")
    return tuple(targets)


class HandHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        # Context, selected card slots in play order, held cards, selection size,
        # and visible rank/suit counts for selected and held cards. No scores or
        # hand-type labels enter these features. Padding is not a playing card.
        self.head = nn.Sequential(
            nn.Linear(width * 7 + 1 + 2 * (15 + 4), width * 4),
            nn.GELU(),
            nn.Linear(width * 4, width * 2),
            nn.GELU(),
            nn.Linear(width * 2, 2),
        )

    def forward(self, encoded, candidates, slots=None):
        slots = list(range(len(encoded.lengths))) if slots is None else slots
        if not candidates or len(slots) != len(candidates):
            raise ValueError(
                "encoded games and candidate lists must be nonempty and aligned"
            )
        indices, present, owners, lengths = [], [], [], []
        card_totals, count_totals = [], []
        for slot, selections in zip(slots, candidates):
            length = encoded.lengths[slot]["hand"]
            if not selections:
                raise ValueError("a question needs legal candidate selections")
            for targets in selections:
                if (
                    not 1 <= len(targets) <= 5
                    or tuple(sorted(set(targets))) != tuple(targets)
                    or any(
                        type(i) is not int or not 0 <= i < length for i in targets
                    )
                ):
                    raise ValueError(
                        "candidates must be unique ascending legal card indices"
                    )
                padding = 5 - len(targets)
                indices.append(tuple(targets) + (0,) * padding)
                present.append((1,) * len(targets) + (0,) * padding)
            owners.extend([slot] * len(selections))
            lengths.append(len(selections))
            card_totals.append(encoded.objects(slot, "hand").sum(0))
            count_totals.append(encoded.hand_counts[slot, :length].sum(0))

        # Build indices on the host once; avoid a tensor allocation and device
        # assignment for every candidate. Score all questions in one head call.
        cards = encoded.rows["hand"]
        indices = torch.tensor(indices, dtype=torch.long, device=cards.device)
        present = cards.new_tensor(present)
        owners = torch.tensor(owners, dtype=torch.long, device=cards.device)
        lengths_tensor = torch.tensor(lengths, device=cards.device)
        selected = cards[owners[:, None], indices] * present[:, :, None]
        held = torch.repeat_interleave(
            torch.stack(card_totals), lengths_tensor, dim=0, output_size=len(owners)
        ) - selected.sum(1)
        selected_counts = (
            encoded.hand_counts[owners[:, None], indices] * present[:, :, None]
        ).sum(1)
        held_counts = torch.repeat_interleave(
            torch.stack(count_totals), lengths_tensor, dim=0, output_size=len(owners)
        ) - selected_counts
        features = torch.cat(
            (
                encoded.state[owners],
                selected.flatten(1),
                held,
                present.sum(1, keepdim=True) / 5,
                selected_counts,
                held_counts,
            ),
            -1,
        )
        return [
            CandidatePredictions(output[:, 0], output[:, 1])
            for output in self.head(features).split(lengths)
        ]


def score_prediction_loss(prediction, scores):
    """Teach scores and their maxima, without supervising playing preferences."""
    if not scores or len(scores) != len(prediction.log_scores):
        raise ValueError("each candidate needs a score label")
    if any(type(score) is not int or score < 0 for score in scores):
        raise ValueError("scores must be nonnegative integers")
    labels = prediction.log_scores.new_tensor([math.log1p(score) for score in scores])
    maximum = max(scores)
    best = torch.tensor([score == maximum for score in scores], device=labels.device)
    recognition = torch.logsumexp(prediction.log_scores, 0) - torch.logsumexp(
        prediction.log_scores[best], 0
    )
    return F.smooth_l1_loss(prediction.log_scores, labels) + recognition
