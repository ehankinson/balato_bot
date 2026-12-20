"""Learned scores and rankings for complete, legal card subsets.

The hand head consumes the main policy's shared representation. Native scores
are training labels only; there is no second encoder or frozen selector.
"""

import math
from dataclasses import dataclass
from functools import lru_cache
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
    return _hand_targets(
        tuple(np.flatnonzero(constraints["target_mask"]).tolist()),
        frozenset(np.flatnonzero(constraints["required_targets"]).tolist()),
        tuple(constraints["count_mask"][:6]),
    )


@lru_cache(maxsize=256)
def _hand_targets(indices, required, allowed):
    """Only cache immutable legal slot combinations, never cards or scores."""
    targets = []
    for size in range(1, min(5, len(indices)) + 1):
        if size >= len(allowed) or not allowed[size]:
            continue
        for selection in combinations(indices, size):
            if required.issubset(selection):
                targets.append(selection)
    if not targets:
        raise ValueError("no legal hand selections are available")
    return tuple(targets)


@lru_cache(maxsize=128)
def _candidate_layout(length, selections):
    """Reuse validated, padded indices across games with identical legal subsets."""
    indices = np.zeros((len(selections), 5), dtype=np.int64)
    present = np.zeros(indices.shape, dtype=np.float32)
    for row, targets in enumerate(selections):
        if (not 1 <= len(targets) <= 5 or tuple(sorted(set(targets))) != targets
                or targets[0] < 0 or targets[-1] >= length):
            raise ValueError("candidates must be unique ascending legal card indices")
        indices[row, :len(targets)] = targets
        present[row, :len(targets)] = 1
    return indices, present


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
        layouts = []
        for slot, selections in zip(slots, candidates):
            if not selections:
                raise ValueError("a question needs legal candidate selections")
            # bool and float keys can compare equal to cached integer indices.
            if any(type(i) is not int for targets in selections for i in targets):
                raise ValueError("candidates must be unique ascending legal card indices")
            layouts.append(_candidate_layout(
                encoded.lengths[slot]["hand"], tuple(map(tuple, selections))
            ))
        lengths = [len(question) for question in candidates]
        cards = encoded.rows["hand"]
        indices, present = (np.concatenate(parts) for parts in zip(*layouts))
        indices = torch.as_tensor(indices, device=cards.device)
        present = torch.as_tensor(present, device=cards.device, dtype=cards.dtype)
        owners = torch.as_tensor(np.repeat(slots, lengths), device=cards.device)
        # Padding rows hold hidden states too. Exclude them from both totals.
        sizes = torch.tensor([r["hand"] for r in encoded.lengths], device=cards.device)
        valid = torch.arange(cards.shape[1], device=cards.device)[None] < sizes[:, None]
        card_totals = (cards * valid[..., None]).sum(1)
        count_totals = (encoded.hand_counts * valid[..., None]).sum(1)
        selected = cards[owners[:, None], indices] * present[:, :, None]
        held = card_totals[owners] - selected.sum(1)
        selected_counts = (
            encoded.hand_counts[owners[:, None], indices] * present[:, :, None]
        ).sum(1)
        held_counts = count_totals[owners] - selected_counts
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
