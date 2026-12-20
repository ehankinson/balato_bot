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
    """Select the shared base and one (card, play position) term per played card."""
    layout = np.zeros((len(selections), 1 + 5 * length), dtype=np.float32)
    layout[:, 0] = 1
    for row, targets in enumerate(selections):
        if (
            not 1 <= len(targets) <= 5
            or tuple(sorted(set(targets))) != targets
            or targets[0] < 0
            or targets[-1] >= length
        ):
            raise ValueError("candidates must be unique ascending legal card indices")
        for position, card in enumerate(targets):
            layout[row, 1 + 5 * card + position] = 1
    # Layouts first seen during inference are also used by autograd during PPO.
    with torch.inference_mode(False):
        return torch.from_numpy(layout)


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

    def _project_cards(self, encoded, slots):
        """Factor the first linear layer without changing its learned parameters."""
        layer = self.head[0]
        width = encoded.state.shape[-1]
        counts = encoded.hand_counts.shape[-1]
        context, played, held, size, selected_counts, held_counts = layer.weight.split(
            [width, 5 * width, width, 1, counts, counts], dim=1
        )

        # Begin with every real card held. Exclude padding, which can contain
        # nonzero transformer states. Apply the first-layer bias only once.
        indices = torch.tensor(slots, device=encoded.state.device)
        cards = encoded.rows["hand"].index_select(0, indices)
        identities = encoded.hand_counts.index_select(0, indices)
        values = torch.cat((cards, identities), dim=-1)
        lengths = torch.tensor(
            [encoded.lengths[i]["hand"] for i in slots], device=cards.device
        )
        valid = torch.arange(cards.shape[1], device=cards.device) < lengths[:, None]
        totals = (values * valid[..., None]).sum(1)
        base = F.linear(
            torch.cat((encoded.state.index_select(0, indices), totals), dim=1),
            torch.cat((context, held, held_counts), dim=1),
            layer.bias,
        )

        # Playing a card removes its held contribution and adds its position,
        # selected rank/suit counts and one fifth of the selection-size weight.
        card_weights = played.reshape(-1, 5, width) - held[:, None]
        count_weights = (selected_counts - held_counts)[:, None].expand(-1, 5, -1)
        weights = torch.cat((card_weights, count_weights), dim=2)
        changes = F.linear(
            values, weights.transpose(0, 1).flatten(0, 1), size[:, 0].repeat(5) / 5
        )
        return torch.cat(
            (base[:, None], changes.reshape(len(slots), -1, layer.out_features)), dim=1
        )

    def forward(self, encoded, candidates, slots=None):
        slots = list(range(len(encoded.lengths))) if slots is None else slots
        if not candidates or len(slots) != len(candidates):
            raise ValueError(
                "encoded games and candidate lists must be nonempty and aligned"
            )
        groups = {}
        for index, (slot, selections) in enumerate(zip(slots, candidates)):
            if not selections:
                raise ValueError("a question needs legal candidate selections")
            # bool and float keys can compare equal to cached integer indices.
            if any(type(i) is not int for targets in selections for i in targets):
                raise ValueError(
                    "candidates must be unique ascending legal card indices"
                )
            layout = _candidate_layout(
                encoded.lengths[slot]["hand"], tuple(map(tuple, selections))
            )
            # Cached CPU tensors group identical legal sets by object identity.
            groups.setdefault(layout, []).append(index)

        projected = self._project_cards(encoded, slots)
        batches, order = [], []
        for layout, indices in groups.items():
            rows = projected
            if len(groups) > 1:
                rows = projected.index_select(
                    0, torch.tensor(indices, device=projected.device)
                )
            # Only add terms before the first nonlinearity.
            batches.append(
                (layout.to(projected) @ rows[:, : layout.shape[1]]).flatten(0, 1)
            )
            order.extend(indices)
        output = batches[0] if len(batches) == 1 else torch.cat(batches)
        for i in range(1, len(self.head)):
            output = self.head[i](output)

        lengths = [len(candidates[i]) for i in order]
        predictions = [None] * len(slots)
        for i, scores in zip(order, output.split(lengths), strict=True):
            predictions[i] = CandidatePredictions(scores[:, 0], scores[:, 1])
        return predictions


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
