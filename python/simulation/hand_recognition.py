"""Winning-hand labels for sampled training positions, never policy inputs."""

import math
import random
from dataclasses import dataclass

import torch
from torch.nn import functional as F

import balatro_engine as engine
from simulation.boss_curriculum import observation_digest
from simulation.hand_ranking_data import HandQuestion, question_from_game
from simulation.reward import cleared_blind_kind


@dataclass(frozen=True)
class RecognitionExample:
    question: HandQuestion
    remaining: int
    train_score: bool = True
    played_winner: bool = False

    @property
    def has_winner(self):
        return max(self.question.scores) >= self.remaining


def collect_examples(episodes, seeds, decks, stake, *, winning_selection=False):
    """Replay one score sample per game and optionally every immediate win."""
    examples = {}
    offset = 0
    for episode, seed, deck in zip(episodes, seeds, decks, strict=True):
        steps = episode.transitions
        eligible = [
            i
            for i, t in enumerate(steps)
            if t.accepted and t.trace.command.kind in (2, 3)
        ]
        sample = random.Random(seed).choice(eligible) if eligible else None
        if sample is None and not winning_selection:
            offset += len(steps)
            continue
        game = engine.new(
            seed, deck=getattr(engine.Deck, deck), stake=getattr(engine.Stake, stake)
        )
        for i, step in enumerate(steps):
            if not step.accepted:
                continue
            obs = step.observation
            if i == sample or (winning_selection and obs["action_kinds"][2]):
                question = question_from_game(game, seed, i)
                if question is not None:
                    remaining = game.blind_target - game.blind_score
                    if i == sample or max(question.scores) >= remaining:
                        if observation_digest(
                            question.observation
                        ) != observation_digest(obs):
                            raise RuntimeError(
                                "hand recognition replay diverged from rollout"
                            )
                        examples[offset + i] = RecognitionExample(
                            question,
                            remaining,
                            i == sample,
                            step.trace.command.kind == 2
                            and cleared_blind_kind(obs, step.next_observation, True)
                            is not None,
                        )
            if i == sample and not winning_selection:
                break
            step.trace.command.apply(game)
        offset += len(steps)
    return examples


def winning_selection_loss(action_logits, action_mask, hand_logits, scores, remaining):
    """Negative log probability of playing any legal hand that clears this blind."""
    winners = [i for i, score in enumerate(scores) if score >= remaining]
    if not winners:
        return None
    masked = action_logits.masked_fill(~action_mask, -torch.inf)
    play_log_prob = F.log_softmax(masked, dim=0)[2]
    winning_log_prob = torch.logsumexp(
        F.log_softmax(hand_logits, dim=0)[winners], dim=0
    )
    return -play_log_prob - winning_log_prob


def report_selection(examples, writer, iteration):
    winners = [item for item in examples.values() if item.has_winner]
    hits = sum(item.played_winner for item in winners)
    writer.add_scalar("selection/opportunities", len(winners), iteration)
    rate = "n/a"
    if winners:
        writer.add_scalar("selection/played_winner", hits / len(winners), iteration)
        rate = f"{hits / len(winners):.1%} ({hits}/{len(winners)})"
    print(
        f"Winning selection | Iteration {iteration} | Played winner when available: {rate}",
        flush=True,
    )


def recognition_loss(predictions, examples):
    """Equally weight winning and losing groups when both exist.

    The score output predicts log(1 + chips). Put the decision boundary halfway
    between the last losing and first winning integer score. Regression anchors
    the scale while classification rewards all winning subsets.
    """
    losses = []
    for pred, example in zip(predictions, examples, strict=True):
        estimates = pred.log_scores
        labels = estimates.new_tensor(example.question.scores)
        winners = labels >= example.remaining
        logits = estimates - math.log1p(example.remaining - 0.5)
        binary = F.binary_cross_entropy_with_logits(
            logits, winners.to(estimates.dtype), reduction="none"
        )
        positives = winners.sum()
        negatives = (~winners).sum()
        weights = torch.where(
            winners,
            positives.clamp_min(1).reciprocal(),
            negatives.clamp_min(1).reciprocal(),
        )
        losses.append(
            (binary * weights).sum() / weights.sum()
            + F.smooth_l1_loss(estimates, labels.log1p())
        )
    return torch.stack(losses)


@torch.no_grad()
def report_recognition(policy, examples, writer, iteration):
    """Test on new rollout positions before PPO sees their labels."""
    items = [item for item in examples.values() if item.train_score]
    if not items:
        return
    observations = [item.question.observation for item in items]
    possible = recognized = policy_hit = 0
    total_loss = 0.0
    for start, stop in policy.chunk_bounds(observations):
        chunk = items[start:stop]
        predictions = policy.rank_hands(
            observations[start:stop], [item.question.targets for item in chunk]
        )
        total_loss += float(recognition_loss(predictions, chunk).sum())
        for pred, item in zip(predictions, chunk, strict=True):
            scores = item.question.scores
            if max(scores) >= item.remaining:
                possible += 1
                recognized += scores[int(pred.log_scores.argmax())] >= item.remaining
                policy_hit += scores[int(pred.logits.argmax())] >= item.remaining
    loss = total_loss / len(items)
    writer.add_scalar("recognition/loss", loss, iteration)
    writer.add_scalar("recognition/opportunities", possible, iteration)
    if possible:
        writer.add_scalar("recognition/score_hit", recognized / possible, iteration)
        writer.add_scalar("recognition/policy_hit", policy_hit / possible, iteration)
    score_hits = f"{recognized}/{possible}" if possible else "n/a"
    policy_hits = f"{policy_hit}/{possible}" if possible else "n/a"
    print(
        f"Hand recognition | Iteration {iteration} | Pre-update hands: {len(items)} | "
        f"Score pick wins: {score_hits} | Policy hand wins: {policy_hits} | "
        f"Loss: {loss:.3f}",
        flush=True,
    )
