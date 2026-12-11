"""Independent hand-ranking questions, split by source game before any variations."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import balatro_engine as engine
from simulation.boss_curriculum import BossDataset
from simulation.decoder import Command
from simulation.encoder import SCHEMA_VERSION

TRAINING_SAMPLER = "resampled_discard_paths_v1"


@dataclass(frozen=True)
class HandQuestion:
    observation: dict
    targets: tuple[tuple[int, ...], ...]
    scores: tuple[int, ...]
    source_seed: int
    variant: int


@dataclass(frozen=True)
class TrainingQuestionBatch:
    questions: tuple[HandQuestion, ...]
    resampled: int
    retained: int
    uncertain_attempts: int


def question_from_game(game, source_seed, variant):
    scores = game.certain_hand_scores()
    if scores is None:
        return None
    return HandQuestion(
        game.observe(),
        tuple(tuple(item["targets"]) for item in scores),
        tuple(item["score"] for item in scores),
        source_seed,
        variant,
    )


def _random_discard(game, rng):
    if not game.observe()["action_kinds"][3]:
        return False
    constraints = game.action_constraints(engine.Action.DiscardCards)
    available = np.flatnonzero(constraints["target_mask"])
    sizes = [
        n
        for n, legal in enumerate(constraints["count_mask"])
        if legal and 1 <= n <= len(available)
    ]
    if not sizes:
        return False
    size = int(rng.choice(sizes))
    targets = tuple(
        sorted(int(i) for i in rng.choice(available, size=size, replace=False))
    )
    Command(3, targets=targets).apply(game)
    return True


class TrainingQuestionSampler:
    """Resample training-only paths; the fixed evaluation questions never change.

    Original boss starts are retained as anchors. Other templates get new discard
    paths for each update. If all bounded attempts have uncertain scoring, reuse
    the certified template rather than teaching a lucky outcome as an exact label.
    """

    def __init__(self, dataset, seed, max_attempts=12):
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        if type(max_attempts) is not int or max_attempts <= 0:
            raise ValueError("max_attempts must be a positive integer")
        self.dataset, self.seed, self.max_attempts = dataset, seed, max_attempts
        self.sources = {
            record["seed"]: i for i, record in enumerate(dataset.splits["train"])
        }

    def refresh(self, templates, update):
        if not templates or type(update) is not int or update <= 0:
            raise ValueError("refresh needs templates and a positive update")
        if any(q.source_seed not in self.sources for q in templates):
            raise ValueError("training sampler cannot use held-out source games")
        if any(type(q.variant) is not int or q.variant < 0 for q in templates):
            raise ValueError("template variants must be nonnegative integers")
        questions = []
        resampled = uncertain = 0
        for template in templates:
            if template.variant == 0:
                questions.append(template)
                continue
            for attempt in range(self.max_attempts):
                game = self.dataset.game(self.sources[template.source_seed], "train")
                rng = np.random.default_rng(
                    [self.seed, template.source_seed, update, attempt]
                )
                for _ in range(template.variant):
                    if not _random_discard(game, rng):
                        break
                question = question_from_game(
                    game, template.source_seed, template.variant
                )
                if question is not None:
                    questions.append(question)
                    resampled += 1
                    break
                uncertain += 1
            else:
                questions.append(template)
        return TrainingQuestionBatch(
            tuple(questions), resampled, len(questions) - resampled, uncertain
        )


def question_metadata(corpus, variants, seed):
    return {
        "version": 1,
        "schema_version": SCHEMA_VERSION,
        "corpus_sha256": hashlib.sha256(Path(corpus).read_bytes()).hexdigest(),
        "variants_per_setup": variants,
        "seed": seed,
        "teacher": "certain_hand_scores_v1",
    }


def collect_questions(corpus, *, variants=4, seed=12345):
    if type(variants) is not int or variants <= 0:
        raise ValueError("variants must be a positive integer")
    dataset = BossDataset(corpus)
    splits = {}
    counts = {}
    for split, records in dataset.splits.items():
        questions = []
        skipped = 0
        for sample, record in enumerate(records):
            game = dataset.game(sample, split)
            # Each source gets its own deterministic sampler. Adding a record or
            # changing split traversal cannot change another source's questions.
            rng = np.random.default_rng([seed, record["seed"]])
            for variant in range(variants):
                question = question_from_game(game, record["seed"], variant)
                if question is not None:
                    questions.append(question)
                else:
                    skipped += 1
                if variant + 1 == variants or not _random_discard(game, rng):
                    break
        if not questions:
            raise ValueError(f"no deterministic questions in {split} split")
        splits[split] = questions
        counts[split] = {
            "questions": len(questions),
            "skipped": skipped,
            "sources": len({q.source_seed for q in questions}),
        }
    return splits, counts


def save_questions(path, splits, counts, metadata):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"question cache exists: {path}")
    payload = {
        "metadata": metadata,
        "counts": counts,
        "splits": {
            split: [
                {
                    "observation": {
                        k: torch.from_numpy(v.copy()) for k, v in q.observation.items()
                    },
                    "targets": q.targets,
                    "scores": q.scores,
                    "source_seed": q.source_seed,
                    "variant": q.variant,
                }
                for q in questions
            ]
            for split, questions in splits.items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_questions(path, metadata, corpus):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["metadata"] != metadata:
        raise ValueError(
            "question cache belongs to a different corpus or collection configuration"
        )
    dataset = BossDataset(corpus)
    if set(payload["splits"]) != {"train", "evaluation"}:
        raise ValueError("question cache needs train and evaluation splits")
    splits = {}
    for split, raw in payload["splits"].items():
        allowed = {record["seed"] for record in dataset.splits[split]}
        questions = []
        for item in raw:
            if item["source_seed"] not in allowed:
                raise ValueError("question cache leaks a source game across splits")
            targets = tuple(tuple(t) for t in item["targets"])
            scores = tuple(item["scores"])
            observation = {k: v.numpy() for k, v in item["observation"].items()}
            n = len(observation["hand.present"])
            if (
                not targets
                or len(targets) != len(scores)
                or len(set(targets)) != len(targets)
                or any(type(score) is not int or score < 0 for score in scores)
                or any(
                    not 1 <= len(t) <= 5
                    or tuple(sorted(set(t))) != t
                    or any(type(i) is not int or not 0 <= i < n for i in t)
                    for t in targets
                )
                or type(item["variant"]) is not int
                or not 0 <= item["variant"] < metadata["variants_per_setup"]
            ):
                raise ValueError("invalid hand question in cache")
            questions.append(
                HandQuestion(
                    observation, targets, scores, item["source_seed"], item["variant"]
                )
            )
        if not questions:
            raise ValueError("question splits cannot be empty")
        splits[split] = questions
    return splits, payload["counts"]
