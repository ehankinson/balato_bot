"""Teach score recognition to the blind specialist; preserve its shop partner."""

import argparse
import json
import math
import os
from dataclasses import dataclass, fields, replace
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from simulation.boss_curriculum import BossDataset
from simulation.hand_ranking import score_prediction_loss
from simulation.hand_ranking_data import (
    TRAINING_SAMPLER,
    TrainingQuestionSampler,
    collect_questions,
    load_questions,
    question_metadata,
    save_questions,
)
from simulation.training_evaluation import ARCHITECTURE, load_policy, save_checkpoint
from simulation.agent import policy_optimizers


@dataclass(frozen=True)
class HandPracticeConfig:
    source_checkpoint: str = "tmp/paired_ante1.best.pt"
    boss_dataset: str = "tmp/boss_entries_eval256.json"
    questions_path: str = "tmp/hand_ranking_questions.pt"
    checkpoint_path: str = "tmp/hand_practice.pt"
    tensorboard_log_dir: str = "runs/hand_ranking"
    resume_checkpoint: str = ""
    iterations: int = 1000
    questions_per_update: int = 32
    variants_per_setup: int = 4
    learning_rate: float = 1e-4
    max_gradient_norm: float = 0.5
    evaluation_interval: int = 25
    evaluation_setups: int = 256
    evaluation_seed: int = 20260728
    target_accuracy: float = 0.0
    seed: int = 12345
    device: str = "cpu"

    def __post_init__(self):
        if (
            not math.isfinite(self.target_accuracy)
            or not 0 <= self.target_accuracy <= 1
        ):
            raise ValueError("target_accuracy must be finite and between zero and one")
        for name in (
            "iterations",
            "questions_per_update",
            "variants_per_setup",
            "evaluation_interval",
            "evaluation_setups",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("seed", "evaluation_seed"):
            if (
                type(getattr(self, name)) is not int
                or not 0 <= getattr(self, name) < 2**64
            ):
                raise ValueError(f"{name} must be an unsigned 64-bit integer")
        for name in ("learning_rate", "max_gradient_norm"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        output = Path(self.checkpoint_path).resolve()
        checkpoints = {Path(self.source_checkpoint).resolve()}
        if self.resume_checkpoint:
            checkpoints.add(Path(self.resume_checkpoint).resolve())
        paths = [
            *checkpoints,
            Path(self.boss_dataset).resolve(),
            Path(self.questions_path).resolve(),
        ]
        paths += [
            output,
            output.with_suffix(".json"),
            output.with_name(f"{output.stem}.best{output.suffix}"),
            output.with_name(f"{output.stem}.best.json"),
        ]
        if len(set(paths)) != len(paths):
            raise ValueError(
                "inputs, question cache, and checkpoint outputs must be separate"
            )

    @classmethod
    def from_env(cls):
        defaults = cls()
        return cls(
            **{
                f.name: type(getattr(defaults, f.name))(raw)
                for f in fields(cls)
                if (raw := os.getenv(f"BALATRO_HAND_PRACTICE_{f.name.upper()}"))
                is not None
            }
        )


def update_practice(model, optimizer, questions, max_gradient_norm=0.5):
    if not questions:
        raise ValueError("a supervised update needs questions")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    observations = [q.observation for q in questions]
    total_regression = 0.0
    for start, stop in model.chunk_bounds(observations):
        chunk = questions[start:stop]
        predictions = model.rank_hands(
            observations[start:stop], [q.targets for q in chunk]
        )
        losses = []
        for prediction, question in zip(predictions, chunk):
            prediction.check_finite()
            loss = score_prediction_loss(prediction, question.scores)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite supervised hand loss")
            losses.append(loss)
            total_regression += float(loss.detach())
        (torch.stack(losses).sum() / len(questions)).backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_gradient_norm, error_if_nonfinite=True
    )
    optimizer.step()
    return {
        "score_loss": total_regression / len(questions),
        "gradient_norm": float(norm),
    }


def evaluate_practice(model, questions):
    if not questions:
        raise ValueError("evaluation needs held-out questions")
    correct = initial_correct = initial_count = policy_correct = 0
    qualities = []
    score_errors = []
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            observations = [q.observation for q in questions]
            for start, stop in model.chunk_bounds(observations):
                chunk = questions[start:stop]
                predictions = model.rank_hands(
                    observations[start:stop], [q.targets for q in chunk]
                )
                for prediction, question in zip(predictions, chunk):
                    prediction.check_finite()
                    index = int(prediction.log_scores.argmax())
                    maximum = max(question.scores)
                    policy_index = int(prediction.logits.argmax())
                    policy_correct += int(question.scores[policy_index] == maximum)
                    score = question.scores[index]
                    hit = score == maximum
                    correct += int(hit)
                    if question.variant == 0:
                        initial_correct += int(hit)
                        initial_count += 1
                    qualities.append(score / maximum if maximum else 1.0)
                    labels = prediction.log_scores.new_tensor(
                        [math.log1p(s) for s in question.scores]
                    )
                    score_errors.append(
                        float((prediction.log_scores - labels).abs().mean())
                    )
    finally:
        model.train(was_training)
    return {
        "correct": correct,
        "questions": len(questions),
        "accuracy": correct / len(questions),
        "policy_best_hand_rate": policy_correct / len(questions),
        "score_quality": sum(qualities) / len(qualities),
        "initial_correct": initial_correct,
        "initial_questions": initial_count,
        "initial_accuracy": initial_correct / initial_count if initial_count else None,
        "mean_log_score_error": sum(score_errors) / len(score_errors),
    }


def save_practice(path, model, optimizer, updates, config, metadata, evaluation):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(
        path,
        model,
        optimizer,
        0,
        None,
        config,
        practice_state={
            "objective": "score_prediction_v1",
            "updates": updates,
            "data_metadata": metadata,
            "training_sampler": TRAINING_SAMPLER,
            "evaluation": evaluation,
        },
    )
    sidecar = path.with_suffix(".json")
    temporary = sidecar.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(
            {
                "architecture": ARCHITECTURE,
                "updates": updates,
                "selection": "score_prediction_accuracy_then_score_quality",
                "evaluation": evaluation,
                "data_metadata": metadata,
                "training_sampler": TRAINING_SAMPLER,
            },
            indent=2,
        )
        + "\n"
    )
    temporary.replace(sidecar)


def load_practice(path, device="cpu"):
    model = load_policy(path, device)
    payload = torch.load(path, map_location=device, weights_only=True)
    if not model.config.use_hand_head or not payload.get("practice"):
        raise ValueError("requires a paired-policy hand-practice checkpoint")
    return model, payload


def _training_batch(questions, update, size, seed):
    # One permutation per pass. No question is skipped at a short final batch.
    batches = math.ceil(len(questions) / size)
    epoch, batch = divmod(update - 1, batches)
    generator = torch.Generator().manual_seed((seed + epoch) % 2**64)
    indices = torch.randperm(len(questions), generator=generator)[
        batch * size : (batch + 1) * size
    ]
    return [questions[i] for i in indices.tolist()]


def train_hand_practice(config, *, evaluate_only=False, collect_only=False):
    output = Path(config.checkpoint_path)
    best_path = output.with_name(f"{output.stem}.best{output.suffix}")
    if (
        not evaluate_only
        and not collect_only
        and any(
            p.exists()
            for p in (
                output,
                best_path,
                output.with_suffix(".json"),
                best_path.with_suffix(".json"),
            )
        )
    ):
        raise FileExistsError(
            "practice output exists; choose separate checkpoint/log paths"
        )
    dataset = BossDataset(config.boss_dataset)
    if config.evaluation_setups > len(dataset.splits["evaluation"]):
        raise ValueError("evaluation needs distinct held-out source games")
    metadata = question_metadata(
        config.boss_dataset, config.variants_per_setup, config.seed
    )
    if Path(config.questions_path).exists():
        splits, counts = load_questions(
            config.questions_path, metadata, config.boss_dataset
        )
    else:
        print(
            "Collecting independent supervised questions and all legal hand scores...",
            flush=True,
        )
        splits, counts = collect_questions(
            config.boss_dataset, variants=config.variants_per_setup, seed=config.seed
        )
        save_questions(config.questions_path, splits, counts, metadata)
    print(
        f"Score practice data | Training templates: {counts['train']['questions']} | "
        f"Fixed held out: {counts['evaluation']['questions']} | "
        f"Skipped uncertain: {counts['train']['skipped'] + counts['evaluation']['skipped']}",
        flush=True,
    )
    if collect_only:
        return None
    evaluation_seeds = {
        dataset.record(sample, "evaluation")["seed"]
        for sample in range(
            config.evaluation_seed, config.evaluation_seed + config.evaluation_setups
        )
    }
    evaluation_questions = [
        q for q in splits["evaluation"] if q.source_seed in evaluation_seeds
    ]
    if not evaluation_questions:
        raise ValueError(
            "no deterministic questions in the selected evaluation sources"
        )
    torch.manual_seed(config.seed)
    if config.resume_checkpoint:
        model, source = load_practice(config.resume_checkpoint, config.device)
        if source["practice"]["data_metadata"] != metadata:
            raise ValueError(
                "resume practice uses a different question corpus/configuration"
            )
        completed = source["practice"]["updates"]
    else:
        model = load_policy(config.source_checkpoint, config.device).with_hand_head()
        source = None
        completed = 0
    optimizer = policy_optimizers(model, config.learning_rate)
    if source:
        for role, policy_optimizer in optimizer.items():
            if role == "blind" and source["practice"].get("objective") != "score_prediction_v1":
                continue
            policy_optimizer.load_state_dict(source["optimizer_state_dict"][role])
            for group in policy_optimizer.param_groups:
                group["lr"] = config.learning_rate
    latest_evaluation = None

    def evaluate(update, writer=None):
        grade = evaluate_practice(model.policies["blind"], evaluation_questions)
        initial = (
            f"{grade['initial_accuracy']:.1%}"
            if grade["initial_accuracy"] is not None
            else "n/a"
        )
        print(
            f"Score recognition | Update: {update} | Best hand: {grade['accuracy']:.1%} "
            f"({grade['correct']}/{grade['questions']}) | Score quality: {grade['score_quality']:.1%} "
            f"| Starting hands: {initial} | Log-score error: {grade['mean_log_score_error']:.3f}",
            flush=True,
        )
        if writer:
            for key, value in grade.items():
                if value is not None:
                    writer.add_scalar(f"score_prediction_evaluation/{key}", value, update)
        return grade

    if evaluate_only:
        evaluate(completed)
        return model
    sampler = TrainingQuestionSampler(dataset, config.seed)
    print(
        "Training uses resampled card combinations; initial snapshots remain as anchors.",
        flush=True,
    )
    with SummaryWriter(config.tensorboard_log_dir) as writer:
        latest_evaluation = evaluate(completed, writer)
        best_grade = (latest_evaluation["accuracy"], latest_evaluation["score_quality"])
        save_practice(
            output, model, optimizer, completed, config, metadata, latest_evaluation
        )
        save_practice(
            best_path, model, optimizer, completed, config, metadata, latest_evaluation
        )
        start = completed
        if (
            config.target_accuracy
            and latest_evaluation["accuracy"] >= config.target_accuracy
        ):
            print(
                "Target best-hand accuracy already reached; preserving this checkpoint.",
                flush=True,
            )
            return model
        try:
            for update in range(start + 1, start + config.iterations + 1):
                templates = _training_batch(
                    splits["train"], update, config.questions_per_update, config.seed
                )
                batch = sampler.refresh(templates, update)
                questions = batch.questions
                latest_evaluation = None
                metrics = update_practice(
                        model.policies["blind"], optimizer["blind"], questions, config.max_gradient_norm
                )
                completed = update
                if (
                    update % config.evaluation_interval == 0
                    or update == start + config.iterations
                ):
                    latest_evaluation = evaluate(update, writer)
                    grade = (
                        latest_evaluation["accuracy"],
                        latest_evaluation["score_quality"],
                    )
                    if grade > best_grade:
                        best_grade = grade
                        save_practice(
                            best_path,
                            model,
                            optimizer,
                            completed,
                            config,
                            metadata,
                            latest_evaluation,
                        )
                save_practice(
                    output,
                    model,
                    optimizer,
                    completed,
                    config,
                    metadata,
                    latest_evaluation,
                )
                for key, value in metrics.items():
                    writer.add_scalar(f"score_prediction_training/{key}", value, update)
                for key, value in {
                    "resampled_questions": batch.resampled,
                    "retained_questions": batch.retained,
                    "uncertain_attempts": batch.uncertain_attempts,
                }.items():
                    writer.add_scalar(f"score_prediction_training/{key}", value, update)
                print(
                    f"Score practice update {update} | Questions: {len(questions)} | "
                    f"Candidate labels: {sum(len(q.scores) for q in questions)} | "
                    f"Resampled: {batch.resampled} | Retained: {batch.retained} | "
                    f"Uncertain: {batch.uncertain_attempts} | "
                    f"Score loss: {metrics['score_loss']:.3f}",
                    flush=True,
                )
                if (
                    config.target_accuracy
                    and latest_evaluation is not None
                    and latest_evaluation["accuracy"] >= config.target_accuracy
                ):
                    print(
                        f"Target best-hand accuracy reached at update {completed}.",
                        flush=True,
                    )
                    break
        except KeyboardInterrupt:
            save_practice(output, model, optimizer, completed, config, metadata, None)
            print("Hand practice interrupted; latest paired agent saved.", flush=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--resume-checkpoint")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--evaluate-only", action="store_true")
    modes.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    config = HandPracticeConfig.from_env()
    if args.iterations is not None:
        config = replace(config, iterations=args.iterations)
    if args.resume_checkpoint is not None:
        config = replace(config, resume_checkpoint=args.resume_checkpoint)
    torch.set_num_threads(1)
    train_hand_practice(
        config, evaluate_only=args.evaluate_only, collect_only=args.collect_only
    )


if __name__ == "__main__":
    main()
