import os
import random
import shutil
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

import balatro_engine as engine
from simulation.agent import ROLES, PairedPolicy
from simulation.encoder import SCHEMA_VERSION, ResourceLimits
from simulation.policy import ModelConfig
from simulation.reward import cleared_blind_kind
from simulation.rollout import collect_runs

ARCHITECTURE = "paired_shop_blind_v1"


@dataclass(frozen=True)
class EvaluationMetrics:
    episodes: int
    ante_eight_rate: float
    average_rounds: float
    losses: int
    truncations: int
    rejected_attempts: int
    ante1_clear_rate: float = 0.0

    @property
    def win_rate(self):
        return (self.episodes - self.losses - self.truncations) / self.episodes


@dataclass(frozen=True)
class _Outcome:
    ante_eight: bool
    rounds: int
    lost: bool
    truncated: bool
    rejected: int
    ante_one: bool
    bosses: tuple


def evaluate_batch(model, seeds, decks, stake, horizon, capture, options):
    """Summarize locally so large evaluation trajectories never cross processes."""
    results = collect_runs(
        model, seeds, [getattr(engine.Deck, deck) for deck in decks],
        [getattr(engine.Stake, stake)] * len(seeds), horizon, len(seeds),
        stochastic=False, **options,
    )
    outcomes = []
    for result, seed, deck in zip(results, seeds, decks, strict=True):
        bosses = ()
        if capture:
            from simulation.hand_rehearsal import BossReplayEntry

            bosses = BossReplayEntry.entries_from_episode(result, seed, deck, stake)
        outcomes.append(_Outcome(
            result.ante_eight_cleared,
            int(result.final_observation["run.counts"][1]),
            result.end_reason == "loss",
            result.transitions[-1].truncated,
            sum(not t.accepted for t in result.transitions),
            any(
                int(t.observation["run.counts"][0]) == 1
                and cleared_blind_kind(t.observation, t.next_observation, t.accepted) == 2
                for t in result.transitions
            ),
            bosses,
        ))
    return outcomes


def evaluate_model(
    model,
    episodes,
    seed,
    horizon,
    decks=(engine.Deck.Red, engine.Deck.Magic, engine.Deck.Painted),
    batch_size=16,
    stake=engine.Stake.White,
    holdout_callback=None,
    pool=None,
    randomize_seeds=False,
    **env_options,
):
    if episodes <= 0:
        raise ValueError("evaluation episodes must be positive")
    if not decks:
        raise ValueError("evaluation deck mix cannot be empty")
    if env_options.get("boss_dataset"):
        env_options["boss_split"] = "evaluation"
    # A local generator keeps diagnostic games independent of training RNG.
    # Reserve the upper half of the engine's u64 space for fresh games.
    if randomize_seeds:
        seeds = random.Random(seed).sample(range(2**63, 2**64 - 1), episodes)
    else:
        seeds = [seed + index for index in range(episodes)]
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    # PyO3 enums cannot be sent through the process pool.
    names = {int(d): name for name, d in vars(engine.Deck).items() if isinstance(d, engine.Deck)}
    deck_names = [names[int(decks[i % len(decks)])] for i in range(episodes)]
    stake_name = next(name for name, s in vars(engine.Stake).items()
                      if isinstance(s, engine.Stake) and s == stake)
    capture = holdout_callback is not None
    if pool is not None:
        env_options["engine_threads"] = pool.engine_threads
    if pool is not None and pool.workers > 1:
        outcomes = pool.evaluation_batches(
            model, seeds, deck_names, stake_name, horizon, batch_size, capture, env_options
        )
    else:
        outcomes = []
        for start in range(0, episodes, batch_size):
            outcomes.extend(evaluate_batch(
                model, seeds[start:start + batch_size], deck_names[start:start + batch_size],
                stake_name, horizon, capture, env_options,
            ))
    if capture:
        holdout_callback([o.bosses for o in outcomes])
    return EvaluationMetrics(
        episodes,
        sum(o.ante_eight for o in outcomes) / episodes,
        sum(o.rounds for o in outcomes) / episodes,
        sum(o.lost for o in outcomes),
        sum(o.truncated for o in outcomes),
        sum(o.rejected for o in outcomes),
        sum(o.ante_one for o in outcomes) / episodes,
    )


@dataclass(frozen=True)
class CheckpointState:
    iterations_completed: int
    evaluation: EvaluationMetrics | None
    best_evaluation: EvaluationMetrics | None
    training_config: dict
    hand_rehearsal_state: dict | None = None
    evaluation_success_streak: int = 0


def _read_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    required = {
        "model_config",
        "resource_limits",
        "training_config",
        "state_dict",
        "iterations_completed",
    }
    if (
        checkpoint.get("schema_version") != SCHEMA_VERSION
        or checkpoint.get("architecture") != ARCHITECTURE
        or not required.issubset(checkpoint)
    ):
        raise ValueError(
            "incompatible checkpoint: requires schema 1 and paired_shop_blind_v1; start fresh or explicitly convert an archive"
        )
    return checkpoint


def save_checkpoint(
    path,
    model,
    optimizer,
    iterations_completed,
    evaluation,
    config,
    *,
    best_evaluation=None,
    practice_state=None,
    hand_rehearsal_state=None,
    evaluation_success_streak=0,
):
    path = Path(path).absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "schema_version": SCHEMA_VERSION,
            "architecture": ARCHITECTURE,
            "game_rules_version": engine.rules_version(),
            "model_config": asdict(model.config),
            "resource_limits": asdict(model.limits),
            "training_config": asdict(config),
            "state_dict": {
                key: value.detach().cpu() for key, value in model.state_dict().items()
            },
            "optimizer_state_dict": {
                role: optimizer[role].state_dict() for role in ROLES
            },
            "iterations_completed": iterations_completed,
            "evaluation": asdict(evaluation) if evaluation else None,
            "best_evaluation": asdict(best_evaluation) if best_evaluation else None,
            "practice": practice_state,
            "hand_rehearsal": hand_rehearsal_state,
            "evaluation_success_streak": evaluation_success_streak,
        },
        temporary,
    )
    os.replace(temporary, path)


class CheckpointHistory:
    """Save latest weights, historical snapshots, and fresh evaluation winners."""

    def __init__(self, config, best_evaluation=None, evaluation_success_streak=0):
        self.config = config
        self.evaluation_success_streak = evaluation_success_streak
        self.path = Path(config.checkpoint_path)
        self.best_path = self.path.with_name(f"{self.path.stem}.best{self.path.suffix}")
        self.best_evaluation = best_evaluation
        if self.best_path.exists():
            previous = _read_checkpoint(self.best_path, "cpu")
            rules = previous.get("game_rules_version", 1)
            if rules != engine.rules_version():
                archive = self.path.parent / "checkpoints" / (
                    f"{self.path.stem}.rules_{rules}.iter_"
                    f"{previous['iterations_completed']:06d}.best{self.path.suffix}"
                )
                archive.parent.mkdir(parents=True, exist_ok=True)
                if not archive.exists():
                    shutil.copyfile(self.best_path, archive)
                self.best_evaluation = None
                self.evaluation_success_streak = 0

    @property
    def should_stop(self):
        return (
            self.config.early_stop_success_rate > 0
            and self.evaluation_success_streak >= self.config.early_stop_evaluations
        )

    def record_evaluation(self, evaluation):
        """Count scheduled evaluations; startup baselines do not extend the streak."""
        if (
            self.config.early_stop_success_rate > 0
            and evaluation.win_rate >= self.config.early_stop_success_rate
        ):
            self.evaluation_success_streak += 1
        else:
            self.evaluation_success_streak = 0

    def snapshot_due(self, iteration):
        interval = self.config.checkpoint_interval
        return interval > 0 and iteration % interval == 0

    def save(
        self,
        model,
        optimizer,
        iteration,
        evaluation,
        *,
        freshly_evaluated=False,
        snapshot=False,
        hand_rehearsal_state=None,
    ):
        if freshly_evaluated and evaluation is None:
            raise ValueError(
                "a fresh evaluation is required to select a best checkpoint"
            )
        improved = (
            self.config.save_best_checkpoint
            and freshly_evaluated
            and (
                self.best_evaluation is None
                or evaluation.win_rate > self.best_evaluation.win_rate
            )
        )
        if improved:
            save_checkpoint(
                self.best_path,
                model,
                optimizer,
                iteration,
                evaluation,
                self.config,
                best_evaluation=evaluation,
                hand_rehearsal_state=hand_rehearsal_state,
                evaluation_success_streak=self.evaluation_success_streak,
            )
            # Update only after the atomic best-file write succeeds. A later
            # snapshot/latest failure must not erase an already saved winner.
            self.best_evaluation = evaluation
        if snapshot:
            path = (
                self.path.parent
                / "checkpoints"
                / f"{self.path.stem}.iter_{iteration:06d}{self.path.suffix}"
            )
            save_checkpoint(
                path,
                model,
                optimizer,
                iteration,
                evaluation,
                self.config,
                best_evaluation=self.best_evaluation,
                hand_rehearsal_state=hand_rehearsal_state,
                evaluation_success_streak=self.evaluation_success_streak,
            )
        save_checkpoint(
            self.path,
            model,
            optimizer,
            iteration,
            evaluation,
            self.config,
            best_evaluation=self.best_evaluation,
            hand_rehearsal_state=hand_rehearsal_state,
            evaluation_success_streak=self.evaluation_success_streak,
        )


def load_checkpoint(path, model, optimizer=None, load_optimizer=False):
    checkpoint = _read_checkpoint(path, next(model.parameters()).device)
    if (
        ModelConfig(**checkpoint["model_config"]) != model.config
        or ResourceLimits(**checkpoint["resource_limits"]) != model.limits
    ):
        raise ValueError(
            "checkpoint model configuration or resource limits do not match"
        )
    if load_optimizer:
        if optimizer is None:
            raise ValueError("an optimizer is required to resume optimizer state")
        if "optimizer_state_dict" not in checkpoint:
            raise ValueError("checkpoint has no optimizer state")
        if set(checkpoint["optimizer_state_dict"]) != set(ROLES):
            raise ValueError("checkpoint must contain both shop and blind optimizer states")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    if load_optimizer:
        for role in ROLES:
            optimizer[role].load_state_dict(checkpoint["optimizer_state_dict"][role])
    same_rules = checkpoint.get("game_rules_version", 1) == engine.rules_version()
    if not same_rules:
        print(
            "Game rules changed: restored model/PPO state; clearing old rehearsal "
            "histories and evaluation records for the new engine.", flush=True,
        )
    return CheckpointState(
        checkpoint["iterations_completed"],
        EvaluationMetrics(**checkpoint["evaluation"])
        if same_rules and checkpoint.get("evaluation")
        else None,
        EvaluationMetrics(**checkpoint["best_evaluation"])
        if same_rules and checkpoint.get("best_evaluation")
        else None,
        checkpoint["training_config"],
        checkpoint.get("hand_rehearsal") if same_rules else None,
        checkpoint.get("evaluation_success_streak", 0) if same_rules else 0,
    )


def load_policy(path, device="cpu"):
    checkpoint = _read_checkpoint(path, device)
    model = PairedPolicy(
        ModelConfig(**checkpoint["model_config"]),
        ResourceLimits(**checkpoint["resource_limits"]),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model


def resume_latest_config(config):
    """Resume an interrupted run without resetting weights or adding another full budget."""
    path = Path(config.checkpoint_path)
    latest = _read_checkpoint(path, "cpu")
    start = (
        _read_checkpoint(config.resume_checkpoint, "cpu")["iterations_completed"]
        if config.resume_checkpoint
        else 0
    )
    remaining = start + config.iterations - latest["iterations_completed"]
    if remaining <= 0:
        raise ValueError("the configured training run is already complete")
    previous = latest["training_config"]
    if any(
        previous.get(name) != getattr(config, name)
        for name in (
            "evaluation_episodes",
            "evaluation_seed",
            "boss_dataset",
            "boss_abilities",
        )
    ):
        best = path.with_name(f"{path.stem}.best{path.suffix}")
        if best.exists():
            record = _read_checkpoint(best, "cpu")
            archive = (
                path.parent
                / "checkpoints"
                / (
                    f"{path.stem}.eval{previous.get('evaluation_episodes')}.iter_"
                    f"{record['iterations_completed']:06d}.best{path.suffix}"
                )
            )
            archive.parent.mkdir(parents=True, exist_ok=True)
            if not archive.exists():
                shutil.copyfile(best, archive)
    return replace(
        config, resume_checkpoint=str(path), resume_optimizer=True, iterations=remaining
    )
