import math
import os
from dataclasses import dataclass, field

import balatro_engine as engine
from simulation.encoder import ResourceLimits
from simulation.policy import ModelConfig
from simulation.reward import (
    ANTE1_EXPLORATION_REWARDS,
    ANTE1_FINISH_REWARDS,
    ANTE1_MILESTONE_REWARDS,
    ANTE1_REWARDS,
    ANTE2_REWARDS,
    ANTE2_TERMINAL_REWARDS,
    ANTE4_REWARDS,
    SMALL_BLIND_FINISH_REWARDS,
    SMALL_BLIND_REWARDS,
    RewardConfig,
)


@dataclass(frozen=True)
class TrainingConfig:
    iterations: int = 1000
    branch_interval: int = 0
    branch_futures: int = 8
    branch_positions_per_role: int = 8
    branch_actions: int = 6
    hand_recognition_weight: float = 0.0
    winning_selection_weight: float = 0.0
    episodes_per_update: int = 4
    rollout_batch_size: int = 16
    rollout_workers: int = 1
    centralized_inference: bool = False
    ppo_epochs: int = 4
    parallel_ppo: bool = False
    cache_ppo_inputs: bool = False
    prefetch_ppo: bool = False
    minibatch_size: int = 16
    horizon: int = 4096
    stop_after_ante: int = 1
    small_blind_only: bool = False
    boss_abilities: bool = False
    boss_dataset: str | None = None
    max_consecutive_rejections: int = 32
    learning_rate: float = 3e-4
    clip_ratio: float = 0.2
    target_kl: float = 0.0
    entropy_coefficient: float = 0.001
    value_loss_coefficient: float = 0.5
    gamma: float = 1.0
    gae_lambda: float = 0.95
    max_gradient_norm: float = 0.5
    seed: int = 0
    device: str = "cpu"
    decks: tuple[str, ...] = ("Red", "Magic", "Painted")
    stake: str = "White"
    model: ModelConfig = field(default_factory=ModelConfig)
    limits: ResourceLimits = field(default_factory=ResourceLimits)
    rewards: RewardConfig = field(default_factory=RewardConfig)
    checkpoint_path: str = "tmp/paired.pt"
    checkpoint_interval: int = 250
    save_best_checkpoint: bool = True
    resume_checkpoint: str | None = None
    resume_optimizer: bool = False
    evaluation_interval: int = 10
    evaluation_episodes: int = 4
    fresh_evaluation_episodes: int = 0
    evaluation_seed: int = 1_000_000
    early_stop_success_rate: float = 0.0
    early_stop_evaluations: int = 3
    tensorboard_log_dir: str = "runs/paired"

    def __post_init__(self):
        if (
            not math.isfinite(self.early_stop_success_rate)
            or not 0 <= self.early_stop_success_rate <= 1
        ):
            raise ValueError("early_stop_success_rate must be between 0 and 1 (0 disables it)")
        if (
            type(self.early_stop_evaluations) is not int
            or self.early_stop_evaluations <= 0
        ):
            raise ValueError("early_stop_evaluations must be a positive integer")
        if not math.isfinite(self.target_kl) or self.target_kl < 0:
            raise ValueError("target_kl must be finite and nonnegative (0 disables it)")
        if type(self.centralized_inference) is not bool:
            raise ValueError("centralized_inference must be a boolean")
        if type(self.prefetch_ppo) is not bool:
            raise ValueError("prefetch_ppo must be a boolean")
        if type(self.cache_ppo_inputs) is not bool:
            raise ValueError("cache_ppo_inputs must be a boolean")
        if type(self.parallel_ppo) is not bool:
            raise ValueError("parallel_ppo must be a boolean")
        if self.parallel_ppo and self.device != "cpu":
            raise ValueError("parallel_ppo requires CPU training")
        if (self.rewards.optional_blind_entry or self.rewards.optional_blind_skip) and (
            self.small_blind_only or self.stop_after_ante != 1 or self.boss_dataset
        ):
            raise ValueError("ante1_exploration requires full Ante 1 training")
        if self.rewards.small_blind_entry is not None:
            if not self.small_blind_only:
                raise ValueError("Small Blind entry rewards require small_blind_only")
        elif (self.rewards.delayed_win or self.rewards.mistake_limit) and (
            self.stop_after_ante != 1 or self.small_blind_only or self.boss_dataset
        ):
            profile = "ante1_milestone" if self.rewards.mistake_limit else "ante1_finish"
            raise ValueError(f"{profile} requires full Ante 1 training")
        if self.boss_abilities and not self.boss_dataset:
            raise ValueError("boss_abilities requires a boss dataset")
        if self.boss_dataset and (
            self.small_blind_only
            or self.stop_after_ante != 1
            or self.decks != ("Red",)
            or self.stake != "White"
        ):
            raise ValueError(
                "boss curriculum requires Red/White, stop_after_ante=1, and small_blind_only=False"
            )
        if not math.isfinite(self.hand_recognition_weight) or self.hand_recognition_weight < 0:
            raise ValueError("hand_recognition_weight must be finite and nonnegative")
        if not math.isfinite(self.winning_selection_weight) or self.winning_selection_weight < 0:
            raise ValueError("winning_selection_weight must be finite and nonnegative")
        if self.winning_selection_weight and not self.hand_recognition_weight:
            raise ValueError("winning selection requires hand recognition")
        if self.hand_recognition_weight and (
            not self.model.use_hand_head
            or self.boss_dataset
            or (self.small_blind_only and self.rewards.small_blind_entry is None)
            or (not self.small_blind_only and self.stop_after_ante != 1)
        ):
            raise ValueError(
                "hand recognition requires the hand head and Small Blind selection or full Ante 1"
            )
        if type(self.branch_interval) is not int or self.branch_interval < 0:
            raise ValueError("branch_interval must be a non-negative integer")
        if self.rewards == ANTE2_TERMINAL_REWARDS and (
            self.stop_after_ante != 2 or self.small_blind_only or self.boss_dataset
        ):
            raise ValueError("ante2_terminal requires full Ante 2 training")
        if type(self.branch_actions) is not int or not 3 <= self.branch_actions <= 6:
            raise ValueError("branch_actions must be between 3 and 6")
        for name in ("branch_futures", "branch_positions_per_role"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.branch_interval:
            if not (
                self.rewards == ANTE2_TERMINAL_REWARDS
                or (self.rewards == ANTE1_REWARDS and self.stop_after_ante == 1
                    and not self.small_blind_only and not self.boss_dataset)
            ):
                raise ValueError("branch training requires full ante1 or ante2_terminal rewards")
            if not self.model.use_action_value:
                raise ValueError("branch training requires model.use_action_value")
        if type(self.checkpoint_interval) is not int or self.checkpoint_interval < 0:
            raise ValueError("checkpoint_interval must be a non-negative integer")
        if type(self.stop_after_ante) is not int or self.stop_after_ante < 0:
            raise ValueError("stop_after_ante must be a non-negative integer")
        for name in (
            "iterations",
            "episodes_per_update",
            "rollout_batch_size",
            "rollout_workers",
            "ppo_epochs",
            "minibatch_size",
            "horizon",
            "max_consecutive_rejections",
            "evaluation_interval",
            "evaluation_episodes",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if (
            not 0 < self.gamma <= 1
            or not 0 < self.gae_lambda <= 1
            or not 0 < self.clip_ratio < 1
        ):
            raise ValueError("invalid gamma, gae_lambda or clip_ratio")
        if (
            self.learning_rate <= 0
            or self.max_gradient_norm <= 0
            or self.entropy_coefficient < 0
            or self.value_loss_coefficient < 0
        ):
            raise ValueError("invalid optimizer configuration")
        if not all(
            math.isfinite(value)
            for value in (
                self.learning_rate,
                self.max_gradient_norm,
                self.entropy_coefficient,
                self.value_loss_coefficient,
                *(
                    value for value in self.rewards.__dict__.values()
                    if value is not None
                ),
            )
        ):
            raise ValueError("optimizer and reward settings must be finite")
        if type(self.fresh_evaluation_episodes) is not int or self.fresh_evaluation_episodes < 0:
            raise ValueError("fresh_evaluation_episodes must be a nonnegative integer")
        if not 0 <= self.seed < 2**64 or not 0 <= self.evaluation_seed < 2**64:
            raise ValueError("seeds must be unsigned 64-bit integers")
        deck_names = {
            name
            for name, value in vars(engine.Deck).items()
            if isinstance(value, engine.Deck)
        }
        if not self.decks or any(deck not in deck_names for deck in self.decks):
            raise ValueError("unknown or empty engine deck mix")
        stake_names = {
            name
            for name, value in vars(engine.Stake).items()
            if isinstance(value, engine.Stake)
        }
        if self.stake not in stake_names:
            raise ValueError("unknown engine stake")

    @classmethod
    def from_env(cls):
        values = {}
        defaults = cls()
        for name in cls.__dataclass_fields__:
            if name in {"model", "limits", "rewards"}:
                continue
            raw = os.getenv(f"BALATRO_{name.upper()}")
            if raw is not None:
                default = getattr(defaults, name)
                if default is None:
                    values[name] = raw or None
                    continue
                values[name] = (
                    raw.lower() in {"1", "true", "yes"}
                    if isinstance(default, bool)
                    else (
                        int(raw)
                        if isinstance(default, int)
                        else float(raw)
                        if isinstance(default, float)
                        else tuple(item.strip() for item in raw.split(","))
                        if isinstance(default, tuple)
                        else raw
                    )
                )
        for name, config_type in (
            ("model", ModelConfig),
            ("limits", ResourceLimits),
        ):
            options = {}
            for key, default in config_type().__dict__.items():
                raw = os.getenv(f"BALATRO_{name.upper()}_{key.upper()}")
                if raw is not None:
                    options[key] = (
                        raw.lower() in {"1", "true", "yes"}
                        if isinstance(default, bool)
                        else type(default)(raw)
                    )
            values[name] = config_type(**options)
        reward_profile = os.getenv("BALATRO_REWARD_PROFILE", "default")
        if reward_profile == "small_blind":
            values["rewards"] = SMALL_BLIND_REWARDS
        elif reward_profile == "small_blind_finish":
            values["rewards"] = SMALL_BLIND_FINISH_REWARDS
        elif reward_profile == "ante1":
            values["rewards"] = ANTE1_REWARDS
        elif reward_profile == "ante1_exploration":
            values["rewards"] = ANTE1_EXPLORATION_REWARDS
        elif reward_profile == "ante1_finish":
            values["rewards"] = ANTE1_FINISH_REWARDS
        elif reward_profile == "ante1_milestone":
            values["rewards"] = ANTE1_MILESTONE_REWARDS
        elif reward_profile == "ante2_terminal":
            values["rewards"] = ANTE2_TERMINAL_REWARDS
        elif reward_profile == "ante2":
            values["rewards"] = ANTE2_REWARDS
        elif reward_profile == "ante4":
            values["rewards"] = ANTE4_REWARDS
        elif reward_profile != "default":
            raise ValueError(
                "unknown reward profile; choose default, small_blind, small_blind_finish, ante1, "
                "ante1_exploration, ante1_finish, ante1_milestone, ante2, ante2_terminal, or ante4"
            )
        return cls(**values)
