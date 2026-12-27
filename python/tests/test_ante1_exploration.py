from dataclasses import replace

import pytest

from simulation.decoder import Command, pack_commands
from simulation.env import BatchEnv, GameEnv
from simulation.reward import ANTE1_EXPLORATION_REWARDS, ANTE1_REWARDS
from simulation.training_config import TrainingConfig


def test_exploration_profile_is_opt_in_for_full_ante_one(monkeypatch):
    monkeypatch.setenv("BALATRO_REWARD_PROFILE", "ante1_exploration")
    config = TrainingConfig.from_env()
    assert config.rewards == replace(
        ANTE1_REWARDS,
        small_blind=15.0,
        big_blind=15.0,
        optional_blind_entry=15.0,
        optional_blind_skip=-50.0,
    )
    for options in (
        {"small_blind_only": True},
        {"stop_after_ante": 2},
        {"boss_dataset": "entries.json"},
    ):
        with pytest.raises(ValueError, match="full Ante 1"):
            replace(config, **options)


@pytest.mark.parametrize("batched", [False, True])
def test_entry_and_clear_awarded_once_each(batched):
    if batched:
        env = BatchEnv([193], rewards=ANTE1_EXPLORATION_REWARDS)

        def step(command):
            return env.step(pack_commands([command])).results[0]
    else:
        env = GameEnv(rewards=ANTE1_EXPLORATION_REWARDS)
        env.reset(193)
        step = env.step
    assert step(Command(0, source=0)).reward == 15.0
    assert step(Command(2, targets=(0, 1, 2, 3, 4))).reward == 15.0
    assert step(Command(12)).reward == 0
    rejected = step(Command(0, source=0))
    assert not rejected.accepted and rejected.reward == 0
    assert step(Command(0, source=1)).reward == 15.0


@pytest.mark.parametrize(
    "rewards,expected", [(ANTE1_EXPLORATION_REWARDS, -50), (ANTE1_REWARDS, 0)]
)
def test_only_accepted_optional_skips_are_charged(rewards, expected):
    env = GameEnv(rewards=rewards)
    env.reset(0)
    for source in (0, 1):
        result = env.step(Command(1, source=source))
        assert result.accepted and result.reward == expected
    rejected = env.step(Command(1, source=2))
    assert not rejected.accepted and rejected.reward == 0
    entry = env.step(Command(0, source=2))
    assert entry.accepted and entry.reward == 0
    for _ in range(4):
        result = env.step(Command(2, targets=(0,)))
    assert result.end_reason == "loss" and result.reward == -100


def test_exploration_logs_count_games_with_both_skips():
    from unittest.mock import Mock

    from simulation.ppo import PPOUpdateMetrics
    from simulation.rollout import Episode, Transition
    from simulation.training_logging import (
        format_iteration_summary,
        write_iteration_metrics,
    )

    def episode(commands):
        env = GameEnv(rewards=ANTE1_EXPLORATION_REWARDS)
        obs = env.reset(193)
        steps = []
        for command in commands:
            result = env.step(command)
            assert result.accepted
            steps.append(
                Transition(
                    obs,
                    result.observation,
                    Mock(command=command),
                    0,
                    0,
                    result.reward,
                    True,
                    False,
                    False,
                    None,
                    None,
                    None,
                )
            )
            obs = result.observation
        return Episode(tuple(steps), 0, "horizon", len(steps))

    episodes = [
        episode([Command(1, source=0), Command(1, source=1)]),
        episode(
            [
                Command(0, source=0),
                Command(2, targets=(0, 1, 2, 3, 4)),
                Command(12),
                Command(1, source=1),
            ]
        ),
    ]
    summary = write_iteration_metrics(
        Mock(),
        1,
        episodes,
        PPOUpdateMetrics(0, 0, 0, 1),
        1,
        train_seconds=0,
        eval_seconds=0,
        save_seconds=0,
        total_seconds=1,
        track_exploration=True,
    )
    assert "Skipped both: 50.0% | Shops/game: 0.50" in format_iteration_summary(
        1, summary
    )
