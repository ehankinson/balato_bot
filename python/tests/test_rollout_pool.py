import numpy as np
import pytest
import torch

from simulation.encoder import ResourceLimits
from simulation.policy import GamePolicy, ModelConfig
from simulation.rollout_pool import RolloutPool
from simulation.trainer import train
from simulation.training_config import TrainingConfig

SEEDS = [10, 11, 12, 13, 14]
DECKS = ["Red", "Magic", "Painted", "Red", "Magic"]
STAKES = ["White"] * len(SEEDS)


@pytest.fixture(scope="module", autouse=True)
def single_threaded():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def collect(pool, model, seeds=SEEDS, decks=DECKS, seed=0):
    return pool.collect(
        model,
        seeds,
        decks[: len(seeds)],
        STAKES[: len(seeds)],
        horizon=4,
        batch_size=2,
        max_consecutive_rejections=32,
        rewards=None,
        seed=seed,
    )


def assert_observations_equal(left, right):
    assert left.keys() == right.keys()
    for key in left:
        np.testing.assert_array_equal(left[key], right[key])


def commands(episodes):
    return [
        [transition.trace.command for transition in episode.transitions]
        for episode in episodes
    ]


@pytest.mark.parametrize("workers, games", [(2, 5), (3, 5), (4, 2)])
def test_parallel_rollouts_keep_game_order_and_use_current_weights(workers, games):
    torch.manual_seed(3)
    model = GamePolicy(ModelConfig(16, 2, 1)).eval()
    with RolloutPool(1, model.config, model.limits) as serial:
        expected = collect(serial, model, SEEDS[:games])
    with RolloutPool(workers, model.config, model.limits) as parallel:
        actual = collect(parallel, model, SEEDS[:games])
    assert len(actual) == games
    with torch.no_grad():
        for expected_episode, episode in zip(expected, actual):
            first = episode.transitions[0].observation
            assert_observations_equal(
                first, expected_episode.transitions[0].observation
            )
            # Workers start with their own random weights; this fails if they never load ours.
            assert episode.transitions[0].old_value == pytest.approx(
                model([first]).value.item(), abs=1e-5
            )


def test_seeded_parallel_collection_is_repeatable_across_calls():
    torch.manual_seed(5)
    model = GamePolicy(ModelConfig(16, 2, 1)).eval()
    with RolloutPool(2, model.config, model.limits) as pool:
        first = collect(pool, model, seed=21)
        second = collect(pool, model, seed=21)
    assert commands(first) == commands(second)


def test_pool_rejects_nonpositive_workers():
    with pytest.raises(ValueError, match="workers must be positive"):
        RolloutPool(0, ModelConfig(16, 2, 1), ResourceLimits())


def test_closed_parallel_pool_rejects_collection():
    model = GamePolicy(ModelConfig(16, 2, 1)).eval()
    pool = RolloutPool(2, model.config, model.limits)
    pool.close()
    with pytest.raises(RuntimeError, match="closed"):
        collect(pool, model)


def test_trainer_collects_an_iteration_through_worker_processes(tmp_path):
    config = TrainingConfig(
        iterations=1,
        episodes_per_update=4,
        rollout_batch_size=2,
        rollout_workers=2,
        ppo_epochs=1,
        minibatch_size=4,
        horizon=3,
        stop_at_ante_eight=False,
        model=ModelConfig(16, 2, 1),
        evaluation_interval=1,
        evaluation_episodes=1,
        checkpoint_path=str(tmp_path / "policy.pt"),
        tensorboard_log_dir=str(tmp_path / "logs"),
    )
    train(config)
    checkpoint = torch.load(config.checkpoint_path, weights_only=True)
    assert checkpoint["iterations_completed"] == 1
    assert checkpoint["training_config"]["rollout_workers"] == 2
    assert checkpoint["training_config"]["stop_at_ante_eight"] is False
