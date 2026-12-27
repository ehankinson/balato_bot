import numpy as np
import pytest
import torch

from simulation.agent import PairedPolicy
from simulation.encoder import ResourceLimits
from simulation.policy import ModelConfig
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


def test_worker_snapshot_groups_weights_and_preserves_buffers(monkeypatch):
    from simulation import rollout_pool

    torch.manual_seed(37)
    model = PairedPolicy(ModelConfig(16, 2, 1))
    worker = PairedPolicy(model.config, model.limits)
    for policy in (model, worker):
        policy.register_buffer("counter", torch.tensor(0))
        policy.register_buffer("empty", torch.empty(0, 2))
    model.counter.fill_(2**40 + 1)
    expected = {name: value.clone() for name, value in model.state_dict().items()}
    monkeypatch.setattr(rollout_pool, "_worker_policy", worker)
    packed = rollout_pool._pack_weights(model)
    assert len(packed) == 2  # One float block, one integer block.
    model.counter.zero_()
    rollout_pool._load_worker_weights(packed)
    torch.testing.assert_close(worker.state_dict(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("workers, games", [(2, 5), (3, 5), (4, 2)])
def test_parallel_rollouts_keep_game_order_and_use_current_weights(workers, games):
    torch.manual_seed(3)
    model = PairedPolicy(ModelConfig(16, 2, 1)).eval()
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
                model.values([first]).item(), abs=1e-5
            )


def test_shared_worker_fields_preserve_each_snapshot_and_are_read_only():
    torch.manual_seed(20)
    model = PairedPolicy(ModelConfig(16, 2, 1)).eval()
    with RolloutPool(2, model.config, model.limits) as pool:
        actual = collect(pool, model, seed=18)
    # Reproduce each shard with the same seed, batch boundaries and decks.
    with RolloutPool(1, model.config, model.limits) as serial:
        expected = collect(serial, model, SEEDS[:2], DECKS[:2], seed=18)
        expected += collect(serial, model, SEEDS[2:], DECKS[2:], seed=19)
    assert commands(expected) == commands(actual)
    for left, right in zip(expected, actual, strict=True):
        for a, b in zip(left.transitions, right.transitions, strict=True):
            assert_observations_equal(a.observation, b.observation)
            assert_observations_equal(a.next_observation, b.next_observation)
            assert a.old_log_prob == pytest.approx(b.old_log_prob)
            assert a.old_value == pytest.approx(b.old_value)
    first = actual[0].transitions[0].observation
    assert (
        first["schema_version"]
        is actual[1].transitions[0].observation["schema_version"]
    )
    with pytest.raises(ValueError, match="read-only"):
        first["schema_version"][0] = 0
    with torch.no_grad():
        value = model.values([first])[0]
    assert float(value) == pytest.approx(actual[0].transitions[0].old_value, abs=1e-5)


def test_seeded_parallel_collection_is_repeatable_across_calls():
    torch.manual_seed(5)
    model = PairedPolicy(ModelConfig(16, 2, 1)).eval()
    with RolloutPool(2, model.config, model.limits) as pool:
        first = collect(pool, model, seed=21)
        second = collect(pool, model, seed=21)
    assert commands(first) == commands(second)


def test_pool_rejects_nonpositive_workers():
    with pytest.raises(ValueError, match="workers must be positive"):
        RolloutPool(0, ModelConfig(16, 2, 1), ResourceLimits())


def test_closed_parallel_pool_rejects_collection():
    model = PairedPolicy(ModelConfig(16, 2, 1)).eval()
    pool = RolloutPool(2, model.config, model.limits)
    pool.close()
    with pytest.raises(RuntimeError, match="closed"):
        collect(pool, model)


@pytest.mark.parametrize("use_hand_head", [False, True])
def test_trainer_collects_an_iteration_through_worker_processes(
    tmp_path, use_hand_head
):
    config = TrainingConfig(
        iterations=1,
        episodes_per_update=4,
        rollout_batch_size=2,
        rollout_workers=2,
        ppo_epochs=1,
        minibatch_size=4,
        horizon=3,
        stop_after_ante=0,
        small_blind_only=True,
        model=ModelConfig(16, 2, 1, use_hand_head=use_hand_head),
        evaluation_interval=1,
        evaluation_episodes=1,
        checkpoint_path=str(tmp_path / "policy.pt"),
        tensorboard_log_dir=str(tmp_path / "logs"),
    )
    train(config)
    checkpoint = torch.load(config.checkpoint_path, weights_only=True)
    assert checkpoint["iterations_completed"] == 1
    assert checkpoint["training_config"]["rollout_workers"] == 2
    assert checkpoint["training_config"]["stop_after_ante"] == 0
    assert checkpoint["training_config"]["small_blind_only"] is True


@pytest.mark.parametrize("workers", [1, 2])
def test_small_blind_mode_reaches_worker_rollouts(workers):
    torch.manual_seed(13)
    model = PairedPolicy(ModelConfig(16, 2, 1))
    with RolloutPool(workers, model.config, model.limits) as pool:
        episodes = pool.collect(
            model,
            [0, 1],
            ["Red"] * 2,
            ["White"] * 2,
            horizon=4,
            batch_size=2,
            max_consecutive_rejections=32,
            rewards=None,
            seed=10,
            small_blind_only=True,
        )
    assert len(episodes) == 2
    for episode in episodes:
        assert all(t.observation["run.cat"][0] == 1 for t in episode.transitions)
        assert not any(
            t.trace.command.kind in {0, 1, 4, 7, 12} for t in episode.transitions
        )


@pytest.mark.parametrize("randomize", [True, False])
def test_worker_evaluation_matches_serial_across_uneven_batches(randomize):
    from simulation.training_evaluation import evaluate_model

    torch.manual_seed(71)
    model = PairedPolicy(ModelConfig(16, 2, 1, use_hand_head=True)).eval()
    options = {
        "episodes": 7,
        "seed": 100,
        "horizon": 8,
        "batch_size": 3,
        "randomize_seeds": randomize,
        "stop_after_ante": 4,
    }
    serial = evaluate_model(model, **options)
    with RolloutPool(2, model.config, model.limits) as pool:
        parallel = evaluate_model(model, pool=pool, **options)
    assert serial == parallel


def test_centralized_workers_use_one_current_policy_and_keep_mixed_rules():
    torch.manual_seed(35)
    model = PairedPolicy(ModelConfig(16, 2, 1, use_hand_head=True))
    with RolloutPool(1, model.config, model.limits) as serial:
        expected = collect(serial, model, seed=42)
    with RolloutPool(4, model.config, model.limits, centralized=True) as central:
        assert central.engine_threads == 4
        actual = collect(central, model, seed=42)
        assert commands(expected) == commands(actual)
        assert model.training
        for left, right in zip(actual, expected, strict=True):
            assert_observations_equal(left.final_observation, right.final_observation)
            assert left.bootstrap_value == right.bootstrap_value
        with torch.no_grad():
            model.policies["shop"].value_head.weight.zero_()
            model.policies["shop"].value_head.bias.fill_(19)
        updated = collect(central, model, seed=42)
        assert all(e.transitions[0].old_value == 19 for e in updated)


def test_centralized_refill_preserves_seed_order_and_complete_trajectories(monkeypatch):
    from simulation.env import BatchEnv, GameEnv

    torch.manual_seed(32)
    model = PairedPolicy(ModelConfig(16, 2, 1, use_hand_head=True))
    seeds = list(range(15))
    resets = []
    reset = BatchEnv.reset

    def record_reset(self, slots, new_seeds):
        assert all(self.states[i].done for i in slots)
        resets.extend(new_seeds)
        return reset(self, slots, new_seeds)

    monkeypatch.setattr(BatchEnv, "reset", record_reset)
    with RolloutPool(3, model.config, model.limits, centralized=True) as pool:
        episodes = pool.collect(
            model,
            seeds,
            ["Red"] * len(seeds),
            ["White"] * len(seeds),
            horizon=10,
            batch_size=4,
            max_consecutive_rejections=32,
            rewards=None,
            seed=4,
            small_blind_only=True,
        )
    assert resets == seeds[4:]
    assert len({len(ep.transitions) for ep in episodes}) > 1
    for seed, ep in zip(seeds, episodes, strict=True):
        env = GameEnv(horizon=10, small_blind_only=True)
        observation = env.reset(seed)
        for transition in ep.transitions:
            assert_observations_equal(transition.observation, observation)
            result = env.step(transition.trace.command)
            assert result.accepted == transition.accepted
            assert result.reward == transition.reward
            observation = result.observation
        assert_observations_equal(observation, ep.final_observation)
        assert result.end_reason == ep.end_reason
        assert env.accepted_commands == ep.accepted_commands
        if result.truncated:
            with torch.no_grad():
                expected = model.eval().values([observation]).item()
            assert ep.bootstrap_value == pytest.approx(expected, abs=1e-5)
        else:
            assert ep.bootstrap_value == 0


def test_centralized_training_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("BALATRO_CENTRALIZED_INFERENCE", "true")
    assert TrainingConfig.from_env().centralized_inference
    with pytest.raises(ValueError, match="centralized_inference"):
        TrainingConfig(centralized_inference=1)
    config = TrainingConfig(
        iterations=1,
        centralized_inference=True,
        rollout_workers=3,
        rollout_batch_size=4,
        episodes_per_update=7,
        decks=("Red",),
        evaluation_interval=1,
        evaluation_episodes=6,
        fresh_evaluation_episodes=3,
        model=ModelConfig(16, 2, 1, use_hand_head=True),
        horizon=4,
        seed=34,
        checkpoint_path=str(tmp_path / "shared.pt"),
        tensorboard_log_dir=str(tmp_path / "logs"),
    )
    train(config)
    checkpoint = torch.load(config.checkpoint_path, weights_only=True)
    assert checkpoint["iterations_completed"] == 1
    assert checkpoint["evaluation"]["episodes"] == 6
    assert checkpoint["training_config"]["centralized_inference"]
    assert set(checkpoint["optimizer_state_dict"]) == {"shop", "blind"}
