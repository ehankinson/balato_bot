from copy import deepcopy
from dataclasses import asdict, replace
from threading import Event, get_ident

import pytest
import torch

import balatro_engine as engine
from simulation.agent import PairedPolicy, policy_optimizers
from simulation.policy import ModelConfig
from simulation.ppo import update_policy
from simulation.rollout import collect_runs
from simulation.training_config import TrainingConfig


@pytest.fixture
def rollout():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(72)
    try:
        pair = PairedPolicy(ModelConfig(16, 2, 1, use_hand_head=True))
        episodes = collect_runs(
            pair,
            [3, 7, 9],
            [engine.Deck.Red] * 3,
            [engine.Stake.White] * 3,
            horizon=5,
            batch_size=3,
            stochastic=False,
        )
        yield pair, episodes
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("cached,parallel", [(False, False), (True, True)])
def test_prefetch_matches_direct_update_with_partial_batches(rollout, cached, parallel):
    pair, episodes = rollout
    config = TrainingConfig(
        ppo_epochs=2, minibatch_size=4, parallel_ppo=parallel, cache_ppo_inputs=cached
    )

    if cached:
        # Force attention chunks within a minibatch and preserve a single Adam step.
        for policy in pair.policies.values():
            policy.limits = replace(policy.limits, max_batch_attention_cells=12_000)

    def run(enabled):
        agent = deepcopy(pair)
        optimizers = policy_optimizers(agent, config.learning_rate)
        torch.manual_seed(95)
        metrics = update_policy(
            agent, optimizers, episodes, replace(config, prefetch_ppo=enabled)
        )
        return (
            asdict(metrics),
            agent.state_dict(),
            [opt.state_dict() for opt in optimizers.values()],
            torch.get_rng_state(),
        )

    torch.testing.assert_close(run(False), run(True), atol=0, rtol=0)


def test_next_chunk_prepares_concurrently_and_failure_reaches_learner(
    rollout, monkeypatch
):
    pair, episodes = rollout
    policy = pair.policies["shop"]
    prepare = policy.prepare
    forward = policy.forward_batch
    learner = get_ident()
    learning = Event()
    preparing = Event()
    calls = []

    def record_prepare(observations):
        assert get_ident() != learner
        calls.append(1)
        if len(calls) == 2:
            assert learning.wait(10)
            preparing.set()
            raise ValueError("invalid second snapshot")
        return prepare(observations)

    def record_forward(*args, **kwargs):
        assert get_ident() == learner
        learning.set()
        assert preparing.wait(10)
        return forward(*args, **kwargs)

    monkeypatch.setattr(policy, "prepare", record_prepare)
    monkeypatch.setattr(policy, "forward_batch", record_forward)
    with pytest.raises(ValueError, match="invalid second snapshot"):
        update_policy(
            pair,
            policy_optimizers(pair, 1e-4),
            episodes,
            TrainingConfig(prefetch_ppo=True, ppo_epochs=1, minibatch_size=1),
        )
    assert len(calls) == 2


def test_prefetch_config(monkeypatch):
    assert not TrainingConfig().prefetch_ppo
    monkeypatch.setenv("BALATRO_PREFETCH_PPO", "true")
    assert TrainingConfig.from_env().prefetch_ppo
    with pytest.raises(ValueError, match="prefetch_ppo"):
        TrainingConfig(prefetch_ppo=1)


@pytest.mark.parametrize(
    "device",
    [
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="Metal unavailable"
            ),
        ),
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
def test_cpu_workers_feed_accelerator_and_checkpoint(tmp_path, device):
    from simulation.trainer import train

    config = TrainingConfig(
        seed=72,
        device=device,
        iterations=1,
        episodes_per_update=4,
        rollout_workers=2,
        rollout_batch_size=2,
        model=ModelConfig(16, 2, 1, use_hand_head=True),
        minibatch_size=2,
        ppo_epochs=1,
        prefetch_ppo=True,
        horizon=4,
        evaluation_interval=1,
        evaluation_episodes=2,
        checkpoint_path=str(tmp_path / "pipeline.pt"),
        tensorboard_log_dir=str(tmp_path / "logs"),
    )
    train(config)
    state = torch.load(config.checkpoint_path, weights_only=True, map_location="cpu")
    assert state["iterations_completed"] == 1
    assert state["training_config"]["prefetch_ppo"]
    assert state["optimizer_state_dict"]["shop"]["state"]
