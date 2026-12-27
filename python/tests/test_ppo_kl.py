from copy import deepcopy
from dataclasses import replace
from math import expm1
from unittest.mock import Mock

import pytest
import torch

import balatro_engine as engine
from simulation.agent import PairedPolicy, policy_optimizers
from simulation.policy import ModelConfig
from simulation.ppo import compute_gae, update_policy, update_specialist
from simulation.rollout import collect_runs
from simulation.training_config import TrainingConfig
from simulation.training_logging import (
    format_iteration_summary,
    write_iteration_metrics,
)


@pytest.fixture
def rollout():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(37)
    try:
        agent = PairedPolicy(ModelConfig(16, 2, 1))
        with torch.no_grad():
            agent.policies["shop"].action_head.bias[0] = 10
        episodes = collect_runs(
            agent,
            [1, 3, 9],
            [engine.Deck.Red] * 3,
            [engine.Stake.White] * 3,
            horizon=2,
            batch_size=3,
            stochastic=False,
        )
        assert all(e.transitions[1].observation["run.cat"][0] == 1 for e in episodes)
        yield agent, episodes
    finally:
        torch.set_num_threads(previous)


def shifted(t, delta):
    return replace(t, old_log_prob=t.old_log_prob - delta)


@pytest.mark.parametrize("parallel", [False, True])
def test_kl_stops_only_drifting_specialist_and_logs_it(rollout, parallel):
    agent, episodes = rollout
    episodes = [
        replace(e, transitions=(shifted(e.transitions[0], 0.4), e.transitions[1]))
        for e in episodes
    ]
    before = deepcopy(agent.policies["shop"].state_dict())
    optimizers = policy_optimizers(agent, 1e-5)
    config = TrainingConfig(target_kl=0.02, parallel_ppo=parallel, ppo_epochs=2)
    m = update_policy(agent, optimizers, episodes, config)
    assert m.shop_peak_kl == pytest.approx(expm1(0.4) - 0.4, abs=1e-6)
    assert m.shop_kl_stopped and not m.blind_kl_stopped
    assert m.shop_update_count == 0 and m.blind_update_count == m.update_count == 2
    assert not optimizers["shop"].state
    assert all(p.grad is None for p in agent.policies["shop"].parameters())
    torch.testing.assert_close(before, agent.policies["shop"].state_dict())
    summary = write_iteration_metrics(
        Mock(),
        1,
        episodes,
        m,
        1,
        train_seconds=0,
        eval_seconds=0,
        save_seconds=0,
        total_seconds=1,
    )
    assert "KL stop: shop 0.0918" in format_iteration_summary(1, summary)


@pytest.mark.parametrize("target,expected", [(0, 2), (0.02, 0), (0.04, 2)])
def test_kl_uses_weighted_minibatch_across_attention_chunks(rollout, target, expected):
    agent, episodes = rollout
    episodes = [
        replace(e, transitions=(shifted(e.transitions[0], 0.4 if i == 2 else 0),))
        for i, e in enumerate(episodes)
    ]
    policy = agent.policies["shop"]
    obs = [e.transitions[0].observation for e in episodes]
    tokens = policy.prepare(obs).present
    cells = sum(t.shape[1] for t in tokens.values()) ** 2
    policy.limits = replace(policy.limits, max_batch_attention_cells=2 * cells)
    assert policy.chunk_bounds(obs) == [(0, 2), (2, 3)]
    config = TrainingConfig(
        target_kl=target,
        ppo_epochs=2,
        minibatch_size=3,
        prefetch_ppo=True,
        cache_ppo_inputs=True,
    )
    optimizer = policy_optimizers(agent, 1e-5)
    metrics = update_policy(agent, optimizer, episodes, config)
    assert metrics.update_count == expected
    assert metrics.shop_kl_stopped == (expected == 0)
    assert metrics.blind_peak_kl == 0
    if target:
        assert metrics.shop_peak_kl == pytest.approx((expm1(0.4) - 0.4) / 3, abs=1e-5)
    if not expected:
        assert not optimizer["shop"].state
        assert metrics.policy_loss == metrics.value_loss == metrics.entropy == 0


def test_kl_preserves_earlier_steps_and_stops_remaining_epochs(rollout):
    agent, episodes = rollout
    steps = [episodes[0].transitions[0], shifted(episodes[1].transitions[0], -1)]
    data = compute_gae([replace(episodes[0], transitions=tuple(steps))], 1, 1)
    config = TrainingConfig(target_kl=0.02, minibatch_size=1)
    optim = policy_optimizers(agent, 1e-5)["shop"]
    metrics = update_specialist(
        agent.policies["shop"], optim, *data, config, [torch.arange(2)] * 2
    )
    assert metrics.kl_stopped and metrics.update_count == 1
    assert all(v["step"] == 1 for v in optim.state.values())


def test_target_kl_config(monkeypatch):
    assert TrainingConfig().target_kl == 0
    monkeypatch.setenv("BALATRO_TARGET_KL", "0.02")
    assert TrainingConfig.from_env().target_kl == 0.02
    for value in ("-1", "nan", "inf"):
        monkeypatch.setenv("BALATRO_TARGET_KL", value)
        with pytest.raises(ValueError, match="target_kl"):
            TrainingConfig.from_env()
