from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

import balatro_engine as engine
from simulation.agent import PairedPolicy, policy_optimizers
from simulation.blind_advice import blind_examples
from simulation.decoder import ActionTrace, evaluate_actions
from simulation.env import GameEnv
from simulation.policy import ModelConfig
from simulation.ppo import PPOUpdateMetrics, prepare_replay_chunks, update_policy
from simulation.rollout import collect_episode, collect_runs
from simulation.training_config import TrainingConfig
from simulation.training_evaluation import load_checkpoint, load_policy, save_checkpoint
from simulation.training_logging import (
    format_iteration_summary,
    write_iteration_metrics,
)


@pytest.fixture
def pair():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    model = PairedPolicy(ModelConfig(16, 2, 1, use_blind_advice=True))
    with torch.no_grad():
        for policy in model.policies.values():
            policy.action_head.weight.zero_()
            policy.action_head.bias.fill_(-100)
            policy.action_head.bias[[0, 2, 12]] = 100
            policy.target_query.weight.zero_()
            policy.target_query.bias.zero_()
            policy.stop_head.weight.zero_()
            policy.stop_head.bias.fill_(-100)
    yield model
    torch.set_num_threads(previous)


def games(model, seeds, horizon):
    return collect_runs(
        model,
        seeds,
        [engine.Deck.Red] * len(seeds),
        [engine.Stake.White] * len(seeds),
        horizon,
        len(seeds),
        stochastic=False,
    )


def test_advice_only_at_offers_and_labels_are_per_blind(pair):
    win_then_loss, loss = games(pair, [193, 1], 16)
    assert [y for _, y in blind_examples([win_then_loss])] == [1, 0]
    assert [y for _, y in blind_examples([loss])] == [0]
    assert not list(blind_examples(games(pair, [193], 1)))
    for step in win_then_loss.transitions:
        message = step.trace.blind_advice
        if step.trace.command.kind == 0:
            assert len(message) == 17 and message[0] == 0.5
            assert ActionTrace.from_state(step.trace.to_state()).blind_advice == message
        else:
            assert message is None
    with torch.no_grad():
        pair.policies["shop"].action_head.bias[1] = 200
    skip = games(pair, [193], 1)[0]
    assert skip.transitions[0].trace.command.kind == 1
    assert not list(blind_examples([skip]))
    summary = write_iteration_metrics(
        Mock(),
        1,
        [win_then_loss, loss, skip],
        PPOUpdateMetrics(0, 0, 0, 1),
        1,
        train_seconds=0,
        eval_seconds=0,
        save_seconds=0,
        total_seconds=1,
        track_advice=True,
    )
    assert summary["advice/brier"] == 0.25
    assert "Blind odds: 50.0% predicted, 33.3% cleared" in format_iteration_summary(
        1, summary
    )


def test_receiver_and_readout_learn_and_replay_preserves_original_message(pair):
    config = TrainingConfig(model=pair.config, parallel_ppo=True, ppo_epochs=1)
    shop, blind = pair.policies.values()
    opt = policy_optimizers(pair, 1e-3)
    episodes = games(pair, [193], 2)
    update_policy(pair, opt, episodes, config)
    assert shop.advice_input.weight.abs().sum() > 0
    assert blind.advice_head.win.bias.item() > 0
    before = blind.advice_head.message.weight.detach().clone()
    update_policy(pair, opt, games(pair, [1], 6), config)
    assert not torch.equal(before, blind.advice_head.message.weight)
    with torch.no_grad():
        shop.action_head.weight[0, 0] = 1
        shop.advice_input.weight[0, 0] = 4
        shop.action_head.bias[1] = shop.action_head.bias[0]
    first = games(pair, [193], 1)[0].transitions[0]
    single = collect_episode(
        pair, GameEnv(horizon=1), 193, stochastic=False
    ).transitions[0]
    assert first.trace.blind_advice == pytest.approx(single.trace.blind_advice)
    assert first.old_log_prob == pytest.approx(single.old_log_prob)
    assert pair.values([first.observation]).item() == pytest.approx(first.old_value)
    with torch.no_grad():
        blind.advice_head.win.bias.fill_(-100)
    changed, _ = pair.decision_output(shop, [first.observation])
    log, _ = evaluate_actions(shop, changed, [first.trace])
    assert abs(log.item() - first.old_log_prob) > 1e-3
    chunk = next(prepare_replay_chunks(shop, [first], config, [torch.arange(1)]))
    replay = chunk.forward(shop, chunk.batch)
    log, _ = evaluate_actions(shop, replay, chunk.traces)
    assert log.item() == pytest.approx(first.old_log_prob, abs=1e-5)


def test_warm_start_and_resume_advice(pair, tmp_path, monkeypatch):
    monkeypatch.setenv("BALATRO_MODEL_USE_BLIND_ADVICE", "true")
    assert TrainingConfig.from_env().model.use_blind_advice
    base = PairedPolicy(replace(pair.config, use_blind_advice=False))
    source = tmp_path / "source.pt"
    save_checkpoint(
        source,
        base,
        policy_optimizers(base, 1e-4),
        5,
        None,
        TrainingConfig(model=base.config),
    )
    opt = policy_optimizers(pair, 1e-4)
    with pytest.raises(ValueError, match="configuration"):
        load_checkpoint(source, pair, opt, load_optimizer=True)
    load_checkpoint(source, pair)
    for key, value in base.state_dict().items():
        torch.testing.assert_close(value, pair.state_dict()[key])
    obs = engine.new(42).observe()
    expected = base.policy_for(obs)([obs])
    actual, _ = pair.decision_output(pair.policy_for(obs), [obs])
    torch.testing.assert_close(actual.action_logits, expected.action_logits)
    torch.testing.assert_close(actual.value, expected.value)
    target = tmp_path / "target.pt"
    config = TrainingConfig(model=pair.config, ppo_epochs=1)
    update_policy(pair, opt, games(pair, [1, 2], 4), config)
    save_checkpoint(target, pair, opt, 6, None, config)
    restored = load_policy(target)
    restored_opt = policy_optimizers(restored, 1e-4)
    load_checkpoint(target, restored, restored_opt, load_optimizer=True)
    torch.testing.assert_close(pair.state_dict(), restored.state_dict())
    for role in opt:
        torch.testing.assert_close(
            opt[role].state_dict(), restored_opt[role].state_dict()
        )
