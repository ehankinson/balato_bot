from copy import deepcopy
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

import balatro_engine as engine
from simulation.agent import PairedPolicy, decision_owner, policy_optimizers
from simulation.decoder import Command, decode_agent_batch, evaluate_actions, pack_commands
from simulation.env import BatchEnv
from simulation.hand_practice import update_practice
from simulation.hand_ranking_data import question_from_game
from simulation.policy import ModelConfig
from simulation.ppo import compute_gae, update_policy
from simulation.reward import ANTE1_REWARDS, ANTE2_REWARDS, transition_reward
from simulation.rollout import collect_runs
from simulation.training_config import TrainingConfig
from simulation.training_evaluation import save_checkpoint, load_checkpoint, load_policy


@pytest.fixture(autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    yield
    torch.set_num_threads(old)


def agent(hand=False):
    pair = PairedPolicy(ModelConfig(16, 2, 1, use_hand_head=hand))
    with torch.no_grad():
        for policy in pair.policies.values():
            policy.action_head.weight.zero_()
            policy.action_head.bias.fill_(-1000)
            policy.action_head.bias[0] = 1000
            policy.action_head.bias[2] = 900
            policy.source_query.weight.zero_()
            policy.source_query.bias.zero_()
            policy.target_query.weight.zero_()
            policy.target_query.bias.zero_()
            policy.stop_head.weight.zero_()
            policy.stop_head.bias.fill_(-1000)
    return pair


def test_pair_has_independent_parameters_and_only_blind_has_hand_head():
    pair = agent(True)
    shop, blind = pair.policies.values()
    assert {p.data_ptr() for p in shop.parameters()}.isdisjoint(p.data_ptr() for p in blind.parameters())
    assert not torch.equal(shop.roles.weight, blind.roles.weight)
    assert shop.hand_head is None and blind.hand_head is not None
    assert decision_owner(engine.new(0).observe()) == 'shop'
    g = engine.new(0)
    Command(0, source=0).apply(g)
    obs = g.observe()
    assert decision_owner(obs) == 'blind'
    obs['run.cat'][0] = 3
    obs['pack.cat'][2] = 1
    assert decision_owner(obs) == 'blind'
    obs['pack.cat'][2] = 2
    assert decision_owner(obs) == 'shop'
    obs['run.cat'][0] = 4
    with pytest.raises(ValueError, match='phase'):
        decision_owner(obs)


@pytest.mark.parametrize("action", [2, 3])
def test_milestone_rollout_reports_only_the_matching_mistake(action):
    from unittest.mock import Mock

    from simulation.ppo import PPOUpdateMetrics
    from simulation.reward import ANTE1_MILESTONE_REWARDS
    from simulation.training_logging import (
        format_iteration_summary,
        write_iteration_metrics,
    )

    pair = agent()
    with torch.no_grad():
        blind = pair.policies["blind"]
        blind.action_head.bias[action] = 2000
        blind.stop_head.bias.fill_(1000)
    episodes = collect_runs(
        pair,
        [193],
        [engine.Deck.Red],
        [engine.Stake.White],
        2,
        1,
        stochastic=False,
        rewards=ANTE1_MILESTONE_REWARDS,
    )
    assert [t.reward for t in episodes[0].transitions] == [0, -10]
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
    )
    line = format_iteration_summary(1, summary, show_mistakes=True)
    assert f"Missed plays: {int(action == 2)} | Broken wins: {int(action == 3)}" in line


def test_mixed_batch_routes_actions_values_and_inactive_slots():
    pair = agent()
    with torch.no_grad():
        pair.policies['shop'].action_head.bias[1] = 2000
        pair.policies['shop'].value_head.weight.zero_()
        pair.policies['shop'].value_head.bias.fill_(11)
        pair.policies['blind'].value_head.weight.zero_()
        pair.policies['blind'].value_head.bias.fill_(22)
    env = BatchEnv([0, 1, 2])
    env.step(pack_commands([Command(0, source=0), None, None]))
    with torch.no_grad():
        decoded, values = decode_agent_batch(pair, env.games, env.snapshots, np.array([True, True, False]), False)
    assert [t.command.kind if t else None for t in decoded.traces] == [2, 1, None]
    assert values.tolist() == [22, 11, 0]
    assert decoded.commands[2, 0] == -1
    assert all(r is None or r.accepted for r in env.step(decoded.commands).results)


def winning_episode(pair):
    # Seed 193's first five cards clear the 300-point blind in a single hand.
    return collect_runs(pair, [193], [engine.Deck.Red], [engine.Stake.White], 2, 1,
                        stochastic=False, small_blind_only=False, rewards=replace(ANTE2_REWARDS, ante1_completion=None))[0]


def test_value_loss_weight_changes_critic_gradients_without_rescaling_actor_or_metrics():
    base = PairedPolicy(ModelConfig(16, 2, 1))
    episodes = collect_runs(
        base, [193, 7, 9, 11], [engine.Deck.Red] * 4,
        [engine.Stake.White] * 4, 6, 4, stochastic=False,
    )
    config = TrainingConfig(
        ppo_epochs=1, minibatch_size=1000, learning_rate=1e-3,
        max_gradient_norm=1e9, entropy_coefficient=0,
    )
    trained, metrics = {}, {}
    for coefficient in (0.0, 0.05, 0.5):
        pair = deepcopy(base)
        optimizers = {
            role: torch.optim.SGD(policy.parameters(), lr=config.learning_rate)
            for role, policy in pair.policies.items()
        }
        torch.manual_seed(123)
        metrics[coefficient] = update_policy(
            pair, optimizers, episodes,
            replace(config, value_loss_coefficient=coefficient),
        )
        trained[coefficient] = pair
    assert metrics[0.0].shop_update_count and metrics[0.0].blind_update_count
    assert metrics[0.0].value_loss > 0
    assert asdict(metrics[0.0]) == pytest.approx(asdict(metrics[0.5]))
    for role in ("shop", "blind"):
        initial = base.policies[role]
        zero, small, normal = (trained[c].policies[role] for c in (0.0, 0.05, 0.5))
        torch.testing.assert_close(zero.value_head.weight, initial.value_head.weight)
        assert not torch.equal(normal.value_head.weight, initial.value_head.weight)
        torch.testing.assert_close(
            small.value_head.weight - initial.value_head.weight,
            0.1 * (normal.value_head.weight - initial.value_head.weight),
            atol=1e-7, rtol=1e-4,
        )
        torch.testing.assert_close(zero.action_head.weight, normal.action_head.weight)
        assert not torch.equal(zero.action_head.weight, initial.action_head.weight)
        torch.testing.assert_close(
            small.norm.weight - zero.norm.weight,
            0.1 * (normal.norm.weight - zero.norm.weight),
            atol=1e-7, rtol=1e-4,
        )


@pytest.mark.parametrize("hand", [False, True])
def test_parallel_updates_match_weights_optimizer_state_metrics_and_rng(hand):
    base = agent(hand)
    episodes = collect_runs(
        base, [193, 7, 9, 11], [engine.Deck.Red] * 4,
        [engine.Stake.White] * 4, 5, 4, stochastic=False,
    )
    results = []
    for parallel in (False, True):
        pair = deepcopy(base)
        optimizers = policy_optimizers(pair, 1e-4)
        config = TrainingConfig(ppo_epochs=2, minibatch_size=3, parallel_ppo=parallel)
        history = []
        for step in range(2):
            torch.manual_seed(345 + step)
            history.append(asdict(update_policy(pair, optimizers, episodes, config)))
        results.append((pair, optimizers, history, torch.get_rng_state()))
    sequential, concurrent = results
    for key, value in sequential[0].state_dict().items():
        torch.testing.assert_close(value, concurrent[0].state_dict()[key])
    for role in ("shop", "blind"):
        expected = sequential[1][role].state_dict()
        actual = concurrent[1][role].state_dict()
        assert expected["param_groups"] == actual["param_groups"]
        for parameter, state in expected["state"].items():
            for key, value in state.items():
                torch.testing.assert_close(value, actual["state"][parameter][key])
    for expected, actual in zip(sequential[2], concurrent[2]):
        assert actual == pytest.approx(expected)
    torch.testing.assert_close(sequential[3], concurrent[3])


def test_parallel_failure_waits_for_other_policy_before_returning(monkeypatch):
    import simulation.ppo as ppo

    pair = agent()
    episodes = [winning_episode(pair)]
    original = ppo.update_specialist
    completed = []

    def update(model, *args):
        if model is pair.policies["shop"]:
            raise RuntimeError("shop update failed")
        result = original(model, *args)
        completed.append("blind")
        return result

    monkeypatch.setattr(ppo, "update_specialist", update)
    with pytest.raises(RuntimeError, match="shop update failed"):
        update_policy(pair, policy_optimizers(pair, 1e-4), episodes,
                      TrainingConfig(ppo_epochs=1, parallel_ppo=True))
    assert completed == ["blind"]


@pytest.mark.parametrize("options", [{"parallel_ppo": 1}, {"parallel_ppo": True, "device": "mps"}])
def test_parallel_ppo_rejects_invalid_configuration(options):
    with pytest.raises(ValueError, match="parallel_ppo"):
        TrainingConfig(**options)


def test_shared_return_crosses_shop_to_blind_and_each_policy_updates():
    pair = agent()
    episode = winning_episode(pair)
    assert [decision_owner(t.observation) for t in episode.transitions] == ['shop', 'blind']
    assert episode.transitions[-1].reward == 25
    # Curriculum stop is external here; make this cleared blind the team objective.
    terminal = replace(episode.transitions[-1], terminated=True, truncated=False)
    episode = replace(episode, transitions=(episode.transitions[0], terminal), bootstrap_value=0)
    transitions, returns, _ = compute_gae([episode], 1, 1)
    assert returns.tolist() == pytest.approx([25, 25])
    for t in transitions:
        policy = pair.policy_for(t.observation)
        log, _ = evaluate_actions(policy, policy([t.observation]), [t.trace])
        assert float(log[0].detach()) == pytest.approx(t.old_log_prob, abs=1e-5)
    before = {role: deepcopy(p.state_dict()) for role, p in pair.policies.items()}
    optimizers = policy_optimizers(pair, 1e-4)
    metrics = update_policy(pair, optimizers, [episode], TrainingConfig(ppo_epochs=1, minibatch_size=8))
    assert metrics.shop_update_count == metrics.blind_update_count == 1
    for role in pair.policies:
        assert any(not torch.equal(before[role][k], v) for k, v in pair.policies[role].state_dict().items())
        assert optimizers[role].state


@pytest.mark.parametrize("parallel", [False, True])
def test_shop_only_batch_does_not_update_blind_or_its_optimizer(parallel):
    pair = agent(True)
    before = deepcopy(pair.policies['blind'].state_dict())
    episodes = collect_runs(pair, [0], [engine.Deck.Red], [engine.Stake.White], 1, stochastic=False)
    optimizers = policy_optimizers(pair, 1e-4)
    metrics = update_policy(pair, optimizers, episodes,
                            TrainingConfig(ppo_epochs=1, parallel_ppo=parallel))
    assert metrics.shop_update_count == 1 and metrics.blind_update_count == 0
    assert not optimizers['blind'].state
    for k, v in before.items():
        torch.testing.assert_close(v, pair.policies['blind'].state_dict()[k], rtol=0, atol=0)


def test_hand_practice_only_updates_blind():
    pair = agent(True)
    game = engine.new(193)
    Command(0, source=0).apply(game)
    question = question_from_game(game, 193, 0)
    before = {r:deepcopy(p.state_dict()) for r,p in pair.policies.items()}
    optimizer = torch.optim.Adam(pair.policies['blind'].parameters(), lr=1e-4)
    update_practice(pair.policies['blind'], optimizer, [question])
    for k, v in before['shop'].items():
        torch.testing.assert_close(v, pair.policies['shop'].state_dict()[k], rtol=0, atol=0)
    assert all(p.grad is None for p in pair.policies['shop'].parameters())
    assert any(not torch.equal(v, pair.policies['blind'].state_dict()[k]) for k,v in before['blind'].items())


def test_paired_checkpoint_roundtrips_both_models_and_optimizers(tmp_path):
    pair = agent(True)
    optimizers = policy_optimizers(pair, 1e-4)
    episodes = collect_runs(pair, [193], [engine.Deck.Red], [engine.Stake.White], 3, stochastic=False)
    update_policy(pair, optimizers, episodes, TrainingConfig(ppo_epochs=1))
    path = tmp_path/'team.pt'
    config = TrainingConfig(model=pair.config)
    save_checkpoint(path, pair, optimizers, 3, None, config)
    payload = torch.load(path, weights_only=True)
    assert payload['architecture'] == 'paired_shop_blind_v1'
    assert set(payload['optimizer_state_dict']) == {'shop', 'blind'}
    restored = PairedPolicy(pair.config)
    restored_optimizers = policy_optimizers(restored, 9e-4)
    state = load_checkpoint(path, restored, restored_optimizers, True)
    assert state.iterations_completed == 3
    for k,v in pair.state_dict().items():
        torch.testing.assert_close(v, restored.state_dict()[k], rtol=0, atol=0)
    for role in optimizers:
        assert restored_optimizers[role].param_groups[0]['lr'] == 1e-4
        assert len(restored_optimizers[role].state) == len(optimizers[role].state)
    assert isinstance(load_policy(path), PairedPolicy)
    del payload['optimizer_state_dict']['blind']
    torch.save(payload, path)
    untouched = deepcopy(restored.state_dict())
    with pytest.raises(ValueError, match='both shop and blind'):
        load_checkpoint(path, restored, restored_optimizers, True)
    for k,v in untouched.items():
        torch.testing.assert_close(v, restored.state_dict()[k], rtol=0, atol=0)
    payload['architecture'] = 'shared_attention_v2'
    torch.save(payload, path)
    with pytest.raises(ValueError, match='incompatible'):
        load_policy(path)


@pytest.mark.parametrize("rewards", [ANTE1_REWARDS, ANTE2_REWARDS])
def test_team_reward_has_no_action_or_inventory_shaping(rewards):
    assert rewards.avoidable_discard == 0
    assert rewards.strong_hand_discard == 0
    assert rewards.missed_winning_play == 0
    assert rewards.joker_inventory == 0
    game = engine.new(193)
    Command(0, source=0).apply(game)
    obs = game.observe()
    assert transition_reward(obs, obs, True, rewards, command_kind=3,
                             winning_hand_available=True, strong_hand_available=True) == 0


def test_chunked_specialists_keep_live_slots_and_exact_replay():
    torch.manual_seed(97)
    pair = agent(hand=True).eval()
    env = BatchEnv([0, 1, 2, 3, 4, 5, 6])
    env.step(pack_commands([Command(0, source=0) if i % 2 else None for i in range(7)]))
    active = np.array([True, True, False, True, True, True, True])
    with torch.no_grad():
        reference, values = decode_agent_batch(pair, env.games, env.snapshots, active, False)
        for role, policy in pair.policies.items():
            inputs = [o for i, o in enumerate(env.snapshots) if active[i] and decision_owner(o) == role]
            tokens = sum(v.shape[1] for v in policy.prepare(inputs).positions.values())
            policy.limits = replace(policy.limits, max_batch_attention_cells=tokens**2)
            assert len(policy.chunk_bounds(inputs)) == len(inputs)
        live = np.flatnonzero(active)
        torch.testing.assert_close(pair.values([env.snapshots[i] for i in live]), values[live])
        actual, chunk_values = decode_agent_batch(pair, env.games, env.snapshots, active, False)
        np.testing.assert_array_equal(reference.commands, actual.commands)
        torch.testing.assert_close(chunk_values, values)
        torch.testing.assert_close(actual.log_probs, reference.log_probs)
        assert actual.traces[2] is None
        for i in np.flatnonzero(active):
            obs = env.snapshots[i]
            policy = pair.policy_for(obs)
            logs, entropy = evaluate_actions(policy, policy([obs]), [actual.traces[i]])
            torch.testing.assert_close(logs[0], actual.log_probs[i])
            torch.testing.assert_close(entropy[0], actual.entropies[i])
    assert all(r is None or r.accepted for r in env.step(actual.commands).results)


def test_small_blind_selection_routes_rewards_and_skip_ends_practice():
    from simulation.reward import SMALL_BLIND_REWARDS

    pair = agent()

    def play(seed=193):
        return collect_runs(
            pair, [seed], [engine.Deck.Red], [engine.Stake.White], 8, 1,
            stochastic=False, small_blind_only=True, rewards=SMALL_BLIND_REWARDS,
        )[0]

    win = play()
    assert win.end_reason == "win"
    assert [(decision_owner(t.observation), t.reward) for t in win.transitions] == [
        ("shop", 5), ("blind", 53)
    ]
    _, returns, _ = compute_gae([win], 1, 1, separate_entry=True)
    assert returns.tolist() == pytest.approx([5, 53])
    loss = play(1)
    assert loss.end_reason == "loss"
    _, returns, _ = compute_gae([loss], 1, 1, separate_entry=True)
    assert returns[0].item() == pytest.approx(5)
    assert returns[1:].tolist() == pytest.approx([-100] * 4)
    with torch.no_grad():
        pair.policies["shop"].action_head.bias[1] = 2000
    skip = play()
    assert skip.end_reason == "loss"
    assert len(skip.transitions) == 1
    step = skip.transitions[0]
    assert step.trace.command.kind == 1
    assert step.terminated and step.reward == 0 and skip.bootstrap_value == 0

    from unittest.mock import Mock

    from simulation.ppo import PPOUpdateMetrics
    from simulation.training_logging import format_iteration_summary, write_iteration_metrics

    summary = write_iteration_metrics(
        Mock(), 1, [win, skip], PPOUpdateMetrics(0, 0, 0, 1), 1,
        train_seconds=0, eval_seconds=0, save_seconds=0, total_seconds=1,
        track_entry=True,
    )
    assert "Entered: 50.0%" in format_iteration_summary(1, summary)


def test_one_shot_metrics_separate_availability_and_conversion():
    from unittest.mock import Mock

    from simulation.ppo import PPOUpdateMetrics
    from simulation.reward import SMALL_BLIND_FINISH_REWARDS
    from simulation.training_logging import format_iteration_summary, write_iteration_metrics

    pair = agent()
    episodes = collect_runs(
        pair, [193, 0, 19], [engine.Deck.Red] * 3, [engine.Stake.White] * 3, 8, 3,
        stochastic=False, small_blind_only=True, rewards=SMALL_BLIND_FINISH_REWARDS,
    )
    summary = write_iteration_metrics(
        Mock(), 1, episodes, PPOUpdateMetrics(0, 0, 0, 1), 1,
        train_seconds=0, eval_seconds=0, save_seconds=0, total_seconds=1,
        track_entry=True, track_one_shot=True,
    )
    assert summary["rollout/one_shot_opportunities"] == 2
    assert summary["rollout/one_shot_wins"] == 1
    assert summary["rollout/one_shot_rate"] == pytest.approx(1 / 3)
    assert "One-shot: 33.3%" in format_iteration_summary(1, summary)
