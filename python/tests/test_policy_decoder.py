import numpy as np
import pytest
import torch
from torch.distributions import Categorical

import balatro_engine as engine
from simulation.decoder import (
    ActionTrace,
    Choice,
    Command,
    decode_action,
    evaluate_actions,
)
from simulation.policy import GamePolicy, ModelConfig
from simulation.policy_actions import action_kind_mask, policy_observation
from simulation.rollout import Episode, Transition
from simulation.training_config import TrainingConfig


@pytest.fixture(scope="module", autouse=True)
def single_threaded():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def playing_game(deck=engine.Deck.Red):
    game = engine.new(0, deck=deck)
    game.apply_action(engine.Action.SelectBlind, source=0)
    return game


def two_joker_game():
    game = engine.new(79, deck=engine.Deck.Yellow)
    game.apply_action(engine.Action.SelectBlind, source=0)
    for _ in range(4):
        if game.decision_point != 1:
            break
        game.apply_action(engine.Action.PlayCards, targets=np.arange(5, dtype=np.int32))
    assert game.decision_point == 2
    for _ in range(2):
        game.apply_action(engine.Action.BuyShopItem, source=0)
    assert len(game.observe()["jokers.present"]) == 2
    return game


def forced_output(model, observation, kind):
    output = model([observation])
    output.action_logits = torch.full_like(output.action_logits, -1000)
    output.action_logits[0, kind] = 1000
    return output


@pytest.mark.parametrize("kind", [2, 3, 15, 16])
def test_selected_targets_counts_and_permutations_follow_rust_constraints(kind):
    torch.manual_seed(10)
    policy = GamePolicy(ModelConfig(16, 2, 1))
    game = two_joker_game() if kind == 15 else playing_game()
    observation = game.observe()
    output = forced_output(policy, observation, kind)
    decoded = decode_action(policy, output, game, observation)
    command = decoded.trace.command
    assert command.kind == kind
    selected = command.order if command.order is not None else command.targets
    assert len(set(selected)) == len(selected)
    if kind in (2, 3):
        assert 1 <= len(selected) <= 5
        assert list(selected) == sorted(selected)
    else:
        length = len(observation[f"{'hand' if kind == 16 else 'jokers'}.present"])
        assert sorted(selected) == list(range(length))
        assert selected != tuple(range(length))
    logs, entropies = evaluate_actions(policy, output, [decoded.trace])
    torch.testing.assert_close(logs[0], decoded.log_prob)
    torch.testing.assert_close(entropies[0], decoded.entropy)
    assert decoded.trace.choices[-1].selected == (2 if kind == 15 else 8)
    command.apply(game)


@pytest.mark.parametrize("kind, collection", [(15, "jokers"), (16, "hand")])
@pytest.mark.parametrize("length", [0, 1, 2])
def test_policy_reorder_kind_masks_require_two_rows_and_preserve_raw_legality(
    kind, collection, length
):
    observation = two_joker_game().observe() if kind == 15 else playing_game().observe()
    # Exercise the policy boundary even when Rust permits an identity-only reorder.
    observation[f"{collection}.present"] = observation[f"{collection}.present"][:length]
    assert observation["action_kinds"][kind]
    before = {key: value.copy() for key, value in observation.items()}
    allowed = policy_observation(observation, ())
    blocked = policy_observation(observation, {kind})
    other_collection = policy_observation(observation, {31 - kind})
    assert bool(allowed["action_kinds"][kind]) == (length >= 2)
    assert not blocked["action_kinds"][kind]
    np.testing.assert_array_equal(
        other_collection["action_kinds"], allowed["action_kinds"]
    )
    np.testing.assert_array_equal(action_kind_mask(blocked), blocked["action_kinds"])
    unchanged = [index for index in range(18) if index not in (15, 16)]
    np.testing.assert_array_equal(
        allowed["action_kinds"][unchanged], observation["action_kinds"][unchanged]
    )
    assert not np.shares_memory(allowed["action_kinds"], observation["action_kinds"])
    for key, value in before.items():
        np.testing.assert_array_equal(observation[key], value, err_msg=key)
    observation["action_kinds"][kind] = False
    assert not action_kind_mask(observation)[kind]


@pytest.mark.parametrize("length", [0, 1])
def test_decoder_masks_identity_only_joker_reorders_despite_preferred_logits(length):
    torch.manual_seed(23)
    game = two_joker_game() if length else engine.new(0)
    if length:
        game.apply_action(engine.Action.SellJoker, source=0)
    observation = game.observe()
    assert len(observation["jokers.present"]) == length
    assert observation["action_kinds"][15]
    before = {key: value.copy() for key, value in observation.items()}
    policy = GamePolicy(ModelConfig(16, 2, 1)).eval()
    output = forced_output(policy, observation, 15)
    decoded = decode_action(policy, output, game, observation, stochastic=False)
    assert decoded.trace.command.kind != 15
    assert not decoded.trace.choices[0].mask[15]
    assert torch.isfinite(decoded.log_prob) and torch.isfinite(decoded.entropy)
    for key, value in before.items():
        np.testing.assert_array_equal(observation[key], value, err_msg=key)
    # This restriction belongs to the policy, not the engine's legal commands.
    game.apply_action(
        engine.Action.ReorderJokers, order=np.arange(length, dtype=np.int32)
    )


@pytest.mark.parametrize(
    "kind, deck, length",
    [
        (16, engine.Deck.Red, 8),
        (16, engine.Deck.Painted, 10),
        (15, engine.Deck.Yellow, 2),
    ],
)
def test_identity_prefix_forces_penultimate_deviation_and_replays_saved_masks(
    kind, deck, length
):
    torch.manual_seed(31)
    policy = GamePolicy(ModelConfig(16, 2, 1)).eval()
    # Equal pointer scores greedily select the lowest remaining index, forcing
    # the identity prefix rather than relying on a random nonidentity sample.
    with torch.no_grad():
        policy.target_query.weight.zero_()
        policy.target_query.bias.zero_()
        policy.stop_head.weight.zero_()
        policy.stop_head.bias.zero_()
    game = two_joker_game() if kind == 15 else playing_game(deck)
    observation = game.observe()
    before = {key: value.copy() for key, value in observation.items()}
    output = forced_output(policy, observation, kind)
    decoded = decode_action(policy, output, game, observation, stochastic=False)
    expected_order = (*range(length - 2), length - 1, length - 2)
    assert decoded.trace.command.order == expected_order
    selections = decoded.trace.choices[1:]
    assert len(selections) == length + 1
    action = engine.Action.ReorderJokers if kind == 15 else engine.Action.ReorderHand
    for index, choice in enumerate(selections):
        assert choice.prefix == expected_order[:index]
        raw = game.selection_constraints(
            action, np.array(choice.prefix, dtype=np.int32)
        )
        expected_mask = np.concatenate((raw["target_mask"], raw["can_submit"]))
        if index == length - 2:
            assert expected_mask[length - 2 : length].all()
            expected_mask[length - 2] = False
        np.testing.assert_array_equal(choice.mask, expected_mask)
        assert choice.mask[choice.selected] and not choice.mask.flags.writeable
    assert selections[-1].selected == length
    # Uniform pointer distributions give an independent likelihood/entropy oracle.
    expected_entropy = sum(np.log(choice.mask.sum()) for choice in selections)
    assert decoded.log_prob.item() == pytest.approx(-expected_entropy, abs=2e-6)
    assert decoded.entropy.item() == pytest.approx(expected_entropy, abs=2e-6)
    decoded.trace.command.apply(game)
    collection = "jokers" if kind == 15 else "hand"
    np.testing.assert_array_equal(
        game.observe()[f"{collection}.cat"],
        observation[f"{collection}.cat"][list(expected_order)],
    )
    # Replay still uses the retained conditional masks after the engine advances.
    logs, entropies = evaluate_actions(policy, output, [decoded.trace])
    torch.testing.assert_close(logs[0], decoded.log_prob, atol=0, rtol=0)
    torch.testing.assert_close(entropies[0], decoded.entropy, atol=0, rtol=0)
    for key, value in before.items():
        np.testing.assert_array_equal(observation[key], value, err_msg=key)
    identity = np.arange(length, dtype=np.int32)
    assert game.selection_constraints(action, identity)["can_submit"][0]
    game.apply_action(action, order=identity)


def test_nonidentity_prefix_keeps_both_penultimate_choices(monkeypatch):
    torch.manual_seed(32)
    policy = GamePolicy(ModelConfig(16, 2, 1)).eval()
    game = playing_game()
    observation = game.observe()

    def prefer_second_slot(rows, query):
        shape = (*rows.shape[:-2], rows.shape[-2] + 1)
        logits = -torch.arange(shape[-1], device=query.device, dtype=query.dtype)
        logits[1] = 1
        return logits.expand(shape)

    monkeypatch.setattr(policy, "selection_logits", prefer_second_slot)
    output = forced_output(policy, observation, 16)
    decoded = decode_action(policy, output, game, observation, stochastic=False)
    assert decoded.trace.command.order == (1, 0, 2, 3, 4, 5, 6, 7)
    penultimate = decoded.trace.choices[-3]
    assert penultimate.prefix == (1, 0, 2, 3, 4, 5)
    assert penultimate.mask[6:8].all()
    logs, entropy = evaluate_actions(policy, output, [decoded.trace])
    torch.testing.assert_close(logs[0], decoded.log_prob)
    torch.testing.assert_close(entropy[0], decoded.entropy)
    decoded.trace.command.apply(game)


def test_joint_likelihood_replay_matches_after_variable_length_minibatch_padding():
    torch.manual_seed(99)
    policy = GamePolicy(ModelConfig(16, 2, 1)).eval()
    games = [playing_game(), playing_game(engine.Deck.Painted), engine.new(3)]
    observations = [game.observe() for game in games]
    decoded = []
    for game, observation in zip(games, observations):
        output = policy([observation])
        decoded.append(decode_action(policy, output, game, observation))
    output = policy(observations)
    logs, entropy = evaluate_actions(
        policy, output, [action.trace for action in decoded]
    )
    torch.testing.assert_close(
        logs, torch.stack([action.log_prob for action in decoded]), atol=2e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        entropy,
        torch.stack([action.entropy for action in decoded]),
        atol=2e-5,
        rtol=1e-5,
    )
    loss = -(logs.mean() + entropy.mean() * 0.01)
    loss.backward()
    assert policy.action_head.weight.grad.abs().sum() > 0


def test_source_choice_conditions_later_scores_and_preserves_source_identity():
    policy = GamePolicy(ModelConfig(16, 2, 1))
    game = engine.new(0, deck=engine.Deck.Magic)
    observation = game.observe()
    output = forced_output(policy, observation, 11)
    decoded = decode_action(policy, output, game, observation)
    assert decoded.trace.command.source in (0, 1)
    assert decoded.trace.source_known
    assert decoded.trace.choices[1].collection == "consumables"
    decoded.trace.command.apply(game)
    assert len(game.observe()["consumables.present"]) == 1
    rows = output.objects(0, "consumables")
    query = policy.query(output, 0, 9)
    # Two distinct inventory rows produce different conditional query states.
    assert not torch.allclose(
        policy.history(rows[0], query), policy.history(rows[1], query)
    )


class MandatoryTarget:
    """Public constraint-provider fixture requiring the last hand slot."""

    def __init__(self, game):
        self.game = game

    def action_constraints(self, action, source=None):
        return self.game.action_constraints(action, source=source)

    def selection_constraints(self, action, prefix, source=None):
        result = self.game.selection_constraints(action, prefix, source=source)
        result["required_targets"][-1] = True
        result["can_submit"][0] &= 7 in prefix
        if 7 not in prefix and len(prefix) == 4:
            result["target_mask"][:] = False
            result["target_mask"][7] = True
        return result


def test_mandatory_target_cannot_be_skipped_by_stop_or_maximum_count():
    policy = GamePolicy(ModelConfig(16, 2, 1))
    game = playing_game()
    observation = game.observe()
    for seed in range(10):
        torch.manual_seed(seed)
        output = forced_output(policy, observation, 2)
        decoded = decode_action(policy, output, MandatoryTarget(game), observation)
        assert 7 in decoded.trace.command.targets
        assert len(decoded.trace.command.targets) <= 5
        logs, _ = evaluate_actions(policy, output, [decoded.trace])
        torch.testing.assert_close(logs[0], decoded.log_prob)


def test_ordered_consumable_preserves_sampled_direction_and_replays_prefixes():
    # This fixture provides an authoritative directed pair over a real hand;
    # command field construction must preserve direction rather than sorting.
    class DirectedPair:
        def action_constraints(self, action, source=None):
            return {
                "source_mask": np.array([True]),
                "source_known": np.array([True]),
                "permutation_collection": np.array([0]),
                "target_collection": np.array([1]),
                "can_submit": np.array([False]),
            }

        def selection_constraints(self, action, prefix, source=None):
            mask = np.zeros(8, dtype=np.bool_)
            if len(prefix) < 2:
                mask[5 if not len(prefix) else 1] = True
            return {
                "target_mask": mask,
                "can_submit": np.array([len(prefix) == 2]),
                "ordered": np.array([True]),
            }

    policy = GamePolicy(ModelConfig(16, 2, 1))
    game = playing_game(engine.Deck.Magic)
    obs = game.observe()
    # The directed-source fixture supplies just slot zero.
    for suffix in ("cat", "num", "flags", "present", "visible"):
        obs[f"consumables.{suffix}"] = obs[f"consumables.{suffix}"][:1].copy()
    obs["action_kinds"][9] = True
    output = forced_output(policy, obs, 9)
    decoded = decode_action(policy, output, DirectedPair(), obs)
    assert decoded.trace.command.targets == (5, 1)
    assert [choice.prefix for choice in decoded.trace.choices[2:]] == [(), (5,), (5, 1)]
    logs, entropy = evaluate_actions(policy, output, [decoded.trace])
    scalar_logs, scalar_entropy = scalar_evaluate_actions(
        policy, output, [decoded.trace]
    )
    torch.testing.assert_close(logs, scalar_logs, atol=3e-6, rtol=3e-6)
    torch.testing.assert_close(entropy, scalar_entropy, atol=3e-6, rtol=3e-6)
    torch.testing.assert_close(logs[0], decoded.log_prob)


def scalar_evaluate_actions(model, output, traces):
    """Independent test oracle preserving the original per-trace replay order."""
    logs, entropies = [], []
    for game_index, trace in enumerate(traces):
        query = model.query(output, game_index, trace.command.kind)
        trace_logs, trace_entropies = [], []
        for choice in trace.choices:
            if choice.stage == "kind":
                logits = output.action_logits[game_index]
            else:
                rows = output.objects(game_index, choice.collection)
                if choice.stage == "source":
                    known = torch.as_tensor(
                        choice.source_known.copy(), device=query.device
                    )
                    logits = model.source_logits(rows, query, known)
                else:
                    logits = model.selection_logits(rows, query)
            mask = torch.as_tensor(
                choice.mask.copy(), dtype=torch.bool, device=logits.device
            )
            distribution = Categorical(logits=logits.masked_fill(~mask, float("-inf")))
            selected = torch.tensor(choice.selected, device=query.device)
            trace_logs.append(distribution.log_prob(selected))
            trace_entropies.append(distribution.entropy())
            if choice.stage != "kind" and choice.selected < len(rows):
                query = model.history(rows[choice.selected], query)
        logs.append(torch.stack(trace_logs).sum())
        entropies.append(torch.stack(trace_entropies).sum())
    return torch.stack(logs), torch.stack(entropies)


def test_evaluate_actions_matches_scalar_reference_values_and_gradients():
    torch.manual_seed(812)
    policy = GamePolicy(ModelConfig(16, 2, 1)).eval()
    games = [playing_game(), playing_game(engine.Deck.Painted), engine.new(3)]
    observations = [game.observe() for game in games]
    traces = []
    for game, observation in zip(games, observations):
        single_output = policy([observation])
        traces.append(decode_action(policy, single_output, game, observation).trace)
    output = policy(observations)
    mask_copies = [[choice.mask.copy() for choice in trace.choices] for trace in traces]

    actual = evaluate_actions(policy, output, traces)
    expected = scalar_evaluate_actions(policy, output, traces)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-6)
    actual_loss = actual[0].sum() + actual[1].sum() * 0.13
    expected_loss = expected[0].sum() + expected[1].sum() * 0.13
    parameters = tuple(policy.parameters())
    actual_grads = torch.autograd.grad(
        actual_loss, parameters, allow_unused=True, retain_graph=True
    )
    expected_grads = torch.autograd.grad(expected_loss, parameters, allow_unused=True)
    for parameter, got, want in zip(parameters, actual_grads, expected_grads):
        assert (got is None) == (want is None), parameter.shape
        if got is not None:
            torch.testing.assert_close(got, want, atol=3e-6, rtol=3e-5)
    for trace, before in zip(traces, mask_copies):
        for choice, mask in zip(trace.choices, before):
            np.testing.assert_array_equal(choice.mask, mask)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="MPS unavailable"
            ),
        ),
    ],
)
@pytest.mark.parametrize("batch_size", [1, 3])
def test_batched_replay_scalar_reference_on_device(device, batch_size):
    torch.manual_seed(991)
    policy = GamePolicy(ModelConfig(16, 2, 1)).to(device).eval()
    games = [
        playing_game(engine.Deck.Red),
        playing_game(engine.Deck.Painted),
        engine.new(3),
    ][:batch_size]
    observations = [game.observe() for game in games]
    traces = []
    for game, observation in zip(games, observations):
        with torch.no_grad():
            solo_output = policy([observation])
            traces.append(decode_action(policy, solo_output, game, observation).trace)
    output = policy(observations)
    actual = evaluate_actions(policy, output, traces)
    expected = scalar_evaluate_actions(policy, output, traces)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=3e-6, rtol=3e-6)
    actual_grads = torch.autograd.grad(
        actual[0].sum() + actual[1].sum() * 0.1,
        tuple(policy.parameters()),
        retain_graph=True,
        allow_unused=True,
    )
    expected_grads = torch.autograd.grad(
        expected[0].sum() + expected[1].sum() * 0.1,
        tuple(policy.parameters()),
        allow_unused=True,
    )
    for got, want in zip(actual_grads, expected_grads):
        assert (got is None) == (want is None)
        if got is not None:
            torch.testing.assert_close(got, want, atol=5e-6, rtol=5e-5)


def test_specialist_ppo_update_matches_scalar_replay(monkeypatch):
    from simulation import ppo

    torch.manual_seed(182)
    initial = GamePolicy(ModelConfig(16, 2, 1)).eval()
    games = [playing_game(), playing_game(engine.Deck.Painted)]
    observations = [game.observe() for game in games]
    transitions = []
    for index, (game, observation) in enumerate(zip(games, observations)):
        with torch.no_grad():
            decoded = decode_action(initial, initial([observation]), game, observation)
            value = float(initial([observation]).value[0])
        transitions.append(
            Transition(
                observation,
                observation,
                decoded.trace,
                float(decoded.log_prob),
                value,
                (-0.4 if index == 0 else 0.7),
                True,
                False,
                False,
                None,
                None,
                None,
            )
        )
    episode = Episode(tuple(transitions), 0.2, "horizon", 2)
    reference = GamePolicy(ModelConfig(16, 2, 1))
    reference.load_state_dict(initial.state_dict())
    batched = GamePolicy(ModelConfig(16, 2, 1))
    batched.load_state_dict(initial.state_dict())
    scalar_optimizer = torch.optim.Adam(reference.parameters(), lr=2e-4)
    batch_optimizer = torch.optim.Adam(batched.parameters(), lr=2e-4)
    config = TrainingConfig(
        ppo_epochs=1,
        minibatch_size=2,
        entropy_coefficient=0.017,
        model=ModelConfig(16, 2, 1),
    )
    monkeypatch.setattr(ppo, "evaluate_actions", scalar_evaluate_actions)
    torch.manual_seed(777)
    targets = ppo.compute_gae([episode], config.gamma, config.gae_lambda)
    orders = [torch.randperm(len(targets[0])) for _ in range(config.ppo_epochs)]
    scalar_metrics = ppo.update_specialist(reference, scalar_optimizer, *targets, config, orders)
    monkeypatch.undo()
    torch.manual_seed(777)
    orders = [torch.randperm(len(targets[0])) for _ in range(config.ppo_epochs)]
    batch_metrics = ppo.update_specialist(batched, batch_optimizer, *targets, config, orders)
    for key in ("policy_loss", "value_loss", "entropy"):
        assert getattr(batch_metrics, key) == pytest.approx(
            getattr(scalar_metrics, key), abs=3e-6, rel=3e-5
        )
    assert batch_metrics.update_count == scalar_metrics.update_count == 1
    for (name, expected), (_, actual) in zip(
        reference.state_dict().items(), batched.state_dict().items()
    ):
        torch.testing.assert_close(actual, expected, atol=5e-6, rtol=5e-5, msg=name)


def test_empty_collection_stop_only_synthetic_trace_matches_scalar():
    torch.manual_seed(440)
    policy = GamePolicy(ModelConfig(16, 2, 1)).eval()
    obs = engine.new(0).observe()
    output = policy([obs])
    kind_mask = np.zeros(18, dtype=np.bool_)
    kind_mask[15] = True
    trace = ActionTrace(
        Command(15, order=()),
        (
            Choice("kind", "", 15, kind_mask),
            Choice("selection", "jokers", 0, np.array([True]), ()),
        ),
        True,
    )
    actual = evaluate_actions(policy, output, [trace])
    expected = scalar_evaluate_actions(policy, output, [trace])
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=3e-6, rtol=3e-6)
    torch.autograd.grad(
        actual[0].sum() + actual[1].sum(), tuple(policy.parameters()), allow_unused=True
    )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="MPS unavailable"
            ),
        ),
    ],
)
def test_replay_mixed_local_stop_indices_and_empty_rows_match_gradients(device):
    torch.manual_seed(992)
    policy = GamePolicy(ModelConfig(16, 2, 1)).to(device).eval()
    observations = [
        playing_game().observe(),
        playing_game(engine.Deck.Painted).observe(),
        engine.new(0).observe(),
    ]
    traces = []
    for length, kind, order in [
        (8, 2, (7,)),
        (10, 16, tuple(range(9, -1, -1))),
        (0, 16, ()),
    ]:
        kind_mask = np.zeros(18, dtype=np.bool_)
        kind_mask[kind] = True
        choices = [Choice("kind", "", kind, kind_mask)]
        for depth, selected in enumerate(order):
            mask = np.ones(length + 1, dtype=np.bool_)
            mask[list(order[:depth])] = False
            mask[-1] = False
            choices.append(Choice("selection", "hand", selected, mask, order[:depth]))
        mask = np.zeros(length + 1, dtype=np.bool_)
        mask[-1] = True
        if kind == 2:
            mask[0] = True  # STOP competes with another valid card choice.
        choices.append(Choice("selection", "hand", length, mask, order))
        command = (
            Command(kind, targets=order) if kind == 2 else Command(kind, order=order)
        )
        traces.append(ActionTrace(command, tuple(choices), True))
    output = policy(observations)
    actual = evaluate_actions(policy, output, traces)
    expected = scalar_evaluate_actions(policy, output, traces)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=3e-6, rtol=3e-6)
    parameters = tuple(policy.parameters())
    actual_grads = torch.autograd.grad(
        actual[0].sum() + actual[1].sum() * 0.1,
        parameters,
        retain_graph=True,
        allow_unused=True,
    )
    expected_grads = torch.autograd.grad(
        expected[0].sum() + expected[1].sum() * 0.1, parameters, allow_unused=True
    )
    for got, want in zip(actual_grads, expected_grads):
        assert (got is None) == (want is None)
        if got is not None:
            torch.testing.assert_close(got, want, atol=5e-6, rtol=5e-5)


def test_replay_preserves_uncertain_source_flags_and_forced_masks():
    torch.manual_seed(993)
    policy = GamePolicy(ModelConfig(16, 2, 1)).eval()
    observation = engine.new(0, deck=engine.Deck.Magic).observe()
    traces = []
    for mask in [np.array([True, True]), np.array([True, False])]:
        kind_mask = np.zeros(18, dtype=np.bool_)
        kind_mask[11] = True
        known = np.array([False, True])
        mask.setflags(write=False)
        known.setflags(write=False)
        traces.append(
            ActionTrace(
                Command(11, source=0),
                (
                    Choice("kind", "", 11, kind_mask),
                    Choice("source", "consumables", 0, mask, source_known=known),
                ),
                False,
            )
        )
    output = policy([observation, observation])
    actual = evaluate_actions(policy, output, traces)
    expected = scalar_evaluate_actions(policy, output, traces)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want)
    assert actual[0][1] == 0 and actual[1][1] == 0
    left = torch.autograd.grad(
        actual[0].sum(), policy.source_known.weight, retain_graph=True
    )[0]
    right = torch.autograd.grad(expected[0].sum(), policy.source_known.weight)[0]
    torch.testing.assert_close(left, right)
    assert left.abs().sum() > 0
    for trace in traces:
        np.testing.assert_array_equal(trace.choices[1].source_known, [False, True])
        assert not trace.choices[1].mask.flags.writeable


@pytest.mark.parametrize(
    "mask, selected",
    [
        (np.zeros(9, dtype=np.bool_), 0),
        (np.ones(8, dtype=np.bool_), 0),
        (np.ones(9, dtype=np.bool_), 9),
        (np.array([False] + [True] * 8), 0),
    ],
)
def test_replay_rejects_invalid_saved_masks(mask, selected):
    policy = GamePolicy(ModelConfig(16, 2, 1)).eval()
    observation = playing_game().observe()
    kind_mask = np.zeros(18, dtype=np.bool_)
    kind_mask[2] = True
    trace = ActionTrace(
        Command(2, targets=(0,)),
        (
            Choice("kind", "", 2, kind_mask),
            Choice("selection", "hand", selected, mask),
        ),
        True,
    )
    with pytest.raises(ValueError, match="mask|distribution"):
        evaluate_actions(policy, policy([observation]), [trace])


def test_replay_rejects_empty_or_mismatched_batch():
    policy = GamePolicy(ModelConfig(16, 2, 1)).eval()
    observation = engine.new(0).observe()
    output = policy([observation])
    with pytest.raises(ValueError, match="nonempty policy batch"):
        evaluate_actions(policy, output, [])
    trace = decode_action(policy, output, engine.new(0), observation).trace
    with pytest.raises(ValueError, match="nonempty policy batch"):
        evaluate_actions(policy, output, [trace, trace])


def test_terminal_state_has_no_distribution_instead_of_nan_probabilities():
    policy = GamePolicy(ModelConfig(16, 2, 1))
    game = playing_game()
    observation = game.observe()
    observation["action_kinds"][:] = False
    with pytest.raises(ValueError, match="empty"):
        decode_action(policy, policy([observation]), game, observation)


@pytest.mark.parametrize(
    "fields",
    [
        {"kind": -1},
        {"kind": 18},
        {"kind": True},
        {"kind": 2, "targets": (0.5,)},
        {"kind": 2, "targets": (True,)},
        {"kind": 2, "targets": (-1,)},
        {"kind": 2, "targets": (2**31,)},
        {"kind": 2, "targets": [0]},
        {"kind": 0, "source": np.int32(0)},
    ],
)
def test_command_transport_does_not_coerce_invalid_indices_or_mutable_payloads(fields):
    from simulation.decoder import Command

    with pytest.raises((TypeError, ValueError)):
        Command(**fields)
