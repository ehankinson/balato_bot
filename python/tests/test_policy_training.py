import itertools
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import paired_fixture

import balatro_engine as engine
from simulation.encoder import (
    TABLES,
    ResourceLimits,
    UnsupportedObservation,
    tensor_observations,
)
from simulation.policy import GamePolicy, ModelConfig
from simulation.ppo import compute_gae, update_specialist
from simulation.reward import transition_reward
from simulation.rollout import Episode
from simulation.training_config import TrainingConfig


@pytest.fixture(scope="module", autouse=True)
def single_threaded():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def observation(hand_size=8):
    game = engine.new(0, deck=engine.Deck.Magic)
    game.apply_action(engine.Action.SelectBlind, source=0)
    result = game.observe()
    for suffix in ("cat", "num", "flags", "present", "visible"):
        key = f"hand.{suffix}"
        result[key] = result[key][np.arange(hand_size) % 8].copy()
    result["run.counts"][2] = result["run.counts"][9] = hand_size
    return result


def with_jokers(obs, count=2):
    obs = deepcopy(obs)
    for suffix, array in {
        "cat": np.array([[103, 1, 0]] * count, dtype=np.int32),
        "num": np.zeros((count, 1), dtype=np.float32),
        "flags": np.zeros((count, 5), dtype=np.bool_),
        "visible": np.ones((count, 9), dtype=np.bool_),
        "present": np.ones(count, dtype=np.bool_),
    }.items():
        obs[f"jokers.{suffix}"] = array
    return obs


def model():
    torch.manual_seed(7)
    return GamePolicy(ModelConfig(width=16, heads=2, depth=1)).eval()


@pytest.mark.parametrize("delay", [0, 1, 20])
def test_undiscounted_terminal_loss_return_is_not_improved_by_delaying(delay):
    config = TrainingConfig()
    before = engine.new(0).observe()
    lost = deepcopy(before)
    lost["run.flags"][0] = True
    neutral_reward = transition_reward(before, before, True, config.rewards)
    loss_reward = transition_reward(before, lost, True, config.rewards)
    assert neutral_reward == 0
    assert loss_reward == -25
    episodes = [
        Episode(
            transitions=tuple(
                SimpleNamespace(
                    reward=reward,
                    old_value=2.0,
                    terminated=index == len(rewards) - 1,
                )
                for index, reward in enumerate(rewards)
            ),
            bootstrap_value=999.0,
            end_reason="loss",
            accepted_commands=len(rewards),
        )
        for rewards in ([loss_reward], [neutral_reward] * delay + [loss_reward])
    ]
    # Lambda=1 gives full returns; default GAE targets also depend on the critic.
    _, returns, _ = compute_gae(episodes, gamma=config.gamma, gae_lambda=1.0)
    torch.testing.assert_close(returns, torch.full((delay + 2,), -25.0))


@pytest.mark.parametrize(
    "end_reason, reward, expected",
    [
        ("loss", -25.0, [-23.55, -25.0]),
        ("win", 25.0, [23.95, 25.0]),
        ("horizon", 0.0, [9.7, 10.0]),
        ("rejection_limit", -0.1, [9.605, 9.9]),
    ],
)
def test_undiscounted_default_preserves_gae_lambda_and_cutoff_bootstrap(
    end_reason, reward, expected
):
    config = TrainingConfig()
    terminal = end_reason in {"loss", "win"}
    episode = Episode(
        transitions=(
            SimpleNamespace(reward=0.0, old_value=2.0, terminated=False),
            SimpleNamespace(reward=reward, old_value=4.0, terminated=terminal),
        ),
        bootstrap_value=10.0,
        end_reason=end_reason,
        accepted_commands=1 if end_reason == "rejection_limit" else 2,
    )
    _, returns, _ = compute_gae(
        [episode], gamma=config.gamma, gae_lambda=config.gae_lambda
    )
    torch.testing.assert_close(returns, torch.tensor(expected))


def test_same_weights_keep_individual_rows_for_five_and_sixteen_cards():
    policy = model()
    output = policy([observation(5), observation(16), engine.new(1).observe()])
    assert output.action_logits.shape == (3, 18)
    assert output.value.shape == (3,)
    assert torch.isfinite(output.value).all()
    for index, size in enumerate([5, 16, 0]):
        rows = output.objects(index, "hand")
        assert rows.shape == (size, 16)
        assert policy.selection_logits(rows, policy.query(output, index, 2)).shape == (
            size + 1,
        )
    assert output.objects(2, "jokers").shape == (0, 16)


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
@pytest.mark.parametrize("contents", ["initial", "mixed", "joker_values"])
def test_backward_handles_empty_collections_and_optional_joker_values(device, contents):
    initial = engine.new(1).observe()
    observations = [initial]
    if contents != "initial":
        populated = with_jokers(observation(5))
        if contents == "joker_values":
            populated["joker_values.cat"] = np.array([[0, 0, 1]], dtype=np.int32)
            populated["joker_values.num"] = np.array([[1.0]], dtype=np.float32)
            populated["joker_values.flags"] = np.empty((1, 0), dtype=np.bool_)
            populated["joker_values.present"] = np.ones(1, dtype=np.bool_)
            populated["joker_values.visible"] = np.ones((1, 4), dtype=np.bool_)
        observations.insert(0, populated)
    policy = model().to(device).train()
    before = policy.attention[0].self_attn.in_proj_weight.detach().clone()
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    output = policy(observations)
    game = len(observations) - 1
    empty = output.objects(game, "jokers")
    assert empty.shape == (0, policy.config.width)
    stop = policy.selection_logits(empty, policy.query(output, game, 15))
    assert stop.shape == (1,)
    loss = (
        output.value.square().mean()
        + output.action_logits.square().mean()
        + stop.square().sum()
    )
    loss.backward()
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in policy.parameters()
        if parameter.grad is not None
    )
    if contents == "initial":
        assert all(
            parameter.grad is None for parameter in policy.encoders["hand"].parameters()
        )
        assert policy.joker_suit.weight.grad is None
    if contents == "joker_values":
        assert policy.joker_value_encoder.features[0].weight.grad is not None
    optimizer.step()
    assert not torch.equal(before, policy.attention[0].self_attn.in_proj_weight)


def test_padding_and_other_games_do_not_change_valid_outputs():
    policy = model()
    short, long = observation(5), observation(16)
    with torch.no_grad():
        alone = policy([short])
        batched = policy([short, long])
        changed = deepcopy(long)
        changed["run.num"][0] += 20
        isolated = policy([short, changed])
    for result in (batched, isolated):
        torch.testing.assert_close(
            alone.action_logits[0], result.action_logits[0], rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(
            alone.value[0], result.value[0], rtol=1e-5, atol=1e-6
        )
        for name in TABLES:
            torch.testing.assert_close(
                alone.objects(0, name), result.objects(0, name), rtol=1e-5, atol=1e-6
            )


def test_unknown_values_do_not_leak_and_known_zero_is_distinct():
    policy = model()
    hidden = observation()
    hidden["hand.visible"][0, :8] = False
    altered = deepcopy(hidden)
    altered["hand.cat"][0] = 2**31 - 1
    altered["hand.num"][0] = np.nan
    expected, actual = policy([hidden]), policy([altered])
    torch.testing.assert_close(expected.action_logits, actual.action_logits)
    torch.testing.assert_close(expected.objects(0, "hand"), actual.objects(0, "hand"))
    zero = deepcopy(hidden)
    zero["hand.num"][0, 0] = 0
    zero["hand.visible"][0, 5] = True
    assert not torch.allclose(
        expected.objects(0, "hand"), policy([zero]).objects(0, "hand")
    )


def test_catalogue_multiplicity_matters_but_its_order_is_not_draw_order():
    policy = model()
    obs = observation()
    repeated = deepcopy(obs)
    repeated["deck_multiplicity"][0] = 10
    assert not torch.allclose(
        policy([obs]).action_logits, policy([repeated]).action_logits
    )
    reversed_obs = deepcopy(obs)
    for suffix in ("cat", "num", "flags", "present", "visible"):
        key = f"deck_catalogue.{suffix}"
        reversed_obs[key] = np.ascontiguousarray(reversed_obs[key][::-1])
    reversed_obs["deck_multiplicity"] = reversed_obs["deck_multiplicity"][::-1].copy()
    torch.testing.assert_close(
        policy([obs]).action_logits,
        policy([reversed_obs]).action_logits,
        atol=1e-6,
        rtol=1e-5,
    )


def test_hand_selection_depends_on_inventory_and_context_with_gradient_flow():
    policy = model()
    obs = with_jokers(observation())
    output = policy([obs])
    scores = policy.selection_logits(
        output.objects(0, "hand"), policy.query(output, 0, 2)
    )
    scores[0].backward()
    for name in ["hand", "jokers", "consumables", "run"]:
        assert any(
            parameter.grad is not None and parameter.grad.abs().sum() > 0
            for parameter in policy.encoders[name].parameters()
        ), name
    assert policy.attention[0].self_attn.in_proj_weight.grad.abs().sum() > 0
    assert policy.target_query.weight.grad.abs().sum() > 0
    for key in ["jokers.cat", "consumables.cat", "run.num"]:
        changed = deepcopy(obs)
        if changed[key].ndim == 1:
            changed[key][0] += 1
        else:
            changed[key][0, 0] += 1
        actual = policy([changed])
        new_scores = policy.selection_logits(
            actual.objects(0, "hand"), policy.query(actual, 0, 2)
        )
        assert not torch.allclose(scores, new_scores), key


@pytest.mark.parametrize(
    "parent,collection", [(0, "jokers"), (1, "shop_items"), (2, "pack_options")]
)
def test_linked_joker_values_modify_the_correct_parent_before_attention(
    parent, collection
):
    policy = model()
    obs = with_jokers(observation())
    if collection != "jokers":
        for suffix, array in {
            "cat": np.zeros((2, 10), dtype=np.int32),
            "num": np.zeros((2, 5), dtype=np.float32),
            "flags": np.zeros((2, 5), dtype=np.bool_),
            "present": np.ones(2, dtype=np.bool_),
            "visible": np.ones((2, 20), dtype=np.bool_),
        }.items():
            obs[f"{collection}.{suffix}"] = array
    obs.update(
        {
            "joker_values.cat": np.array([[parent, 0, 1]], dtype=np.int32),
            "joker_values.num": np.array([[3.0]], dtype=np.float32),
            "joker_values.flags": np.empty((1, 0), dtype=np.bool_),
            "joker_values.present": np.ones(1, dtype=np.bool_),
            "joker_values.visible": np.ones((1, 4), dtype=np.bool_),
        }
    )
    inputs = []
    handle = policy.attention[0].register_forward_pre_hook(
        lambda _, args: inputs.append(args[0].detach().clone())
    )
    policy([obs])
    other = deepcopy(obs)
    other["joker_values.cat"][0, 1] = 1
    policy([other])
    handle.remove()
    delta = (inputs[0] - inputs[1]).abs().sum(-1)[0]
    offset = 4
    for name in TABLES:
        if name == collection:
            break
        offset += len(obs[f"{name}.present"])
    assert torch.nonzero(delta).flatten().tolist() == [offset, offset + 1]
    broken = deepcopy(obs)
    broken["joker_values.cat"][0, 1] = 2
    with pytest.raises(UnsupportedObservation, match="parent slot"):
        policy([broken])


def test_roles_and_positions_participate_and_poker_counts_are_attached():
    policy = model()
    obs = with_jokers(observation())
    out = policy([obs])
    # Identical owned Joker properties still have different slot representations.
    assert not torch.allclose(out.objects(0, "jokers")[0], out.objects(0, "jokers")[1])
    out.action_logits.sum().backward()
    assert policy.roles.weight.grad.abs().sum() > 0
    assert policy.positions.weight.grad.abs().sum() > 0
    changed = deepcopy(obs)
    changed["poker_hand_counts"][0] += 10
    assert not torch.allclose(out.action_logits, policy([changed]).action_logits)


def test_adapter_keeps_categorical_dtype_and_does_not_retransform_rust_floats():
    obs = observation()
    rows, lengths = tensor_observations([obs])
    assert rows["hand"].cat.dtype == torch.int32
    assert rows["hand"].cat.data_ptr() == obs["hand.cat"].ctypes.data
    np.testing.assert_array_equal(rows["hand"].num.numpy(), obs["hand.num"])
    assert rows["deck_catalogue"].num[0, -1] == pytest.approx(
        np.log1p(obs["deck_multiplicity"][0])
    )
    assert lengths == [
        {name: len(obs[f"{name}.present"]) for name in TABLES}
        | {"run": 1, "blind": 1, "shop": 1, "pack": 1}
    ]


def test_batched_adapter_concatenates_games_in_order():
    first, second = observation(hand_size=8), observation(hand_size=3)
    batched, lengths = tensor_observations([first, second])
    single_first, _ = tensor_observations([first])
    single_second, _ = tensor_observations([second])
    assert lengths[0]["hand"] == 8 and lengths[1]["hand"] == 3
    for name in TABLES:
        for field in ("cat", "num", "flags", "visible", "present"):
            torch.testing.assert_close(
                getattr(batched[name], field),
                torch.cat(
                    [
                        getattr(single_first[name], field),
                        getattr(single_second[name], field),
                    ]
                ),
            )
    for name in ("run", "blind", "shop", "pack"):
        assert batched[name].cat.shape[0] == 2
        torch.testing.assert_close(batched["run"].num[1], single_second["run"].num[0])


@pytest.mark.parametrize(
    "limits,obs",
    [
        (ResourceLimits(max_collection_rows=60), observation(61)),
        (ResourceLimits(max_tokens=10), observation()),
        (ResourceLimits(max_batch_attention_cells=1), observation()),
    ],
)
def test_resource_limits_report_unsupported_without_truncation(limits, obs):
    policy = GamePolicy(ModelConfig(16, 2, 1), limits)
    with pytest.raises(UnsupportedObservation):
        policy([obs])


def test_bad_schema_and_visible_values_fail_explicitly():
    policy = model()
    obs = observation()
    obs["schema_version"][0] = 2
    with pytest.raises(UnsupportedObservation, match="schema"):
        policy([obs])
    obs = observation()
    obs["hand.cat"][0, 0] = 100
    with pytest.raises(UnsupportedObservation, match="categorical"):
        policy([obs])
    obs = observation()
    obs["hand.num"][0, 0] = np.inf
    with pytest.raises(UnsupportedObservation, match="non-finite"):
        policy([obs])


@pytest.mark.parametrize(
    "key,dtype",
    [
        ("run.cat", np.float32),
        ("blind.counts", np.int32),
        ("hand.num", np.float64),
    ],
)
def test_adapter_rejects_schema_dtype_mismatches_instead_of_coercing(key, dtype):
    obs = observation()
    obs[key] = obs[key].astype(dtype)
    with pytest.raises(UnsupportedObservation, match=key):
        model()([obs])


def test_joker_tooltip_values_remain_associated_with_their_feature_keys():
    policy = model()
    obs = with_jokers(observation(), count=1)
    obs.update(
        {
            "joker_values.cat": np.array([[0, 0, 1], [0, 0, 2]], dtype=np.int32),
            "joker_values.num": np.array([[1.0], [4.0]], dtype=np.float32),
            "joker_values.flags": np.empty((2, 0), dtype=np.bool_),
            "joker_values.present": np.ones(2, dtype=np.bool_),
            "joker_values.visible": np.ones((2, 4), dtype=np.bool_),
        }
    )
    swapped = deepcopy(obs)
    swapped["joker_values.num"] = swapped["joker_values.num"][::-1].copy()
    assert not torch.allclose(
        policy([obs]).objects(0, "jokers"), policy([swapped]).objects(0, "jokers")
    )


def padded_tokens(observations):
    from simulation.encoder import CONTEXT

    peak = {
        name: max(len(o[f"{name}.present"]) for o in observations) for name in TABLES
    }
    return len(CONTEXT) + sum(peak.values())


def test_chunk_bounds_cover_the_batch_and_each_chunk_fits_the_limits():
    observations = [observation(hand_size=size) for size in (1, 8, 2, 8, 3, 6, 8, 4)]
    cells = padded_tokens(observations) ** 2 * 3
    policy = GamePolicy(
        ModelConfig(16, 2, 1), ResourceLimits(max_batch_attention_cells=cells)
    ).eval()
    bounds = policy.chunk_bounds(observations)
    assert len(bounds) > 1
    assert bounds[0][0] == 0 and bounds[-1][1] == len(observations)
    assert all(a[1] == b[0] for a, b in itertools.pairwise(bounds))
    for start, stop in bounds:
        chunk = observations[start:stop]
        assert len(chunk) * padded_tokens(chunk) ** 2 <= cells
        policy.prepare(chunk)
    with pytest.raises(UnsupportedObservation):
        policy.prepare(observations)


def test_chunk_bounds_leave_a_single_oversized_observation_for_prepare_to_reject():
    observations = [observation(hand_size=8), observation(hand_size=8)]
    policy = GamePolicy(
        ModelConfig(16, 2, 1), ResourceLimits(max_batch_attention_cells=1)
    ).eval()
    assert policy.chunk_bounds(observations) == [(0, 1), (1, 2)]
    with pytest.raises(UnsupportedObservation):
        policy.prepare(observations[:1])


@pytest.mark.parametrize("cached", [False, True])
def test_chunked_ppo_update_matches_the_unchunked_update(cached):
    from simulation.rollout import collect_runs

    base = model()
    episodes = collect_runs(
        paired_fixture(base),
        [0, 1, 2, 3],
        [engine.Deck.Red, engine.Deck.Magic, engine.Deck.Painted, engine.Deck.Red],
        [engine.Stake.White] * 4,
        horizon=6,
        batch_size=2,
    )
    observations = [t.observation for e in episodes for t in e.transitions]
    cells = padded_tokens(observations) ** 2 * 3
    config = TrainingConfig(
        ppo_epochs=2,
        minibatch_size=len(observations),
        learning_rate=0.1,
        cache_ppo_inputs=cached,
    )

    def update(limits):
        policy = deepcopy(base)
        policy.limits = limits
        # SGD keeps float noise in near-zero gradients from being amplified by Adam.
        optimizer = torch.optim.SGD(policy.parameters(), lr=config.learning_rate)
        torch.manual_seed(11)
        data = compute_gae(episodes, config.gamma, config.gae_lambda)
        orders = [torch.randperm(len(data[0])) for _ in range(config.ppo_epochs)]
        metrics = update_specialist(policy, optimizer, *data, config, orders)
        return policy, metrics

    unchunked, expected = update(ResourceLimits())
    chunked, actual = update(ResourceLimits(max_batch_attention_cells=cells))
    assert len(unchunked.chunk_bounds(observations)) == 1
    assert len(chunked.chunk_bounds(observations)) > 1
    assert actual.update_count == expected.update_count
    assert actual.policy_loss == pytest.approx(expected.policy_loss, abs=1e-5)
    assert actual.value_loss == pytest.approx(expected.value_loss, abs=1e-5)
    assert actual.entropy == pytest.approx(expected.entropy, abs=1e-5)
    for left, right in zip(unchunked.parameters(), chunked.parameters(), strict=True):
        torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-4)


def test_shuffled_inputs_rebase_joker_links_and_preserve_gradients():
    torch.manual_seed(91)
    policy = GamePolicy(ModelConfig(16, 2, 1, use_hand_head=True))
    reference = deepcopy(policy)
    first = with_jokers(observation(5))
    first.update(
        {
            "joker_values.cat": np.array([[0, 1, 8], [0, 0, 9]], dtype=np.int32),
            "joker_values.num": np.array([[3.0], [2.0]], dtype=np.float32),
            "joker_values.flags": np.empty((2, 0), dtype=np.bool_),
            "joker_values.present": np.ones(2, dtype=np.bool_),
            "joker_values.visible": np.ones((2, 4), dtype=np.bool_),
        }
    )
    observations = [first, engine.new(12).observe(), with_jokers(observation(8), 1)]
    inputs = policy.prepare_inputs(observations)
    for order in ([2, 0, 1, 0], [1], [1, 0]):
        expected = reference([observations[i] for i in order])
        batch = inputs.batch(policy.limits, torch.tensor(order))
        actual = policy.forward_batch(batch)
        assert actual.lengths == expected.lengths
        for field in ("rows", "hand_counts", "action_logits", "value"):
            torch.testing.assert_close(
                getattr(actual, field), getattr(expected, field), rtol=0, atol=0
            )
        for result in (expected, actual):
            (result.value.sum() + result.action_logits.square().mean()).backward()
    for a, b in zip(policy.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)


def test_cached_ppo_matches_two_single_epochs_with_partial_minibatches(monkeypatch):
    from simulation.rollout import collect_runs

    base = model()
    episodes = collect_runs(
        paired_fixture(base),
        [3, 7, 19],
        [engine.Deck.Red] * 3,
        [engine.Stake.White] * 3,
        horizon=5,
        batch_size=3,
        stochastic=False,
    )
    config = TrainingConfig(ppo_epochs=2, minibatch_size=4, cache_ppo_inputs=True)
    data = compute_gae(episodes, config.gamma, config.gae_lambda)
    orders = [torch.randperm(len(data[0])) for _ in range(2)]
    reference = deepcopy(base)
    cached = torch.optim.Adam(base.parameters(), lr=1e-4)
    direct = torch.optim.Adam(reference.parameters(), lr=1e-4)
    prepared = []
    prepare_inputs = base.prepare_inputs

    def record_preparation(observations):
        prepared.append(len(observations))
        return prepare_inputs(observations)

    monkeypatch.setattr(base, "prepare_inputs", record_preparation)
    actual = update_specialist(base, cached, *data, config, orders)
    assert prepared == [len(data[0])]
    expected = [
        update_specialist(reference, direct, *data, config, [order]) for order in orders
    ]
    assert actual.update_count == sum(m.update_count for m in expected)
    for field in ("policy_loss", "value_loss", "entropy"):
        assert getattr(actual, field) == pytest.approx(
            sum(getattr(m, field) for m in expected) / 2
        )
    torch.testing.assert_close(
        base.state_dict(), reference.state_dict(), rtol=0, atol=0
    )
    torch.testing.assert_close(cached.state_dict(), direct.state_dict(), rtol=0, atol=0)


def test_cached_tables_only_pad_selected_games_and_enforce_attention_limit():
    observations = [observation(n) for n in (8, 2, 5)]
    limits = ResourceLimits(max_batch_attention_cells=padded_tokens(observations) ** 2)
    policy = GamePolicy(ModelConfig(16, 2, 1), limits)
    inputs = policy.prepare_inputs(observations)
    single = inputs.batch(limits, torch.tensor([1]))
    assert single.positions["hand"].shape == (1, 2)
    with pytest.raises(UnsupportedObservation, match="padded attention batch"):
        inputs.batch(limits, torch.tensor([0, 1]))


def test_cached_inputs_keep_order_across_blocks_and_validate_tail():
    first = observation(3)
    second = with_jokers(observation(6))
    last = engine.new(25).observe()
    observations = [first] * 1023 + [second, last]
    policy = model()
    inputs = policy.prepare_inputs(observations)
    indices = torch.tensor([1024, 1022, 1023])
    actual = policy.forward_batch(inputs.batch(policy.limits, indices))
    expected = policy([last, first, second])
    assert actual.lengths == expected.lengths
    torch.testing.assert_close(actual.rows, expected.rows, rtol=0, atol=0)
    torch.testing.assert_close(actual.value, expected.value, rtol=0, atol=0)
    last["run.num"] = last["run.num"].astype(np.float64)
    with pytest.raises(UnsupportedObservation, match="run.num"):
        policy.prepare_inputs(observations)


def test_ppo_cache_configuration(monkeypatch):
    assert not TrainingConfig().cache_ppo_inputs
    monkeypatch.setenv("BALATRO_CACHE_PPO_INPUTS", "true")
    assert TrainingConfig.from_env().cache_ppo_inputs
    with pytest.raises(ValueError, match="cache_ppo_inputs"):
        TrainingConfig(cache_ppo_inputs=1)


@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize(
    "tables", [set(), {"hand", "jokers", "shop_items", "blind_offers"}]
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
def test_replay_readout_matches_full_outputs_and_context_gradients(
    depth, tables, device
):
    torch.manual_seed(81)
    policy = GamePolicy(ModelConfig(16, 2, depth, use_hand_head=True)).to(device)
    reference = deepcopy(policy)
    observations = [
        with_jokers(observation(5)),
        observation(8),
        engine.new(12).observe(),
    ]
    batch = policy.prepare(observations).to(device)
    output = policy.forward_batch(batch, output_tables=tables)
    expected = reference(observations)
    assert set(output.rows) == tables | {"run"}
    assert output.lengths == expected.lengths
    torch.testing.assert_close(output.value, expected.value)
    torch.testing.assert_close(output.action_logits, expected.action_logits)
    for name, rows in output.rows.items():
        torch.testing.assert_close(rows, expected.rows[name])
    for result in (output, expected):
        loss = result.value.square().mean() + result.action_logits.square().mean()
        for name in sorted(tables):
            loss = loss + result.rows[name][..., 0].sum() / 100
        loss.backward()
    # Even unrequested deck rows must influence the retained queries.
    assert policy.encoders["deck_catalogue"].features[0].weight.grad.abs().sum() > 0
    for a, b in zip(policy.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, atol=2e-6, rtol=1e-4)


def test_replay_attention_keeps_games_independent_and_ignores_padded_keys():
    torch.manual_seed(183)
    policy = GamePolicy(ModelConfig(width=32, heads=4, depth=3))
    short, long = observation(3), observation(8)
    expected = policy([short])
    batch = policy.prepare([long, short])
    # Make the masked slots point at real cards belonging to the other game.
    # They must stay invisible to every layer, including the final readout.
    batch.positions["hand"][1, 3:] = batch.positions["hand"][0, 3:]
    actual = policy.forward_batch(batch, output_tables={"hand"})
    torch.testing.assert_close(actual.value[1], expected.value[0])
    torch.testing.assert_close(actual.action_logits[1], expected.action_logits[0])
    torch.testing.assert_close(actual.rows["hand"][1, :3], expected.rows["hand"][0])
