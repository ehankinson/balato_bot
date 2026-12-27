"""Conditional PyTorch distributions, with Rust masks saved for exact replay."""

from dataclasses import asdict, dataclass, replace
from functools import partial

import numpy as np
import torch
from torch.distributions import Categorical

import balatro_engine as engine
from simulation.policy_actions import action_kind_mask, exclude_identity_completion

ACTION_NAMES = (
    "SelectBlind",
    "SkipBlind",
    "PlayCards",
    "DiscardCards",
    "BuyShopItem",
    "BuyVoucher",
    "RerollShop",
    "BuyPack",
    "SelectPackOption",
    "UseConsumable",
    "SellJoker",
    "SellConsumable",
    "LeaveShop",
    "SkipPack",
    "UsePackConsumable",
    "ReorderJokers",
    "ReorderHand",
    "RerollBoss",
)
ACTIONS = tuple(getattr(engine.Action, name) for name in ACTION_NAMES)
SOURCE_COLLECTIONS = {
    0: "blind_offers",
    1: "blind_offers",
    4: "shop_items",
    5: "shop_vouchers",
    7: "shop_packs",
    8: "pack_options",
    9: "consumables",
    10: "jokers",
    11: "consumables",
    14: "pack_options",
}


@dataclass(frozen=True)
class Command:
    kind: int
    source: int | None = None
    targets: tuple[int, ...] | None = None
    order: tuple[int, ...] | None = None

    def __post_init__(self):
        if type(self.kind) is not int:
            raise TypeError("command kind must be a Python integer")
        if not 0 <= self.kind < len(ACTIONS):
            raise ValueError("unknown command kind")
        if self.targets is not None and self.order is not None:
            raise ValueError("command cannot contain both targets and order")
        fields = [] if self.source is None else [self.source]
        for indices in (self.targets, self.order):
            if indices is not None:
                if not isinstance(indices, tuple):
                    raise TypeError(
                        "command selections must be immutable integer tuples"
                    )
                fields.extend(indices)
        if any(type(index) is not int for index in fields):
            raise TypeError("command indices must be Python integers")
        if any(not 0 <= index <= 2**31 - 1 for index in fields):
            raise ValueError("command indices must fit nonnegative int32")

    def apply(self, game):
        fields = {}
        if self.source is not None:
            fields["source"] = self.source
        if self.targets is not None:
            fields["targets"] = np.array(self.targets, dtype=np.int32)
        if self.order is not None:
            fields["order"] = np.array(self.order, dtype=np.int32)
        return game.apply_action(ACTIONS[self.kind], **fields)


@dataclass(frozen=True)
class Choice:
    stage: str
    collection: str
    selected: int
    mask: np.ndarray
    prefix: tuple[int, ...] = ()
    source_known: np.ndarray | None = None
    candidates: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class ActionTrace:
    command: Command
    choices: tuple[Choice, ...]
    source_known: bool
    blind_advice: tuple[float, ...] | None = None

    def to_state(self):
        """Tensor/primitive payload suitable for weights-only checkpoint loading."""
        return {
            "command": asdict(self.command),
            "source_known": self.source_known,
            "blind_advice": self.blind_advice,
            "choices": [
                {
                    "stage": c.stage,
                    "collection": c.collection,
                    "selected": c.selected,
                    "mask": torch.from_numpy(c.mask.copy()),
                    "prefix": c.prefix,
                    "candidates": c.candidates,
                    "source_known": None
                    if c.source_known is None
                    else torch.from_numpy(c.source_known.copy()),
                }
                for c in self.choices
            ],
        }

    @classmethod
    def from_state(cls, state):
        command = state["command"]
        return cls(
            Command(
                command["kind"],
                command["source"],
                None if command["targets"] is None else tuple(command["targets"]),
                None if command["order"] is None else tuple(command["order"]),
            ),
            tuple(
                Choice(
                    c["stage"],
                    c["collection"],
                    c["selected"],
                    _snapshot(c["mask"].numpy()),
                    tuple(c["prefix"]),
                    None
                    if c["source_known"] is None
                    else _snapshot(c["source_known"].numpy()),
                    tuple(tuple(t) for t in c.get("candidates", ())),
                )
                for c in state["choices"]
            ),
            state["source_known"],
            state["blind_advice"],
        )


@dataclass
class DecodedAction:
    trace: ActionTrace
    log_prob: torch.Tensor
    entropy: torch.Tensor


def _snapshot(array):
    array = np.array(array, dtype=np.bool_, copy=True)
    array.setflags(write=False)
    return array


def _distribution(logits, mask):
    mask = torch.tensor(mask, dtype=torch.bool, device=logits.device)
    if mask.shape != logits.shape or not mask.any():
        raise ValueError("empty or mismatched conditional action distribution")
    return Categorical(logits=logits.masked_fill(~mask, float("-inf")))


def decode_action(
    model, output, game, observation, stochastic=True, game_index=0, *, select=None
):
    choices, log_probs, entropies = [], [], []

    def choose(stage, collection, logits, mask, prefix=(), known=None):
        distribution = _distribution(logits, mask)
        selected = int(
            select(distribution.probs, mask)
            if select is not None
            else distribution.sample() if stochastic else distribution.logits.argmax()
        )
        token = torch.tensor(selected, device=logits.device)
        log_probs.append(distribution.log_prob(token))
        entropies.append(distribution.entropy())
        choices.append(
            Choice(
                stage,
                collection,
                selected,
                _snapshot(mask),
                tuple(prefix),
                _snapshot(known) if known is not None else None,
            )
        )
        return selected

    kind = choose(
        "kind", "", output.action_logits[game_index], action_kind_mask(observation)
    )
    if kind == 2 and model.hand_head is not None:
        from simulation.hand_ranking import legal_hand_targets

        candidates = legal_hand_targets(game)
        prediction = model.hand_head(output, [candidates], slots=[game_index])[0]
        prediction.check_finite()
        selected = choose(
            "hand", "hand", prediction.logits, np.ones(len(candidates), dtype=bool)
        )
        choices[-1] = replace(choices[-1], candidates=candidates)
        command = Command(2, targets=candidates[selected])
        return DecodedAction(
            ActionTrace(command, tuple(choices), True),
            torch.stack(log_probs).sum(),
            torch.stack(entropies).sum(),
        )
    query = model.query(output, game_index, kind)
    action = ACTIONS[kind]
    constraint = game.action_constraints(action)
    source, source_known = None, True
    if kind in SOURCE_COLLECTIONS:
        collection = SOURCE_COLLECTIONS[kind]
        rows = output.objects(game_index, collection)
        known = torch.tensor(constraint["source_known"], device=query.device)
        source = choose(
            "source",
            collection,
            model.source_logits(rows, query, known),
            constraint["source_mask"],
            known=constraint["source_known"],
        )
        source_known = bool(constraint["source_known"][source])
        query = model.history(rows[source], query)
        constraint = game.action_constraints(action, source=source)
    permutation = int(constraint["permutation_collection"][0])
    targets = int(constraint["target_collection"][0])
    if permutation or targets:
        collection = "jokers" if permutation == 2 else "hand"
        rows = output.objects(game_index, collection)
        prefix = []
        # Rust permits at most one occurrence of each index. STOP is allowed only
        # when its conditional can_submit says the completed command is valid.
        for _ in range(len(rows) + 1):
            constraint = game.selection_constraints(
                action, np.array(prefix, dtype=np.int32), source=source
            )
            mask = np.concatenate((constraint["target_mask"], constraint["can_submit"]))
            if permutation:
                exclude_identity_completion(mask, prefix, len(rows))
            selected = choose(
                "selection",
                collection,
                model.selection_logits(rows, query),
                mask,
                prefix,
            )
            if selected == len(rows):
                break
            prefix.append(selected)
            query = model.history(rows[selected], query)
        else:
            raise RuntimeError("Rust constraints did not allow a completed selection")
        if permutation:
            command = Command(kind, source, order=tuple(prefix))
        else:
            # Keep the sampled sequence in the trace. The engine receives set
            # selections in current slot order; directed consumables keep order.
            selected = prefix if constraint["ordered"][0] else sorted(prefix)
            command = Command(kind, source, targets=tuple(selected))
    else:
        if not constraint["can_submit"][0]:
            raise RuntimeError("feasible action has no submittable command")
        command = Command(kind, source)
    return DecodedAction(
        ActionTrace(command, tuple(choices), source_known),
        torch.stack(log_probs).sum(),
        torch.stack(entropies).sum(),
    )


def _replay_distribution(logits, choices, lengths):
    """Pad saved masks, relocating each selection's local STOP to the last column."""
    mask = np.zeros(tuple(logits.shape), dtype=np.bool_)
    selected = []
    for index, (choice, length) in enumerate(zip(choices, lengths)):
        selection = choice.stage == "selection"
        expected = length + int(selection)
        if choice.mask.shape != (expected,) or not choice.mask.any():
            raise ValueError("empty or mismatched conditional action distribution")
        if not 0 <= choice.selected < expected or not choice.mask[choice.selected]:
            raise ValueError("recorded choice is outside its saved action mask")
        mask[index, :length] = choice.mask[:length]
        if selection:
            mask[index, -1] = choice.mask[-1]
        selected.append(
            logits.shape[1] - 1
            if selection and choice.selected == length
            else choice.selected
        )
    distribution = Categorical(
        logits=logits.masked_fill(
            ~torch.tensor(mask, device=logits.device), float("-inf")
        )
    )
    tokens = torch.tensor(selected, device=logits.device)
    return distribution.log_prob(tokens), distribution.entropy()


def evaluate_actions(model, output, traces):
    """Replay saved choices together at each conditional depth, preserving history."""
    count = len(traces)
    if not count or count != output.action_logits.shape[0]:
        raise ValueError("action traces must match a nonempty policy batch")
    if any(
        not trace.choices
        or trace.choices[0].stage != "kind"
        or trace.choices[0].selected != trace.command.kind
        for trace in traces
    ):
        raise ValueError("action trace must start with its recorded command kind")
    device = output.state.device
    kinds = torch.tensor([trace.command.kind for trace in traces], device=device)
    query = model.query(output, torch.arange(count, device=device), kinds)
    kind_logs, kind_entropies = _replay_distribution(
        output.action_logits,
        [trace.choices[0] for trace in traces],
        [output.action_logits.shape[1]] * count,
    )
    log_parts, entropy_parts = [kind_logs], [kind_entropies]
    for depth in range(1, max(len(trace.choices) for trace in traces)):
        groups = {}
        for slot, trace in enumerate(traces):
            if depth < len(trace.choices):
                choice = trace.choices[depth]
                if choice.stage not in {"source", "selection", "hand"}:
                    raise ValueError("unexpected conditional choice stage")
                groups.setdefault((choice.stage, choice.collection), []).append(slot)
        step_logs = output.value.new_zeros(count)
        step_entropies = output.value.new_zeros(count)
        for (stage, collection), slots in groups.items():
            choices = [traces[slot].choices[depth] for slot in slots]
            if stage == "hand":
                if model.hand_head is None or any(
                    traces[slot].command.kind != 2
                    or depth != 1
                    or len(traces[slot].choices) != 2
                    or not 0 <= choice.selected < len(choice.candidates)
                    or choice.candidates[choice.selected]
                    != traces[slot].command.targets
                    for slot, choice in zip(slots, choices)
                ):
                    raise ValueError("invalid recorded hand choice")
                predictions = model.hand_head(
                    output, [choice.candidates for choice in choices], slots=slots
                )
                lengths = [len(choice.candidates) for choice in choices]
                logits = torch.nn.utils.rnn.pad_sequence(
                    [prediction.logits for prediction in predictions], batch_first=True
                )
                logs, entropies = _replay_distribution(logits, choices, lengths)
                indices = torch.tensor(slots, device=device)
                step_logs = step_logs.index_copy(0, indices, logs)
                step_entropies = step_entropies.index_copy(0, indices, entropies)
                continue
            lengths = [output.lengths[slot][collection] for slot in slots]
            width = max(lengths)
            indices = torch.tensor(slots, device=device)
            rows = output.rows[collection][indices, :width]
            group_query = query[indices]
            if stage == "source":
                known = np.zeros((len(slots), width), dtype=np.bool_)
                for index, (choice, length) in enumerate(zip(choices, lengths)):
                    if choice.source_known is None or choice.source_known.shape != (
                        length,
                    ):
                        raise ValueError(
                            "source choice lacks matching saved certainty flags"
                        )
                    known[index, :length] = choice.source_known
                logits = model.source_logits(
                    rows, group_query, torch.tensor(known, device=device)
                )
            else:
                logits = model.selection_logits(rows, group_query)
            logs, entropies = _replay_distribution(logits, choices, lengths)
            step_logs = step_logs.index_copy(0, indices, logs)
            step_entropies = step_entropies.index_copy(0, indices, entropies)
            # STOP has no object/history update. Finished traces need no further
            # recurrent work, and never acquire probabilities from padded steps.
            continuing = [
                index
                for index, (slot, choice, length) in enumerate(
                    zip(slots, choices, lengths)
                )
                if choice.selected < length and depth + 1 < len(traces[slot].choices)
            ]
            if continuing:
                local = torch.tensor(continuing, device=device)
                selected = torch.tensor(
                    [choices[index].selected for index in continuing], device=device
                )
                updated = model.history(rows[local, selected], group_query[local])
                query = query.index_copy(0, indices[local], updated)
        log_parts.append(step_logs)
        entropy_parts.append(step_entropies)
    return torch.stack(log_parts, -1).sum(-1), torch.stack(entropy_parts, -1).sum(-1)


@dataclass
class BatchDecoded:
    commands: np.ndarray
    traces: tuple[ActionTrace | None, ...]
    log_probs: torch.Tensor
    entropies: torch.Tensor


def decode_agent_batch(agent, games, observations, active, stochastic=True):
    """Decode each active slot with its owner; inactive slots never enter a policy."""
    count = len(observations)
    device = next(agent.parameters()).device
    logs = torch.zeros(count, device=device)
    entropy = torch.zeros(count, device=device)
    values = torch.zeros(count, device=device)
    traces = [None] * count
    for policy, selected, batch in agent.decision_batches(observations, np.flatnonzero(active)):
        output, messages = agent.decision_output(policy, batch)
        decoded = decode_action_batch(
            policy, output, games, batch, np.ones(len(batch), dtype=bool),
            stochastic, game_slots=np.asarray(selected, dtype=np.int32),
        )
        index = torch.tensor(selected, device=device)
        logs = logs.index_copy(0, index, decoded.log_probs)
        entropy = entropy.index_copy(0, index, decoded.entropies)
        values = values.index_copy(0, index, output.value)
        for i, slot in enumerate(selected):
            trace = decoded.traces[i]
            traces[slot] = replace(trace, blind_advice=messages[i]) if i in messages else trace
    commands = pack_commands([trace.command if trace else None for trace in traces])
    return BatchDecoded(commands, tuple(traces), logs, entropy), values


def pack_commands(commands):
    width = max(
        (
            len(command.targets or command.order or ())
            for command in commands
            if command is not None
        ),
        default=0,
    )
    packed = np.full((len(commands), 4 + width), -1, dtype=np.int32)
    for index, command in enumerate(commands):
        if command is None:
            continue
        packed[index, :2] = [
            command.kind,
            command.source if command.source is not None else -1,
        ]
        selection = command.targets if command.targets is not None else command.order
        if selection is not None:
            packed[index, 2 if command.targets is not None else 3] = len(selection)
            packed[index, 4 : 4 + len(selection)] = selection
    return packed


def _collection_rows(output, collections, device):
    """Gather different action collections into one pointer batch without scalar GPU reads."""
    width = max((output.rows[name].shape[1] for name in collections if name), default=0)
    result = output.state.new_zeros((len(collections), width, output.state.shape[-1]))
    lengths = np.zeros(len(collections), dtype=np.int32)
    for name in sorted(set(collections) - {""}):
        slots = [
            index for index, collection in enumerate(collections) if collection == name
        ]
        indices = torch.tensor(slots, device=device)
        rows = output.rows[name][indices]
        result[indices, : rows.shape[1]] = rows
        for slot in slots:
            lengths[slot] = output.lengths[slot][name]
    return result, lengths


def decode_action_batch(
    model, output, games, observations, active, stochastic=True, *, game_slots=None
):
    """One vector transfer per conditional stage; never one GPU .item() per game."""
    query_constraints = (
        games.constraints if game_slots is None else partial(games.constraints, slots=game_slots)
    )
    active = np.asarray(active, dtype=np.bool_)
    n = len(active)
    device = output.state.device
    choices = [[] for _ in range(n)]
    logs = output.value.new_zeros(n)
    entropy = output.value.new_zeros(n)
    batch_indices = torch.arange(n, device=device)

    def sample(logits, mask, used):
        nonlocal logs, entropy
        mask_cpu = np.asarray(mask, dtype=np.bool_)
        if not mask_cpu.any(-1).all() or tuple(mask_cpu.shape) != tuple(logits.shape):
            raise ValueError("empty or mismatched batch distribution")
        distribution = Categorical(
            logits=logits.masked_fill(
                ~torch.tensor(mask_cpu, device=device), float("-inf")
            )
        )
        selected = (
            distribution.sample() if stochastic else distribution.logits.argmax(-1)
        )
        used_tensor = torch.tensor(used, device=device)
        logs = logs + torch.where(used_tensor, distribution.log_prob(selected), 0)
        entropy = entropy + torch.where(used_tensor, distribution.entropy(), 0)
        # Rust needs these chosen values to supply the next conditional masks.
        return selected, selected.detach().cpu().numpy()

    kind_mask = np.stack(
        [action_kind_mask(observation) for observation in observations]
    ).copy()
    kind_mask[~active] = False
    kind_mask[~active, 0] = True
    sampled_kind, kinds = sample(output.action_logits, kind_mask, active)
    kinds = kinds.astype(np.int32, copy=True)
    kinds[~active] = -1
    query = model.query(output, batch_indices, sampled_kind)
    for index in np.flatnonzero(active):
        choices[index].append(
            Choice("kind", "", int(kinds[index]), _snapshot(kind_mask[index]))
        )
    sources = np.full(n, -1, dtype=np.int32)
    prefixes = np.zeros((n, 1), dtype=np.int32)
    constraints = query_constraints(kinds, sources, prefixes)
    collections = [SOURCE_COLLECTIONS.get(int(kind), "") for kind in kinds]
    has_source = np.array([bool(name) for name in collections]) & active
    source_known = np.ones(n, dtype=np.bool_)
    if has_source.any():
        rows, source_lengths = _collection_rows(output, collections, device)
        width = rows.shape[1]
        known = np.zeros((n, width), dtype=np.bool_)
        source_mask = np.zeros((n, width + 1), dtype=np.bool_)
        mask_width = constraints["source_mask"].shape[1]
        known[:, :mask_width] = constraints["source_known"]
        source_mask[:, :mask_width] = constraints["source_mask"]
        source_mask[~has_source] = False
        source_mask[~has_source, -1] = True
        logits = torch.cat(
            (
                model.source_logits(rows, query, torch.tensor(known, device=device)),
                query.new_zeros((n, 1)),
            ),
            -1,
        )
        sampled_source, selected = sample(logits, source_mask, has_source)
        sources[has_source] = selected[has_source]
        for index in np.flatnonzero(has_source):
            length = int(source_lengths[index])
            source_known[index] = known[index, sources[index]]
            choices[index].append(
                Choice(
                    "source",
                    collections[index],
                    int(sources[index]),
                    _snapshot(source_mask[index, :length]),
                    source_known=_snapshot(known[index, :length]),
                )
            )
        selected_rows = rows[batch_indices, sampled_source.clamp(max=width - 1)]
        query = torch.where(
            torch.tensor(has_source, device=device)[:, None],
            model.history(selected_rows, query),
            query,
        )
        constraints = query_constraints(kinds, sources, prefixes)
    permutation = constraints["permutation_collection"][:, 0]
    guided = (
        active & (kinds == 2)
        if model.hand_head is not None
        else np.zeros(n, dtype=np.bool_)
    )
    guided_selections = {}
    if guided.any():
        from simulation.hand_ranking import hand_targets_from_constraints

        slots = np.flatnonzero(guided).tolist()
        candidates = [
            hand_targets_from_constraints(
                {
                    key: constraints[key][index]
                    for key in ("target_mask", "required_targets", "count_mask")
                }
            )
            for index in slots
        ]
        predictions = model.hand_head(output, candidates, slots=slots)
        # Validate the whole hand batch with one device synchronization.
        flat = torch.cat([p.logits for p in predictions])
        scores = torch.cat([p.log_scores for p in predictions])
        if not (torch.isfinite(flat).all() & torch.isfinite(scores).all()):
            raise FloatingPointError("non-finite hand predictions")
        lengths = np.zeros(n, dtype=np.int64)
        lengths[guided] = [len(c) for c in candidates]
        mask = np.arange(lengths.max())[None, :] < lengths[:, None]
        logits = output.state.new_zeros(mask.shape)
        logits.masked_scatter_(torch.tensor(mask, device=device), flat)
        mask[~guided, 0] = True
        _, selected = sample(logits, mask, guided)
        for slot, selections in zip(slots, candidates):
            index = int(selected[slot])
            guided_selections[slot] = selections[index]
            choices[slot].append(
                Choice(
                    "hand",
                    "hand",
                    index,
                    _snapshot(mask[slot, : len(selections)]),
                    candidates=selections,
                )
            )
    targeted = (
        active
        & ((permutation != 0) | (constraints["target_collection"][:, 0] != 0))
        & ~guided
    )
    ordered = constraints["ordered"][:, 0].copy()
    target_collections = [
        "jokers" if permutation[index] == 2 else "hand" if targeted[index] else ""
        for index in range(n)
    ]
    sequences = [[] for _ in range(n)]
    if targeted.any():
        rows, lengths = _collection_rows(output, target_collections, device)
        width = rows.shape[1]
        pending = targeted.copy()
        # Empty permutations select STOP directly. All other cases have distinct
        # slots, so a finite width+1 bound follows from Rust's prefix constraints.
        for _ in range(width + 1):
            if not pending.any():
                break
            query_kinds = kinds.copy()
            query_sources = sources.copy()
            query_kinds[~pending] = -1
            query_sources[~pending] = -1
            max_prefix = max(
                (len(sequences[index]) for index in np.flatnonzero(pending)), default=0
            )
            prefixes = np.full((n, max_prefix + 1), -1, dtype=np.int32)
            prefixes[:, 0] = 0
            for index in np.flatnonzero(pending):
                prefixes[index, 0] = len(sequences[index])
                prefixes[index, 1 : 1 + len(sequences[index])] = sequences[index]
            conditional = query_constraints(query_kinds, query_sources, prefixes)
            mask = np.zeros((n, width + 1), dtype=np.bool_)
            mask[:, : conditional["target_mask"].shape[1]] = conditional["target_mask"]
            mask[:, -1] = conditional["can_submit"][:, 0]
            mask[~pending, -1] = True
            for index in np.flatnonzero(pending & (permutation != 0)):
                exclude_identity_completion(
                    mask[index], sequences[index], int(lengths[index])
                )
            sampled, selected = sample(
                model.selection_logits(rows, query), mask, pending
            )
            extending = pending & (selected != width)
            for index in np.flatnonzero(pending):
                length = int(lengths[index])
                local_mask = np.concatenate((mask[index, :length], mask[index, -1:]))
                local_choice = (
                    length if selected[index] == width else int(selected[index])
                )
                choices[index].append(
                    Choice(
                        "selection",
                        target_collections[index],
                        local_choice,
                        _snapshot(local_mask),
                        tuple(sequences[index]),
                    )
                )
                if extending[index]:
                    sequences[index].append(int(selected[index]))
            if width:
                selected_rows = rows[batch_indices, sampled.clamp(max=width - 1)]
                query = torch.where(
                    torch.tensor(extending, device=device)[:, None],
                    model.history(selected_rows, query),
                    query,
                )
            pending = extending
        if pending.any():
            raise RuntimeError("Rust did not permit a completed batch selection")
    commands, traces = [], []
    for index in range(n):
        if not active[index]:
            commands.append(None)
            traces.append(None)
            continue
        source = int(sources[index]) if has_source[index] else None
        if guided[index]:
            command = Command(2, targets=guided_selections[index])
        elif targeted[index]:
            selection = tuple(
                sequences[index] if ordered[index] else sorted(sequences[index])
            )
            command = (
                Command(int(kinds[index]), source, order=selection)
                if permutation[index]
                else Command(int(kinds[index]), source, targets=selection)
            )
        else:
            if not constraints["can_submit"][index, 0]:
                raise RuntimeError("feasible batch action has no submittable command")
            command = Command(int(kinds[index]), source)
        commands.append(command)
        traces.append(
            ActionTrace(command, tuple(choices[index]), bool(source_known[index]))
        )
    return BatchDecoded(pack_commands(commands), tuple(traces), logs, entropy)
