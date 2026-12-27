"""A specialist policy's object encoders, attention, and conditional pointer heads."""

import math
from dataclasses import dataclass, replace
from math import sqrt

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from simulation.encoder import (
    CONTEXT,
    TABLES,
    ResourceLimits,
    Rows,
    RowSpec,
    UnsupportedObservation,
    tensor_observations,
)


@dataclass(frozen=True)
class ModelConfig:
    width: int = 64
    heads: int = 4
    depth: int = 2
    use_hand_head: bool = False
    deck_tokens: int = 0
    use_blind_advice: bool = False
    use_action_value: bool = False

    def __post_init__(self):
        if type(self.use_action_value) is not bool:
            raise ValueError("use_action_value must be a boolean")
        if type(self.use_blind_advice) is not bool:
            raise ValueError("use_blind_advice must be a boolean")
        if type(self.deck_tokens) is not int or self.deck_tokens < 0:
            raise ValueError("deck_tokens must be a nonnegative integer")
        if type(self.use_hand_head) is not bool:
            raise ValueError("use_hand_head must be a boolean")
        if (
            self.width <= 0
            or self.heads <= 0
            or self.depth <= 0
            or self.width % self.heads
        ):
            raise ValueError(
                "width/depth/heads must be positive and width divisible by heads"
            )


class DeckEncoder(nn.Module):
    """Pool visible catalogue embeddings with independent learned queries."""

    def __init__(self, width, tokens):
        super().__init__()
        self.queries = nn.Linear(width, tokens, bias=False)
        self.offsets = nn.Parameter(torch.zeros(tokens, width))

    def forward(self, cards, present):
        slots = min(self.queries.out_features, cards.shape[1])
        scores = self.queries(cards)[..., :slots].transpose(1, 2)
        scores = scores.masked_fill(~present[:, None], torch.finfo(scores.dtype).min)
        weights = scores.softmax(-1).masked_fill(~present[:, None], 0)
        summaries = weights @ cards + self.offsets[:slots]
        # Give each summary the prior mass of the rows it represents.
        count = present.sum(1, keepdim=True)
        active = count > torch.arange(slots, device=cards.device)
        mass = count / count.clamp(1, slots)
        return summaries, active * mass


class ObjectEncoder(nn.Module):
    def __init__(self, spec, width):
        super().__init__()
        self.spec = spec
        self.categories = nn.ModuleList(
            nn.Embedding(size + 2, width, padding_idx=0) for size in spec.categories
        )
        features = spec.numbers + spec.counts + spec.flags
        visibility = len(spec.categories) + features
        self.features = nn.Sequential(
            nn.Linear(features + visibility, width), nn.GELU(), nn.Linear(width, width)
        )
        # Mix identity with values before parent-linked feature rows are summed.
        # Otherwise swapping two tooltip values between keys would be invisible.
        self.output = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.GELU()
        )

    def prepare(self, rows):
        # Validate on CPU before transfer: no per-game GPU scalar reads.
        cat = rows.cat.long()
        visible = rows.visible & rows.present[:, None]
        c = len(self.categories)
        values = torch.cat((rows.num, rows.flags.float()), -1)
        values = torch.where(visible[:, c:], values, 0.0)
        if not torch.isfinite(values).all():
            raise UnsupportedObservation("non-finite visible features")
        ids = torch.where(visible[:, :c], cat + 1, 0)
        for column, maximum in enumerate(self.spec.categories):
            if ((ids[:, column] < 0) | (ids[:, column] > maximum + 1)).any():
                raise UnsupportedObservation("categorical ID outside schema registry")
        return Features(ids, torch.cat((values, visible.float()), -1))

    def forward(self, inputs):
        encoded = self.features(inputs.values)
        for column, embedding in enumerate(self.categories):
            encoded = encoded + embedding(inputs.ids[:, column])
        return self.output(encoded)


@dataclass
class Features:
    ids: torch.Tensor
    values: torch.Tensor

    def select(self, rows):
        return Features(
            self.ids.index_select(0, rows), self.values.index_select(0, rows)
        )

    def to(self, device):
        return Features(self.ids.to(device), self.values.to(device))


@dataclass
class PreparedBatch:
    features: dict[str, Features]
    positions: dict[str, torch.Tensor]
    present: dict[str, torch.Tensor]
    lengths: list[dict[str, int]]
    joker_features: Features
    joker_suits: torch.Tensor
    joker_hands: torch.Tensor
    links: dict[str, tuple[torch.Tensor, torch.Tensor]]
    hand_counts: torch.Tensor | None = None

    def to(self, device):
        return PreparedBatch(
            {name: value.to(device) for name, value in self.features.items()},
            {name: value.to(device) for name, value in self.positions.items()},
            {name: value.to(device) for name, value in self.present.items()},
            self.lengths,
            self.joker_features.to(device),
            self.joker_suits.to(device),
            self.joker_hands.to(device),
            {
                name: (rows.to(device), slots.to(device))
                for name, (rows, slots) in self.links.items()
            },
            self.hand_counts.to(device) if self.hand_counts is not None else None,
        )


JOKER_PARENTS = ("jokers", "shop_items", "pack_options")


@dataclass
class PolicyInputs:
    """Unpadded snapshot tables. Only the selected batch goes to the learner device."""

    features: dict[str, Features]
    present: dict[str, torch.Tensor]
    lengths: list[dict[str, int]]
    sizes: dict[str, torch.Tensor]
    starts: dict[str, torch.Tensor]
    joker_features: Features
    joker_suits: torch.Tensor
    joker_hands: torch.Tensor
    joker_parents: torch.Tensor
    joker_slots: torch.Tensor
    hand_counts: torch.Tensor | None

    def batch(self, limits, indices=None):
        if indices is None:
            lengths, sizes, starts = self.lengths, self.sizes, self.starts
        else:
            lengths = [self.lengths[i] for i in indices.tolist()]
            sizes = {
                name: size.index_select(0, indices) for name, size in self.sizes.items()
            }
            starts = {name: size.cumsum(0) - size for name, size in sizes.items()}
        games = len(lengths)
        maxima = {name: int(size.max()) for name, size in sizes.items()}
        tokens = sum(maxima[name] for name in self.features)
        if (
            tokens > limits.max_tokens
            or games * tokens * tokens > limits.max_batch_attention_cells
        ):
            raise UnsupportedObservation(
                "padded attention batch exceeds resource limits; reduce batch size"
            )
        features, positions, present = {}, {}, {}
        counts = self.hand_counts
        for name, table in self.features.items():
            columns = torch.arange(maxima[name])
            valid = columns < sizes[name][:, None]
            flags = self.present[name]
            if indices is not None:
                if name in CONTEXT:
                    rows = indices
                else:
                    offsets = self.starts[name].index_select(0, indices)
                    rows = (offsets[:, None] + columns)[valid]
                table = table.select(rows)
                flags = flags.index_select(0, rows)
                if name == "hand" and counts is not None:
                    counts = counts.index_select(0, rows)
            features[name] = table
            positions[name] = torch.where(valid, columns + starts[name][:, None], 0)
            present[name] = torch.zeros_like(valid)
            present[name][valid] = flags
        if counts is not None:
            counts = counts[positions["hand"]] * present["hand"][:, :, None]

        # Tooltip slots are local to their game. Rebase them in shuffled order.
        owners = torch.repeat_interleave(torch.arange(games), sizes["joker_values"])
        values, suits, hands = self.joker_features, self.joker_suits, self.joker_hands
        parents, slots = self.joker_parents, self.joker_slots
        if indices is not None:
            offsets = self.starts["joker_values"].index_select(0, indices)
            rows = (
                torch.arange(len(owners)) + (offsets - starts["joker_values"])[owners]
            )
            values = values.select(rows)
            suits, hands = suits[rows], hands[rows]
            parents, slots = parents[rows], slots[rows]
        links = {}
        for parent, name in enumerate(JOKER_PARENTS):
            rows = torch.nonzero(parents == parent).flatten()
            links[name] = (rows, slots[rows] + starts[name][owners[rows]])
        return PreparedBatch(
            features, positions, present, lengths, values, suits, hands, links, counts
        )


@dataclass
class PolicyOutput:
    state: torch.Tensor
    action_logits: torch.Tensor
    value: torch.Tensor
    rows: dict[str, torch.Tensor]
    lengths: list[dict[str, int]]
    hand_counts: torch.Tensor | None = None

    def objects(self, game, collection):
        return self.rows[collection][game, : self.lengths[game][collection]]

    def expand(self, slots, count):
        """Place outputs for live ``slots`` in a ``count``-slot batch; other slots stay zero."""
        index = torch.as_tensor(slots, dtype=torch.long, device=self.state.device)

        def full(tensor):
            result = tensor.new_zeros((count, *tensor.shape[1:]))
            result[index] = tensor
            return result

        lengths = [{name: 0 for name in self.lengths[0]} for _ in range(count)]
        for slot, length in zip(slots, self.lengths):
            lengths[slot] = length
        return PolicyOutput(
            full(self.state),
            full(self.action_logits),
            full(self.value),
            {name: full(rows) for name, rows in self.rows.items()},
            lengths,
            full(self.hand_counts) if self.hand_counts is not None else None,
        )


class GamePolicy(nn.Module):
    def __init__(self, config=None, limits=None):
        super().__init__()
        config = config if config is not None else ModelConfig()
        limits = limits if limits is not None else ResourceLimits()
        self.config, self.limits = config, limits
        width = config.width
        self.encoders = nn.ModuleDict(
            {
                name: ObjectEncoder(spec, width)
                for name, spec in (CONTEXT | TABLES).items()
            }
        )
        self.roles = nn.Embedding(len(self.encoders), width)
        self.positions = nn.Embedding(limits.max_collection_rows, width)
        self.joker_value_encoder = ObjectEncoder(
            RowSpec((20,), 1, 13, positioned=False), width
        )
        self.joker_suit = nn.Embedding(5, width, padding_idx=0)
        self.joker_hand = nn.Embedding(14, width, padding_idx=0)
        self.attention = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width,
                config.heads,
                width * 4,
                dropout=0.0,
                batch_first=True,
                norm_first=True,
            )
            for _ in range(config.depth)
        )
        self.norm = nn.LayerNorm(width)
        self.action_head = nn.Linear(width, 18)
        self.value_head = nn.Linear(width, 1)
        self.action_embedding = nn.Embedding(18, width)
        self.source_query = nn.Linear(width, width)
        self.target_query = nn.Linear(width, width)
        self.stop_head = nn.Linear(width, 1)
        self.source_known = nn.Linear(1, 1, bias=False)
        self.history = nn.GRUCell(width, width)
        from simulation.hand_ranking import HandHead

        if config.use_action_value:
            self.action_value_head = nn.Sequential(
                nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 1)
            )
        self.hand_head = HandHead(width) if config.use_hand_head else None
        self.deck_encoder = (
            DeckEncoder(width, config.deck_tokens) if config.deck_tokens else None
        )

    def with_hand_head(self):
        """Add a trainable hand head to this policy, preserving its shared weights."""
        if self.hand_head is not None:
            return self
        model = GamePolicy(replace(self.config, use_hand_head=True), self.limits).to(
            next(self.parameters()).device
        )
        state = model.state_dict()
        state.update(self.state_dict())
        model.load_state_dict(state, strict=True)
        return model

    def rank_hands(self, observations, candidates):
        if self.hand_head is None:
            raise ValueError("policy has no hand head; enable use_hand_head")
        return self.hand_head(self(observations), candidates)

    def choose(self, observation, candidates):
        return self.choose_batch([observation], [candidates])[0]

    def choose_batch(self, observations, candidates):
        """Choose policy-preferred plays, which may trade immediate score for strategy."""
        return self._hand_choices(observations, candidates, score_prediction=False)

    def predict_best_hand(self, observation, candidates):
        """Answer which candidate is predicted to score highest, without an oracle."""
        return self._hand_choices([observation], [candidates], score_prediction=True)[0]

    def _hand_choices(self, observations, candidates, *, score_prediction):
        from simulation.hand_ranking import HandPrediction

        if not observations or len(observations) != len(candidates):
            raise ValueError("observations and candidates must be nonempty and aligned")
        was_training = self.training
        self.eval()
        choices = []
        try:
            with torch.no_grad():
                for start, stop in self.chunk_bounds(observations):
                    predictions = self.rank_hands(
                        observations[start:stop], candidates[start:stop]
                    )
                    for prediction, selections in zip(
                        predictions, candidates[start:stop]
                    ):
                        prediction.check_finite()
                        preference = (
                            prediction.log_scores if score_prediction else prediction.logits
                        )
                        index = int(preference.argmax())
                        score = max(
                            0.0,
                            math.expm1(
                                min(
                                    math.log1p(2**64 - 1),
                                    float(prediction.log_scores[index]),
                                )
                            ),
                        )
                        choices.append(HandPrediction(tuple(selections[index]), score))
        finally:
            self.train(was_training)
        return choices

    def select_hand(self, game):
        from simulation.hand_ranking import legal_hand_targets

        return self.choose(game.observe(), legal_hand_targets(game))

    def prepare(self, observations):
        return self.prepare_inputs(observations).batch(self.limits)

    def prepare_inputs(self, observations):
        """Build flat CPU features independent of weights and minibatch padding."""
        if not observations:
            raise ValueError("a policy batch must contain observations")
        adapted, lengths = tensor_observations(observations, self.limits)
        features, present, sizes = {}, {}, {}
        for name, encoder in self.encoders.items():
            rows = adapted.pop(name)
            features[name] = encoder.prepare(rows)
            present[name] = rows.present
            sizes[name] = torch.tensor([length[name] for length in lengths])
        # Concatenate sparse tooltip rows, but attach to their true parent/slot.
        cats, vals, vis, exists = (
            torch.from_numpy(
                np.concatenate(
                    [
                        observation[f"joker_values.{field}"]
                        for observation in observations
                    ]
                )
            )
            for field in ("cat", "num", "visible", "present")
        )
        cats = cats.long()
        sizes["joker_values"] = torch.tensor(
            [len(obs["joker_values.present"]) for obs in observations]
        )
        owners = torch.repeat_interleave(
            torch.arange(len(observations)), sizes["joker_values"]
        )
        active = exists & vis[:, :3].all(-1)
        if (exists & ~active).any():
            raise UnsupportedObservation("Joker value lacks visible parent/key")
        if ((cats[active, 0] < 0) | (cats[active, 0] > 2)).any():
            raise UnsupportedObservation("invalid Joker parent collection")
        for parent, name in enumerate(JOKER_PARENTS):
            indices = torch.nonzero(active & (cats[:, 0] == parent)).flatten()
            slots = cats[indices, 1]
            game = owners[indices]
            if ((slots < 0) | (slots >= sizes[name][game])).any():
                raise UnsupportedObservation(
                    "Joker value references missing parent slot"
                )
        keys = cats[:, 2]
        numerical = torch.where(vis[:, 3:4] & exists[:, None], vals, 0.0)
        categorical = exists & vis[:, 3] & ((keys == 8) | (keys == 9) | (keys == 10))
        category_values = numerical[:, 0][categorical]
        if (
            not torch.isfinite(category_values).all()
            or (category_values != category_values.trunc()).any()
            or ((category_values < 0) | (category_values > 8191)).any()
        ):
            raise UnsupportedObservation("invalid categorical Joker tooltip value")
        raw = torch.where(categorical, numerical[:, 0], 0).long()
        bits = ((raw[:, None] >> torch.arange(13)) & 1).bool() & (
            (keys == 10) & categorical
        )[:, None]
        value_rows = Rows(
            keys[:, None],
            torch.where(categorical[:, None], 0.0, numerical),
            bits,
            torch.cat(
                (
                    vis[:, 2:3],
                    vis[:, 3:4] & ~categorical[:, None],
                    (categorical & (keys == 10))[:, None].expand(-1, 13),
                ),
                -1,
            ),
            exists,
        )
        category_ids = []
        for key, maximum in ((8, 3), (9, 12)):
            selected = categorical & (keys == key)
            if ((raw[selected] < 0) | (raw[selected] > maximum)).any():
                raise UnsupportedObservation("invalid Joker tooltip category")
            category_ids.append(torch.where(selected, raw + 1, 0))
        counts = None
        if self.hand_head is not None:
            identities = features["hand"].ids[:, :2]
            visible = identities > 0
            raw = (identities - 1).clamp_min(0)
            counts = torch.cat(
                (
                    F.one_hot(raw[:, 0], 15) * visible[:, :1],
                    F.one_hot(raw[:, 1], 4) * visible[:, 1:2],
                ),
                -1,
            ).float()
        return PolicyInputs(
            features,
            present,
            lengths,
            sizes,
            {name: size.cumsum(0) - size for name, size in sizes.items()},
            self.joker_value_encoder.prepare(value_rows),
            *category_ids,
            torch.where(active, cats[:, 0], -1),
            cats[:, 1],
            counts,
        )

    def chunk_bounds(self, observations):
        """Contiguous (start, stop) spans whose padded batches each fit the limits.

        Mirrors the padding and budget checks in ``prepare``. An observation that
        cannot fit alone is left in its own span so ``prepare`` reports it.
        """
        return self.chunk_lengths(
            [
                {name: len(obs[f"{name}.present"]) for name in TABLES}
                for obs in observations
            ]
        )

    def chunk_lengths(self, lengths):
        """Use the same attention budget for raw and cached observations."""
        bounds, start, peak = [], 0, {name: 0 for name in TABLES}
        for stop, sizes in enumerate(lengths):
            candidate = {name: max(peak[name], sizes[name]) for name in TABLES}
            tokens = len(CONTEXT) + sum(candidate.values())
            games = stop - start + 1
            fits = not (
                tokens > self.limits.max_tokens
                or games * tokens * tokens > self.limits.max_batch_attention_cells
            )
            if stop > start and not fits:
                bounds.append((start, stop))
                start, peak = stop, sizes
            else:
                peak = candidate
        bounds.append((start, len(lengths)))
        return bounds

    def _replay_attention(self, hidden, present, spans, output_tables):
        """Query only needed final outputs, keeping every token as a key and value."""
        rows = []
        selected = {}
        for name, span in spans.items():
            if name == "run" or name in output_tables:
                start = len(rows)
                rows.extend(range(span.start, span.stop))
                selected[name] = slice(start, len(rows))

        indices = torch.tensor(rows, device=hidden.device)
        # SDPA accepts visible keys or additive log weights.
        mask = present[:, None, None, :]
        for index, layer in enumerate(self.attention):
            final = index == len(self.attention) - 1
            hidden = self._attention_layer(
                layer, hidden, mask, indices if final else None
            )
        return hidden, selected

    @staticmethod
    def _attention_layer(layer, hidden, mask, indices):
        """Pre-norm transformer with batch-first projections and zero dropout."""
        attn = layer.self_attn
        context = layer.norm1(hidden)
        weight, bias = attn.in_proj_weight, attn.in_proj_bias
        if indices is None:
            query, key, value = F.linear(context, weight, bias).chunk(3, -1)
        else:
            # Only the last layer can discard unused query rows.
            width = attn.embed_dim
            query = F.linear(
                context.index_select(1, indices), weight[:width], bias[:width]
            )
            key, value = F.linear(context, weight[width:], bias[width:]).chunk(2, -1)
            hidden = hidden.index_select(1, indices)

        def heads(x):
            return x.unflatten(-1, (attn.num_heads, attn.head_dim)).transpose(1, 2)

        # Keep Q/K/V as views of the packed projections through attention.
        attended = F.scaled_dot_product_attention(
            heads(query), heads(key), heads(value), attn_mask=mask
        )
        hidden = hidden + attn.out_proj(attended.transpose(1, 2).flatten(2))
        return hidden + layer.linear2(
            layer.activation(layer.linear1(layer.norm2(hidden)))
        )

    def forward_batch(self, batch, *, output_tables=None):
        # Empty collections have no tokens to encode. Besides wasting work,
        # empty embedding/index operations can fail during MPS backward.
        encoded = {
            name: self.encoders[name](features)
            for name, features in batch.features.items()
            if features.values.shape[0] > 0
        }
        if batch.joker_features.values.shape[0] > 0:
            values = self.joker_value_encoder(batch.joker_features)
            values = (
                values
                + self.joker_suit(batch.joker_suits)
                + self.joker_hand(batch.joker_hands)
            )
            for name, (rows, slots) in batch.links.items():
                if rows.numel() > 0:
                    encoded[name] = encoded[name].index_add(0, slots, values[rows])
        chunks, masks, spans = [], [], {}
        offset = 0
        for role, (name, spec) in enumerate((CONTEXT | TABLES).items()):
            indices = batch.positions[name]
            size = indices.shape[1]
            if size == 0:
                spans[name] = slice(offset, offset)
                continue
            hidden = encoded[name][indices]
            visible = batch.present[name]
            if name == "deck_catalogue" and self.deck_encoder is not None:
                hidden, visible = self.deck_encoder(hidden, visible)
                size = hidden.shape[1]
            spans[name] = slice(offset, offset + size)
            hidden = hidden + self.roles.weight[role]
            if spec.positioned:
                hidden = (
                    hidden
                    + self.positions(torch.arange(size, device=hidden.device))[None]
                )
            chunks.append(hidden)
            masks.append(visible)
            offset += size
        hidden, present = torch.cat(chunks, 1), torch.cat(masks, 1)
        lengths = batch.lengths
        if self.deck_encoder is not None:
            # log(0) masks padding. Both attention paths add the same bias.
            present = present.float().log()
            lengths = [
                {
                    **row,
                    "deck_catalogue": min(
                        row["deck_catalogue"], self.config.deck_tokens
                    ),
                }
                for row in lengths
            ]
        if output_tables is None and self.deck_encoder is not None:
            # Fused encoder inference can interpret nonzero float padding
            # biases as exclusions. Use SDPA to retain the summary weights.
            for layer in self.attention:
                hidden = self._attention_layer(
                    layer, hidden, present[:, None, None, :], None
                )
        elif output_tables is None:
            padding = ~present
            for layer in self.attention:
                hidden = layer(hidden, src_key_padding_mask=padding)
        else:
            hidden, spans = self._replay_attention(
                hidden, present, spans, output_tables
            )
        hidden = self.norm(hidden)
        state = hidden[:, 0]
        return PolicyOutput(
            state,
            self.action_head(state),
            self.value_head(state).squeeze(-1),
            {name: hidden[:, span] for name, span in spans.items()},
            lengths,
            batch.hand_counts,
        )

    def forward(self, observations):
        return self.forward_batch(
            self.prepare(observations).to(next(self.parameters()).device)
        )

    def query(self, output, game, action):
        return torch.tanh(output.state[game] + self.action_embedding.weight[action])

    def action_win_logits(self, output, commands):
        """Estimate P(clear the target ante | public state, complete command)."""
        from simulation.decoder import SOURCE_COLLECTIONS

        if len(commands) != len(output.state):
            raise ValueError("expected one action per observation")
        vectors = []
        for i, command in enumerate(commands):
            query = self.query(output, i, command.kind)
            if command.source is not None:
                source = output.objects(i, SOURCE_COLLECTIONS[command.kind])
                query = self.history(source[command.source], query)
            collection = "jokers" if command.kind == 15 else "hand"
            for slot in command.targets or command.order or ():
                query = self.history(output.objects(i, collection)[slot], query)
            vectors.append(query)
        inputs = torch.cat((output.state, torch.stack(vectors)), dim=1)
        return self.action_value_head(inputs).squeeze(-1)

    def source_logits(self, rows, query, known):
        return (rows * self.source_query(query).unsqueeze(-2)).sum(-1) / sqrt(
            self.config.width
        ) + self.source_known(known[..., None].float()).squeeze(-1)

    def selection_logits(self, rows, query):
        if rows.shape[-2] == 0:
            # An empty permutation has only the stop choice; avoid an empty
            # pointer branch in the autograd graph on MPS.
            return self.stop_head(query)
        return torch.cat(
            (
                (rows * self.target_query(query).unsqueeze(-2)).sum(-1)
                / sqrt(self.config.width),
                self.stop_head(query),
            ),
            dim=-1,
        )
