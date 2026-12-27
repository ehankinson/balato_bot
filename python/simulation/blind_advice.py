"""Pre-deal advice from the blind specialist, supervised by actual blind outcomes."""

from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from simulation.reward import cleared_blind_kind

MESSAGE_SIZE = 16


class BlindAdvice(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.message = nn.Linear(width, MESSAGE_SIZE)
        self.win = nn.Linear(MESSAGE_SIZE, 1)
        nn.init.zeros_(self.win.weight)
        nn.init.zeros_(self.win.bias)

    def forward(self, state):
        message = torch.tanh(self.message(state))
        return self.win(message).squeeze(-1), message


def apply_advice(shop, output, messages):
    """Only the decision rows with a live blind offer receive a residual."""
    if not messages:
        return output
    slots = torch.tensor(list(messages), device=output.state.device)
    values = output.state.new_tensor(list(messages.values()))
    state = output.state.index_add(0, slots, shop.advice_input(values))
    return replace(
        output,
        state=state,
        action_logits=shop.action_head(state),
        value=shop.value_head(state).squeeze(-1),
    )


def blind_examples(episodes):
    """Pair each selection with its own result, never the final ante outcome."""
    for episode in episodes:
        offer = None
        for step in episode.transitions:
            if not step.accepted:
                continue
            if step.trace.command.kind == 0:
                offer = step
            if offer is None or step.completed_blind_target is None:
                continue
            after = step.next_observation
            if after["run.flags"][0]:
                yield offer, 0.0
            elif cleared_blind_kind(step.observation, after, True) is not None:
                yield offer, 1.0
            offer = None


def train_advice(blind, optimizer, episodes, config):
    """Fit the readout without changing the blind's card-playing weights."""
    examples = list(blind_examples(episodes))
    if not examples:
        return
    head = blind.advice_head
    for start in range(0, len(examples), config.minibatch_size):
        group = examples[start : start + config.minibatch_size]
        entries, targets = zip(*group)
        offers = [entry.observation for entry in entries]
        with torch.no_grad():
            states = torch.cat(
                [blind(offers[a:b]).state for a, b in blind.chunk_bounds(offers)]
            )
        logits, _ = head(states)
        loss = F.binary_cross_entropy_with_logits(logits, logits.new_tensor(targets))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            head.parameters(), config.max_gradient_norm, error_if_nonfinite=True
        )
        optimizer.step()
