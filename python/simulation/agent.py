"""One agent with independent strategy/shop and blind policies."""

from dataclasses import replace

import torch
from torch import nn
from torch.optim import Adam

from simulation.blind_advice import MESSAGE_SIZE, BlindAdvice, apply_advice
from simulation.encoder import ResourceLimits
from simulation.policy import GamePolicy, ModelConfig

ROLES = ("shop", "blind")


def decision_owner(observation):
    phase = int(observation["run.cat"][0])
    if phase == 3:
        phase = int(observation["pack.cat"][2])
    if phase == 1:
        return "blind"
    if phase in (0, 2, 5):
        return "shop"
    raise ValueError(f"unsupported policy decision phase: {phase}")


class PairedPolicy(nn.Module):
    def __init__(self, config=None, limits=None):
        super().__init__()
        self.config = config if config is not None else ModelConfig()
        self.limits = limits if limits is not None else ResourceLimits()
        # Distinct construction means distinct initial weights and parameter storage.
        self.policies = nn.ModuleDict({
            "shop": GamePolicy(replace(self.config, use_hand_head=False), self.limits),
            "blind": GamePolicy(self.config, self.limits),
        })

        if self.config.use_blind_advice:
            self.policies["blind"].advice_head = BlindAdvice(self.config.width)
            receiver = nn.Linear(MESSAGE_SIZE + 1, self.config.width, bias=False)
            nn.init.zeros_(receiver.weight)
            self.policies["shop"].advice_input = receiver

    def decision_output(self, policy, observations):
        output = policy(observations)
        messages = {}
        if self.config.use_blind_advice and policy is self.policies["shop"]:
            slots = [
                i for i, obs in enumerate(observations)
                if obs["run.cat"][0] == 0 and obs["action_kinds"][0]
            ]
            if slots:
                blind = self.policies["blind"]
                with torch.no_grad():
                    state = blind([observations[i] for i in slots]).state
                    logits, vector = blind.advice_head(state)
                    advice = torch.cat((logits.sigmoid()[:, None], vector), dim=1)
                messages = dict(zip(slots, map(tuple, advice.tolist()), strict=True))
                output = apply_advice(policy, output, messages)
        return output, messages

    def policy_for(self, observation):
        return self.policies[decision_owner(observation)]

    def with_hand_head(self):
        if self.config.use_hand_head:
            return self
        agent = PairedPolicy(replace(self.config, use_hand_head=True), self.limits).to(
            next(self.parameters()).device
        )
        weights = agent.state_dict()
        weights.update(self.state_dict())
        agent.load_state_dict(weights)
        return agent

    def decision_batches(self, observations, slots):
        """Route active games and respect the per-specialist attention budget."""
        owners = {role: [] for role in ROLES}
        for slot in slots:
            owners[decision_owner(observations[slot])].append(int(slot))
        for role, selected in owners.items():
            if not selected:
                continue
            policy = self.policies[role]
            inputs = [observations[i] for i in selected]
            for start, stop in policy.chunk_bounds(inputs):
                yield policy, selected[start:stop], inputs[start:stop]

    def values(self, observations):
        result = next(self.parameters()).new_zeros(len(observations))
        for policy, slots, inputs in self.decision_batches(observations, range(len(observations))):
            result = result.index_copy(
                0, torch.tensor(slots, device=result.device), self.decision_output(policy, inputs)[0].value
            )
        return result


def policy_optimizers(agent, learning_rate):
    return {
        role: Adam(agent.policies[role].parameters(), lr=learning_rate)
        for role in ROLES
    }
