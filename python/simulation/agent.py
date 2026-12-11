"""One agent with independent strategy/shop and blind policies."""

import torch
from dataclasses import replace
from torch import nn
from torch.optim import Adam

from simulation.policy import GamePolicy, ModelConfig
from simulation.encoder import ResourceLimits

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

    def policy_for(self, observation):
        return self.policies[decision_owner(observation)]

    def with_hand_head(self):
        if self.config.use_hand_head:
            return self
        agent = PairedPolicy(replace(self.config, use_hand_head=True), self.limits).to(
            next(self.parameters()).device
        )
        agent.policies["shop"].load_state_dict(self.policies["shop"].state_dict())
        agent.policies["blind"] = self.policies["blind"].with_hand_head()
        return agent

    def values(self, observations):
        result = next(self.parameters()).new_zeros(len(observations))
        for role in ROLES:
            slots = [i for i, obs in enumerate(observations) if decision_owner(obs) == role]
            if slots:
                policy = self.policies[role]
                values = policy([observations[i] for i in slots]).value
                result = result.index_copy(
                    0, torch.tensor(slots, device=result.device), values
                )
        return result


def policy_optimizers(agent, learning_rate):
    return {
        role: Adam(agent.policies[role].parameters(), lr=learning_rate)
        for role in ROLES
    }
