"""Training rewards from public engine transitions; no scoring or pricing rules."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class RewardConfig:
    """Edit these defaults to set rewards for the next training process."""

    small_blind: float = 25.0
    big_blind: float = 50.0
    boss_blind: float = 75.0
    loss: float = -25.0
    rejected_attempt: float = -0.1
    avoidable_discard: float = -15.0
    missed_winning_play: float = -15.0
    strong_hand_discard: float = 0.0
    ante1_completion: float | None = None
    joker_inventory: float = 0.0
    blind_reward_ante: int | None = None
    ante1_loss: float | None = None
    ante2_loss: float | None = None


ANTE1_REWARDS = RewardConfig(
    small_blind=10.0,
    big_blind=25.0,
    boss_blind=50.0,
    loss=-100.0,
    rejected_attempt=0.0,
    avoidable_discard=0.0,
    missed_winning_play=0.0,
    strong_hand_discard=0.0,
)

ANTE2_REWARDS = replace(
    ANTE1_REWARDS,
    small_blind=25.0,
    big_blind=50.0,
    boss_blind=75.0,
    loss=-100.0,
    ante1_completion=10.0,
    avoidable_discard=0.0,
    strong_hand_discard=0.0,
    joker_inventory=0.0,
)


ANTE4_REWARDS = replace(
    ANTE2_REWARDS,
    ante1_completion=None,
    blind_reward_ante=4,
    ante1_loss=-100.0,
    ante2_loss=-75.0,
    loss=-50.0,
)


def needs_winning_hand_feedback(config, command_kind):
    """Query the scoring oracle only for actions with enabled teacher rewards."""
    return (
        command_kind == 3
        and (config.avoidable_discard != 0 or config.strong_hand_discard != 0)
    ) or (
        command_kind == 2 and config.missed_winning_play != 0
    )


def needs_strong_hand_feedback(config, command_kind, observation):
    return (
        config.strong_hand_discard != 0
        and command_kind == 3
        and observation["run.cat"][0] == 1
        and observation["blind.counts"][0] >= 2
    )


def cleared_blind_kind(before, after, accepted):
    """Return the cleared kind (small=0, big=1, boss=2), including instant clears."""
    if not accepted or after["run.counts"][1] <= before["run.counts"][1]:
        return None
    # Blind columns become hidden on shop entry; read the pre-action snapshot.
    if before["run.cat"][0] == 1:
        return int(before["blind.cat"][0])
    return int(before["run.cat"][3])


def transition_reward(
    before,
    after,
    accepted,
    config=None,
    *,
    command_kind=None,
    winning_hand_available=False,
    strong_hand_available=False,
):
    config = config if config is not None else RewardConfig()
    if not accepted:
        return config.rejected_attempt
    kind = cleared_blind_kind(before, after, accepted)
    if bool(after["run.flags"][0]) and not bool(before["run.flags"][0]):
        ante = int(before["run.counts"][0])
        if ante <= 1 and config.ante1_loss is not None:
            reward = config.ante1_loss
        elif ante == 2 and config.ante2_loss is not None:
            reward = config.ante2_loss
        else:
            reward = config.loss
    elif kind is not None:
        ante = int(before["run.counts"][0])
        if config.blind_reward_ante is not None and ante != config.blind_reward_ante:
            reward = 0.0
        elif config.ante1_completion is not None and ante <= 1:
            reward = config.ante1_completion if ante == 1 and kind == 2 else 0.0
        else:
            reward = (config.small_blind, config.big_blind, config.boss_blind)[kind]
    else:
        reward = 0.0
    # Winning feedback takes precedence so the two discard penalties never stack.
    if winning_hand_available:
        if command_kind == 3:
            reward += config.avoidable_discard
        elif command_kind == 2 and kind is None:
            reward += config.missed_winning_play
    elif (
        command_kind == 3
        and strong_hand_available
        and before["blind.counts"][0] >= 2
    ):
        reward += config.strong_hand_discard
    # Reward net inventory growth, not time held or repeated acquisition events.
    # Removing a Joker reverses its bonus, so sell/rebuy cycles have zero net reward.
    if config.joker_inventory:
        reward += config.joker_inventory * (
            int(after["run.counts"][5]) - int(before["run.counts"][5])
        )
    return reward
