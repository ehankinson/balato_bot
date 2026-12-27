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
    delayed_win: float = 0.0
    strong_hand_discard: float = 0.0
    ante1_completion: float | None = None
    joker_inventory: float = 0.0
    blind_reward_ante: int | None = None
    ante1_loss: float | None = None
    ante2_loss: float | None = None
    small_blind_entry: float | None = None
    optional_blind_entry: float = 0.0
    optional_blind_skip: float = 0.0
    unused_hand_bonus: float = 0.0
    mistake_limit: int = 0


ANTE1_REWARDS = RewardConfig(
    small_blind=0.0,
    big_blind=0.0,
    boss_blind=100.0,
    loss=-100.0,
    rejected_attempt=0.0,
    avoidable_discard=0.0,
    missed_winning_play=0.0,
    strong_hand_discard=0.0,
)

# Entering an optional blind and reaching its shop are distinct milestones.
ANTE1_EXPLORATION_REWARDS = replace(
    ANTE1_REWARDS,
    optional_blind_entry=15.0,
    optional_blind_skip=-50.0,
    small_blind=15.0,
    big_blind=15.0,
)

ANTE1_FINISH_REWARDS = replace(ANTE1_REWARDS, delayed_win=-25.0)

ANTE1_MILESTONE_REWARDS = replace(
    ANTE1_REWARDS,
    small_blind=10.0,
    big_blind=20.0,
    avoidable_discard=-10.0,
    missed_winning_play=-10.0,
    mistake_limit=2,
)

SMALL_BLIND_REWARDS = replace(
    ANTE1_REWARDS,
    small_blind=50.0,
    small_blind_entry=5.0,
    unused_hand_bonus=1.0,
    loss=-100.0,
    big_blind=0.0,
    boss_blind=0.0,
)


SMALL_BLIND_FINISH_REWARDS = replace(
    SMALL_BLIND_REWARDS,
    unused_hand_bonus=0.0,
    delayed_win=-5.0,
)


ANTE2_TERMINAL_REWARDS = replace(ANTE1_REWARDS, blind_reward_ante=2)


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


def needs_winning_hand_feedback(config, command_kind, *, boss_dataset):
    """Query the scoring oracle only for actions with enabled teacher rewards."""
    if config.delayed_win:
        return True
    return (
        command_kind == 3
        and (config.avoidable_discard != 0 or config.strong_hand_discard != 0)
    ) or (
        command_kind == 2
        and config.missed_winning_play != 0
        and (boss_dataset or config.mistake_limit > 0)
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


def winning_hand_mistake(command_kind, cleared_kind, winning_hand_available):
    """Whether winning-hand feedback is a play or discard mistake."""
    if not winning_hand_available:
        return False
    if command_kind == 3:
        return True
    return command_kind == 2 and cleared_kind is None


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
    if config.small_blind_entry is not None and command_kind == 0 and before["run.cat"][3] == 0:
        return config.small_blind_entry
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
            if config.unused_hand_bonus and kind == 0 and command_kind == 2:
                # The shop observation hides blind counters. Charge the winning play.
                remaining = max(0, int(before["blind.counts"][0]) - 1)
                reward += config.unused_hand_bonus * remaining
    else:
        reward = 0.0
    if command_kind in (0, 1) and before["run.cat"][3] in (0, 1):
        reward += config.optional_blind_entry if command_kind == 0 else config.optional_blind_skip
    # Winning feedback takes precedence so the two discard penalties never stack.
    if winning_hand_available:
        if config.delayed_win:
            if kind is None:
                reward += config.delayed_win
        elif command_kind == 3:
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
