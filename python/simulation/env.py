"""Rust-owned single/batch games with shared episode accounting."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

import balatro_engine as engine
from simulation.decoder import Command, pack_commands
from simulation.encoder import unbatch_observations
from simulation.policy_actions import REORDER_COLLECTIONS, policy_observation
from simulation.reward import (
    RewardConfig,
    cleared_blind_kind,
    needs_strong_hand_feedback,
    needs_winning_hand_feedback,
    transition_reward,
    winning_hand_mistake,
)


@dataclass(frozen=True)
class StepResult:
    observation: dict
    reward: float
    accepted: bool
    terminated: bool
    truncated: bool
    end_reason: str | None
    completed_blind_score: int | None
    completed_blind_target: int | None
    error: str | None = None
    winning_hand_available: bool = False
    strong_hand_available: bool = False


class EpisodeState:
    def __init__(
        self,
        horizon,
        rejection_limit,
        rewards,
        *,
        stop_after_ante=1,
        small_blind_only=False,
    ):
        if type(stop_after_ante) is not int or stop_after_ante < 0:
            raise ValueError("stop_after_ante must be a non-negative integer")
        if horizon <= 0 or rejection_limit <= 0:
            raise ValueError("horizon and rejection limit must be positive")
        self.horizon, self.rejection_limit, self.rewards = (
            horizon,
            rejection_limit,
            rewards,
        )
        self.done = False
        self.stop_after_ante = stop_after_ante
        self.small_blind_only = small_blind_only
        self.accepted_commands = self.consecutive_rejections = 0
        self.blind_mistakes = 0
        self.observation = None
        self.reordered = set()

    def reset(self, observation):
        self.reordered.clear()
        self.observation = policy_observation(observation, self.reordered)
        self.done = False
        self.accepted_commands = self.consecutive_rejections = 0
        self.blind_mistakes = 0

    def finish(
        self,
        observation,
        accepted,
        error,
        command_kind,
        blind_score,
        blind_target,
        *,
        winning_hand_available=False,
        strong_hand_available=False,
    ):
        before = self.observation
        if accepted:
            self.accepted_commands += 1
            self.consecutive_rejections = 0
            if command_kind in REORDER_COLLECTIONS:
                self.reordered.add(command_kind)
            else:
                self.reordered.clear()
        else:
            self.consecutive_rejections += 1
        observation = policy_observation(observation, self.reordered)
        self.observation = observation
        lost = bool(observation["run.flags"][0])
        cleared = cleared_blind_kind(before, observation, accepted)
        limit = self.rewards.mistake_limit
        if accepted and command_kind == 0:
            self.blind_mistakes = 0
        charge_mistake = not limit or self.blind_mistakes < limit
        if limit and accepted and winning_hand_mistake(
            command_kind, cleared, winning_hand_available
        ):
            self.blind_mistakes += 1
        if self.small_blind_only:
            # Skipping ends this objective without bootstrapping from the Big Blind.
            lost = lost or (accepted and command_kind == 1)
            won = cleared == 0 and not lost
        else:
            won = self.stop_after_ante > 0 and (
                (cleared == 2 and int(before["run.counts"][0]) >= self.stop_after_ante)
                or (self.stop_after_ante == 8 and bool(observation["run.flags"][1]))
            )
        # Completing the curriculum objective is terminal, with no bootstrap.
        terminated = lost or won
        if lost:
            reason = "loss"
        elif won:
            reason = "win"
        elif self.accepted_commands >= self.horizon:
            reason = "horizon"
        elif self.consecutive_rejections >= self.rejection_limit:
            reason = "rejection_limit"
        else:
            reason = None
        truncated = reason is not None and not terminated
        self.done = terminated or truncated
        # Capture the final scoring action, even though blind observation columns
        # are hidden after shop entry/death. A selected blind may also end at once.
        completed = (
            accepted
            and (before["run.cat"][0] == 1 or command_kind == 0)
            and observation["run.cat"][0] != 1
        )
        return StepResult(
            observation,
            transition_reward(
                before,
                observation,
                accepted,
                self.rewards,
                command_kind=command_kind,
                # Keep reporting misses on StepResult after the reward cap.
                winning_hand_available=winning_hand_available and charge_mistake,
                strong_hand_available=strong_hand_available,
            ),
            accepted,
            terminated,
            truncated,
            reason,
            int(blind_score) if completed else None,
            int(blind_target) if completed else None,
            error,
            winning_hand_available,
            strong_hand_available,
        )


class GameEnv:
    def __init__(
        self,
        horizon=4096,
        max_consecutive_rejections=32,
        deck=engine.Deck.Red,
        stake=engine.Stake.White,
        rewards=None,
        *,
        stop_after_ante=1,
        small_blind_only=False,
        boss_dataset=None,
        boss_abilities=False,
        boss_split="train",
    ):
        if boss_dataset and small_blind_only:
            raise ValueError("boss and Small Blind curricula are mutually exclusive")
        if boss_abilities and not boss_dataset:
            raise ValueError("boss_abilities requires a boss dataset")
        self.boss_dataset = None
        self.boss_abilities = boss_abilities
        self.boss_split = boss_split
        if boss_dataset:
            from simulation.boss_curriculum import load_boss_dataset

            if (
                deck != engine.Deck.Red
                or stake != engine.Stake.White
                or stop_after_ante != 1
            ):
                raise ValueError(
                    "boss curriculum requires Red/White and stop_after_ante=1"
                )
            self.boss_dataset = load_boss_dataset(boss_dataset)
        self.state = EpisodeState(
            horizon,
            max_consecutive_rejections,
            rewards if rewards is not None else RewardConfig(),
            stop_after_ante=stop_after_ante,
            small_blind_only=small_blind_only,
        )
        self.deck, self.stake = deck, stake
        self.game = None

    @property
    def observation(self):
        return self.state.observation

    @property
    def done(self):
        return self.state.done

    @property
    def accepted_commands(self):
        return self.state.accepted_commands

    def reset(self, seed):
        self.game = (
            self.boss_dataset.game(seed, self.boss_split, self.boss_abilities)
            if self.boss_dataset
            else engine.new(seed, deck=self.deck, stake=self.stake)
        )
        if self.state.small_blind_only and self.state.rewards.small_blind_entry is None:
            Command(0, source=0).apply(self.game)
        self.state.reset(self.game.observe())
        return self.observation

    def step(self, command):
        if self.game is None or self.done:
            raise RuntimeError("reset the environment before stepping")
        winning_hand_available = False
        if self.observation["run.cat"][0] == 1 and needs_winning_hand_feedback(
            self.state.rewards, command.kind, boss_dataset=bool(self.boss_dataset)
        ):
            if self.state.rewards.mistake_limit and command.kind == 3:
                winning_hand_available = self.game.discard_breaks_win(
                    list(command.targets or ())
                )
            else:
                winning_hand_available = self.game.has_certain_winning_hand()
        strong_hand_available = (
            self.game.has_certain_strong_hand()
            if not winning_hand_available
            and needs_strong_hand_feedback(
                self.state.rewards, command.kind, self.observation
            )
            else False
        )
        error = None
        try:
            command.apply(self.game)
            accepted = True
        except ValueError as exc:
            accepted, error = False, str(exc)
        return self.state.finish(
            self.game.observe(),
            accepted,
            error,
            command.kind,
            self.game.blind_score if accepted else None,
            self.game.blind_target if accepted else None,
            winning_hand_available=winning_hand_available,
            strong_hand_available=strong_hand_available,
        )


@dataclass(frozen=True)
class BatchStep:
    results: tuple[StepResult | None, ...]
    timings: dict | None


class BatchEnv:
    def __init__(
        self,
        seeds,
        decks=None,
        stakes=None,
        horizon=4096,
        max_consecutive_rejections=32,
        rewards=None,
        *,
        engine_threads=1,
        stop_after_ante=1,
        small_blind_only=False,
        boss_dataset=None,
        boss_abilities=False,
        boss_split="train",
    ):
        if boss_dataset and small_blind_only:
            raise ValueError("boss and Small Blind curricula are mutually exclusive")
        if boss_abilities and not boss_dataset:
            raise ValueError("boss_abilities requires a boss dataset")
        self.boss_dataset = None
        self.boss_abilities = boss_abilities
        self.boss_split = boss_split
        if boss_dataset:
            from simulation.boss_curriculum import load_boss_dataset

            if (
                stop_after_ante != 1
                or decks is not None
                and any(d != engine.Deck.Red for d in decks)
                or stakes is not None
                and any(s != engine.Stake.White for s in stakes)
            ):
                raise ValueError(
                    "boss curriculum requires Red/White and stop_after_ante=1"
                )
            self.boss_dataset = load_boss_dataset(boss_dataset)
        self.games = engine.new_batch(
            np.array(seeds, dtype=np.uint64), decks=decks, stakes=stakes, threads=engine_threads
        )
        rewards = rewards if rewards is not None else RewardConfig()
        self.check_discard_targets = rewards.mistake_limit > 0
        self.auto_enter = small_blind_only and rewards.small_blind_entry is None
        self.states = [
            EpisodeState(
                horizon,
                max_consecutive_rejections,
                rewards,
                stop_after_ante=stop_after_ante,
                small_blind_only=small_blind_only,
            )
            for _ in seeds
        ]
        self.observations = (
            self.boss_dataset.restore_batch(
                self.games,
                range(len(seeds)),
                seeds,
                self.boss_split,
                self.boss_abilities,
            )
            if self.boss_dataset
            else self._start_small_blinds(range(len(seeds)))
            if self.auto_enter
            else self.games.observe()
        )
        self.snapshots = unbatch_observations(self.observations)
        for state, observation in zip(self.states, self.snapshots):
            state.reset(observation)
        self._refresh_policy_observations()

    def _start_small_blinds(self, slots):
        slots = set(slots)
        result = self.games.step(
            pack_commands(
                [
                    Command(0, source=0) if index in slots else None
                    for index in range(len(self.states))
                ]
            )
        )
        if any(not result["accepted"][index] for index in slots):
            raise RuntimeError("failed to start the first Small Blind")
        return result["observations"]

    def _refresh_policy_observations(self):
        self.snapshots = [state.observation for state in self.states]
        self.observations = {
            **self.observations,
            "action_kinds": np.stack(
                [observation["action_kinds"] for observation in self.snapshots]
            ),
        }

    @property
    def active(self):
        return np.array([not state.done for state in self.states], dtype=np.bool_)

    def reset(self, slots, seeds):
        if not self.boss_dataset:
            self.games.reset(
                np.array(slots, dtype=np.int32), np.array(seeds, dtype=np.uint64)
            )
        self.observations = (
            self.boss_dataset.restore_batch(
                self.games, slots, seeds, self.boss_split, self.boss_abilities
            )
            if self.boss_dataset
            else self._start_small_blinds(slots)
            if self.auto_enter
            else self.games.observe()
        )
        self.snapshots = unbatch_observations(self.observations)
        for slot in slots:
            self.states[slot].reset(self.snapshots[slot])
        self._refresh_policy_observations()
        return self.observations

    def step(self, commands, profile=False):
        if any(
            state.done and kind != -1
            for state, kind in zip(self.states, commands[:, 0])
        ):
            raise RuntimeError("reset completed slots before stepping them")
        winning_active = np.array(
            [
                int(kind) != -1
                and not state.done
                and state.observation["run.cat"][0] == 1
                and needs_winning_hand_feedback(
                    state.rewards, int(kind), boss_dataset=bool(self.boss_dataset)
                )
                for state, kind in zip(self.states, commands[:, 0])
            ],
            dtype=np.bool_,
        )
        discards = None
        if self.check_discard_targets:
            discards = winning_active & (commands[:, 0] == 3)
            winning_active &= ~discards
        winning_hands = (
            self.games.certain_winning_hands(winning_active)
            if winning_active.any()
            else np.zeros(len(self.states), dtype=np.bool_)
        )
        if discards is not None and discards.any():
            winning_hands |= self.games.discards_break_wins(discards, commands)
        strong_active = np.array(
            [
                not state.done
                and not winning_hands[index]
                and needs_strong_hand_feedback(
                    state.rewards, int(kind), state.observation
                )
                for index, (state, kind) in enumerate(zip(self.states, commands[:, 0]))
            ],
            dtype=np.bool_,
        )
        strong_hands = (
            self.games.certain_strong_hands(strong_active)
            if strong_active.any()
            else np.zeros(len(self.states), dtype=np.bool_)
        )
        started = perf_counter() if profile else 0.0
        result = self.games.step(commands, profile=profile)
        boundary_finished = perf_counter() if profile else 0.0
        self.observations = result["observations"]
        self.snapshots = unbatch_observations(self.observations)
        results = []
        for index, state in enumerate(self.states):
            results.append(
                state.finish(
                    self.snapshots[index],
                    bool(result["accepted"][index]),
                    result["errors"][index],
                    int(commands[index, 0]),
                    result["blind_scores"][index],
                    result["blind_targets"][index],
                    winning_hand_available=bool(winning_hands[index]),
                    strong_hand_available=bool(strong_hands[index]),
                )
                if result["attempted"][index]
                else None
            )
        self._refresh_policy_observations()
        timings = result.get("timings")
        if profile:
            native_seconds = sum(timings.values())
            timings["binding_overhead_seconds"] = max(
                0.0, boundary_finished - started - native_seconds
            )
            timings["python_bookkeeping_seconds"] = perf_counter() - boundary_finished
        return BatchStep(tuple(results), timings)
