"""Score recognition on states from the policy's actual boss-blind trajectories."""

import json
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from torch.optim import Adam

import balatro_engine as engine
from simulation.boss_curriculum import observation_digest
from simulation.decoder import Command
from simulation.hand_practice import evaluate_practice, update_practice
from simulation.hand_ranking_data import question_from_game


@dataclass(frozen=True)
class BossReplayEntry:
    seed: int
    deck: str
    stake: str
    entry_commands: tuple[Command, ...]
    boss_commands: tuple[Command, ...]
    entry_digest: str

    @classmethod
    def entries_from_episode(cls, episode, seed, deck, stake):
        """Retain each boss separately, with a full prefix and only its own actions."""
        entries = []
        prefix = []
        for index, transition in enumerate(episode.transitions):
            if not transition.accepted:
                continue
            command = transition.trace.command
            prefix.append(command)
            if (
                command.kind == 0
                and command.source == 2
                and transition.next_observation["run.cat"][0] == 1
            ):
                commands = []
                for step in episode.transitions[index + 1 :]:
                    if step.accepted:
                        commands.append(step.trace.command)
                        if step.next_observation["run.cat"][0] != 1:
                            break
                entries.append(
                    cls(
                        seed,
                        deck,
                        stake,
                        tuple(prefix),
                        tuple(commands),
                        observation_digest(transition.next_observation),
                    )
                )
        return tuple(entries)

    def to_state(self):
        return asdict(self)

    @classmethod
    def from_state(cls, state):
        def commands(name):
            return tuple(
                Command(
                    c["kind"],
                    c["source"],
                    tuple(c["targets"]) if c["targets"] is not None else None,
                    tuple(c["order"]) if c["order"] is not None else None,
                )
                for c in state[name]
            )

        return cls(
            state["seed"],
            state["deck"],
            state["stake"],
            commands("entry_commands"),
            commands("boss_commands"),
            state["entry_digest"],
        )

    def questions(self):
        """Reconstruct a separate game, with its actual boss ability and RNG state."""
        game = engine.new(
            self.seed,
            deck=getattr(engine.Deck, self.deck),
            stake=getattr(engine.Stake, self.stake),
        )
        for command in self.entry_commands:
            command.apply(game)
        if observation_digest(game.observe()) != self.entry_digest:
            raise ValueError("boss rehearsal replay differs from its recorded entry")
        questions, skipped = [], 0
        for variant in range(len(self.boss_commands) + 1):
            if game.observe()["action_kinds"][2]:
                question = question_from_game(game, self.seed, variant)
                if question is None:
                    skipped += 1
                else:
                    questions.append(question)
            if variant < len(self.boss_commands):
                self.boss_commands[variant].apply(game)
        return questions, skipped


class HandRehearsal:
    def __init__(self, model, config, state=None):
        self.config = config
        self.entries = deque(maxlen=config.hand_rehearsal_capacity)
        self.heldout_entries = []
        self._question_cache = OrderedDict()
        self._heldout_questions = None
        # Separate moments, shared model: critic moments do not enter practice.
        rate = config.hand_rehearsal_learning_rate or config.learning_rate
        self.optimizer = Adam(model.parameters(), lr=rate)
        self.updates_completed = 0
        self.pending_iteration = None
        self.pending_updates_remaining = 0
        if state is not None:
            version = state.get("version")
            if version not in (1, 2, 3):
                raise ValueError("unsupported hand rehearsal state version")
            # Preserve replay records and unfinished update counters when
            # expanding old queues or changing the rehearsal objective.
            self.entries.extend(BossReplayEntry.from_state(e) for e in state["entries"])
            if version >= 2:
                self.heldout_entries = [
                    BossReplayEntry.from_state(e)
                    for e in state["heldout_entries"][
                        : config.hand_rehearsal_holdout_capacity
                    ]
                ]
            # Old momentum includes policy-ranking gradients. Keep the learned
            # weights/replay, but start the score-only optimizer fresh once.
            if config.resume_optimizer and version == 3:
                self.optimizer.load_state_dict(state["optimizer_state_dict"])
            for group in self.optimizer.param_groups:
                group["lr"] = rate
            self.updates_completed = state["updates_completed"]
            self.pending_iteration = state["pending_iteration"]
            self.pending_updates_remaining = state["pending_updates_remaining"]
        for entry in self.entries:
            self._check_training_source(entry.seed)

    def _check_training_source(self, seed):
        reserved = (
            self.config.evaluation_seed
            <= seed
            < (self.config.evaluation_seed + self.config.evaluation_episodes)
        )
        if reserved or any(entry.seed == seed for entry in self.heldout_entries):
            raise ValueError(
                "evaluation source games cannot enter PPO or hand training"
            )

    def capture(self, episodes, seeds, decks, stakes):
        if not len(episodes) == len(seeds) == len(decks) == len(stakes):
            raise ValueError("boss replay metadata must match the training episodes")
        # Check all games before adding any, including games that miss the boss.
        for seed in seeds:
            self._check_training_source(seed)
        added = 0
        for episode, seed, deck, stake in zip(episodes, seeds, decks, stakes):
            entries = BossReplayEntry.entries_from_episode(episode, seed, deck, stake)
            self.entries.extend(entries)
            added += len(entries)
        return added

    def capture_evaluation(self, episodes):
        """Freeze a distinct set from the trainer's configured evaluation games.

        Once a source game enters this set it is never replaced or trained on.
        Later evaluations only fill missing slots, without changing saved hands.
        """
        if len(episodes) != self.config.evaluation_episodes:
            raise ValueError("held-out episodes must match the configured evaluation")
        if len(self.heldout_entries) >= self.config.hand_rehearsal_holdout_capacity:
            return
        used = {e.seed for e in self.heldout_entries}
        trained = {e.seed for e in self.entries}
        for index, episode in enumerate(episodes):
            seed = self.config.evaluation_seed + index
            if seed in trained:
                raise ValueError("a training source cannot become a held-out source")
            if seed in used:
                continue
            entries = BossReplayEntry.entries_from_episode(
                episode,
                seed,
                self.config.decks[index % len(self.config.decks)],
                self.config.stake,
            )
            for entry in entries:
                self.heldout_entries.append(entry)
                self._heldout_questions = None
                used.add(seed)
                if (
                    len(self.heldout_entries)
                    >= self.config.hand_rehearsal_holdout_capacity
                ):
                    return

    @property
    def needs_holdout(self):
        return not self.heldout_entries

    def state_dict(self):
        return {
            "version": 3,
            "entries": [e.to_state() for e in self.entries],
            "heldout_entries": [e.to_state() for e in self.heldout_entries],
            "optimizer_state_dict": self.optimizer.state_dict(),
            "updates_completed": self.updates_completed,
            "pending_iteration": self.pending_iteration,
            "pending_updates_remaining": self.pending_updates_remaining,
        }

    def save_buffer(self, checkpoint_path, iteration):
        path = Path(checkpoint_path).with_suffix(".boss-replay.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(
                {
                    "version": 2,
                    "training_iteration": iteration,
                    "game_rules_version": engine.rules_version(),
                    "capacity": self.entries.maxlen,
                    "heldout_capacity": self.config.hand_rehearsal_holdout_capacity,
                    "order": "training_game_order_oldest_first",
                    "entries": [e.to_state() for e in self.entries],
                    "heldout_entries": [e.to_state() for e in self.heldout_entries],
                },
                indent=2,
            )
            + "\n"
        )
        temporary.replace(path)

    def due(self, iteration):
        return (
            self.config.hand_rehearsal_interval > 0
            and iteration > 0
            and iteration % self.config.hand_rehearsal_interval == 0
        )

    def _questions(self, entry):
        if entry in self._question_cache:
            self._question_cache.move_to_end(entry)
            return self._question_cache[entry]
        result = entry.questions()
        self._question_cache[entry] = result
        # Replay records are cheap; complete scored observations are not. Bound
        # live labels independently of a potentially much larger replay queue.
        if len(self._question_cache) > 64:
            self._question_cache.popitem(last=False)
        return result

    def _sample_questions(self, count, rng, examined):
        """Sample encounters uniformly, then one scoreable hand from each."""
        entries = list(self.entries)
        questions = []
        for index in rng.permutation(len(entries)):
            entry = entries[int(index)]
            batch, skipped = self._questions(entry)
            examined[entry] = skipped
            if batch:
                questions.append(batch[int(rng.integers(len(batch)))])
                if len(questions) >= count:
                    break
        return questions

    def _heldout_sample(self):
        if self._heldout_questions is None:
            # Reservoir sampling bounds retained observations even if each
            # encounter supplies many hand states. This RNG is evaluation-only.
            # Training-seed changes must not silently change the fixed holdout.
            rng = np.random.default_rng(0)
            sample, skipped, seen = [], 0, 0
            limit = self.config.hand_rehearsal_evaluation_questions
            for entry in self.heldout_entries:
                questions, uncertain = entry.questions()
                skipped += uncertain
                for question in questions:
                    seen += 1
                    if len(sample) < limit:
                        sample.append(question)
                    else:
                        index = int(rng.integers(seen))
                        if index < limit:
                            sample[index] = question
            self._heldout_questions = (sample, skipped)
        return self._heldout_questions

    def run(self, model, iteration):
        if self.pending_iteration is None:
            self.pending_iteration = iteration
            self.pending_updates_remaining = self.config.hand_rehearsal_updates
        elif self.pending_iteration != iteration:
            raise ValueError(
                "finish pending hand rehearsal before starting another iteration"
            )
        examined = {}
        probe = self._sample_questions(
            self.config.hand_rehearsal_evaluation_questions,
            np.random.default_rng([self.config.seed, iteration, 0x50524F42]),
            examined,
        )
        heldout, heldout_skipped = self._heldout_sample()
        metrics = {
            "boss_entries": len(self.entries),
            "capacity": self.entries.maxlen,
            "practice_questions": len(probe),
            "training_examples": 0,
            "heldout_boss_entries": len(self.heldout_entries),
            "heldout_questions": len(heldout),
            "heldout_uncertain_states": heldout_skipped,
            "updates": 0,
        }
        before = evaluate_practice(model, probe) if probe else None
        heldout_before = evaluate_practice(model, heldout) if heldout else None
        losses = []
        if probe:
            for _ in range(self.pending_updates_remaining):
                questions = self._sample_questions(
                    self.config.hand_rehearsal_batch_size,
                    np.random.default_rng(
                        [self.config.seed, iteration, self.updates_completed]
                    ),
                    examined,
                )
                if not questions:
                    raise RuntimeError(
                        "scoreable replay hands disappeared during rehearsal"
                    )
                losses.append(
                    update_practice(
                        model, self.optimizer, questions, self.config.max_gradient_norm
                    )
                )
                self.updates_completed += 1
                self.pending_updates_remaining -= 1
                metrics["updates"] += 1
                metrics["training_examples"] += len(questions)
        if before is not None:
            after = evaluate_practice(model, probe)
            metrics.update(
                practice_accuracy_before=before["accuracy"],
                practice_accuracy_after=after["accuracy"],
                practice_score_quality_before=before["score_quality"],
                practice_score_quality_after=after["score_quality"],
                practice_policy_best_hand_rate_before=before["policy_best_hand_rate"],
                practice_policy_best_hand_rate_after=after["policy_best_hand_rate"],
            )
        if heldout_before is not None:
            after = evaluate_practice(model, heldout)
            metrics.update(
                heldout_accuracy_before=heldout_before["accuracy"],
                heldout_accuracy_after=after["accuracy"],
                heldout_score_quality_before=heldout_before["score_quality"],
                heldout_score_quality_after=after["score_quality"],
                heldout_policy_best_hand_rate_before=before["policy_best_hand_rate"],
                heldout_policy_best_hand_rate_after=after["policy_best_hand_rate"],
            )
        if losses:
            metrics.update(
                score_loss=sum(m["score_loss"] for m in losses) / len(losses),
            )
        metrics.update(
            sampled_boss_entries=len(examined), uncertain_states=sum(examined.values())
        )
        self.pending_iteration = None
        self.pending_updates_remaining = 0
        return metrics


def format_rehearsal_summary(iteration, metrics):
    text = (
        f"Hand rehearsal | Iteration: {iteration} | Updates: {metrics['updates']} | "
        f"Boss queue: {metrics['boss_entries']}/{metrics['capacity']} | "
        f"Training examples: {metrics['training_examples']} | "
        f"Skipped uncertain: {metrics['uncertain_states']}"
    )
    if metrics["practice_questions"]:
        text += (
            f" | Practice sample: {metrics['practice_accuracy_before']:.1%} -> "
            f"{metrics['practice_accuracy_after']:.1%} ({metrics['practice_questions']})"
        )
    else:
        text += " | No scoreable training hands"
    if metrics["heldout_questions"]:
        text += (
            f" | Held-out score recognition: {metrics['heldout_accuracy_before']:.1%} -> "
            f"{metrics['heldout_accuracy_after']:.1%} ({metrics['heldout_questions']})"
            f" | Held-out score quality: {metrics['heldout_score_quality_after']:.1%}"
            f" | Policy picks top score (diagnostic): "
            f"{metrics['heldout_policy_best_hand_rate_before']:.1%} -> "
            f"{metrics['heldout_policy_best_hand_rate_after']:.1%}"
        )
    else:
        text += " | Held-out score recognition: unavailable (no scoreable evaluation hands)"
    if "score_loss" in metrics:
        text += f" | Score loss: {metrics['score_loss']:.3f}"
    return text
