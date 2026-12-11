"""Reproducible boss starts reconstructed from seed and accepted public commands."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

import balatro_engine as engine
from simulation.decoder import Command, pack_commands
from simulation.encoder import SCHEMA_VERSION, unbatch_observations


def observation_digest(observation):
    digest = hashlib.sha256()
    for key, value in sorted(observation.items()):
        # Python policy restrictions are ephemeral; engine state is authoritative.
        if key == "action_kinds":
            continue
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


class BossDataset:
    def __init__(self, path):
        self.path = Path(path)
        data = json.loads(self.path.read_text())
        if data.get("version") != 1 or data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported boss dataset version/schema")
        self.splits = data["splits"]
        if set(self.splits) != {"train", "evaluation"} or any(
            not records for records in self.splits.values()
        ):
            raise ValueError("boss dataset needs nonempty train/evaluation splits")
        seeds = set()
        for records in self.splits.values():
            for record in records:
                seed = record["seed"]
                if type(seed) is not int or not 0 <= seed < 2**64 or seed in seeds:
                    raise ValueError("boss source seeds must be valid and disjoint")
                seeds.add(seed)
                if record["deck"] != "Red" or record["stake"] != "White":
                    raise ValueError("boss curriculum requires Red deck / White stake")
                for command in record["commands"]:
                    _command(command)

    def record(self, sample, split):
        if split not in self.splits:
            raise ValueError("boss split must be train or evaluation")
        records = self.splits[split]
        return records[int(sample) % len(records)]

    @staticmethod
    def verify(record, observation):
        if (
            observation["run.cat"][0] != 0
            or observation["run.cat"][3] != 2
            or observation["run.counts"][0] != 1
            or observation_digest(observation) != record["observation_digest"]
        ):
            raise ValueError("boss replay differs from its recorded entry state")

    def game(self, sample, split, boss_abilities=False):
        record = self.record(sample, split)
        game = engine.new(
            record["seed"], deck=engine.Deck.Red, stake=engine.Stake.White
        )
        for command in record["commands"]:
            _command(command).apply(game)
        self.verify(record, game.observe())
        if boss_abilities:
            Command(0, source=2).apply(game)
        else:
            game.start_boss_practice()
        return game

    def restore_batch(self, games, slots, samples, split, boss_abilities=False):
        slots, samples = list(slots), list(samples)
        if len(slots) != len(samples):
            raise ValueError("boss reset lengths differ")
        records = [self.record(sample, split) for sample in samples]
        games.reset(
            np.array(slots, dtype=np.int32),
            np.array([record["seed"] for record in records], dtype=np.uint64),
        )
        for depth in range(max((len(r["commands"]) for r in records), default=0)):
            commands = [None] * len(games)
            for slot, record in zip(slots, records):
                if depth < len(record["commands"]):
                    commands[slot] = _command(record["commands"][depth])
            result = games.step(pack_commands(commands), observe=False)
            if any(
                command is not None and not result["accepted"][index]
                for index, command in enumerate(commands)
            ):
                raise ValueError("boss replay command was rejected")
        observations = unbatch_observations(games.observe())
        for slot, record in zip(slots, records):
            self.verify(record, observations[slot])
        if boss_abilities:
            commands = [None] * len(games)
            for slot in slots:
                commands[slot] = Command(0, source=2)
            result = games.step(pack_commands(commands), observe=False)
            if any(not result["accepted"][slot] for slot in slots):
                raise ValueError("failed to select a recorded boss")
        else:
            games.start_boss_practice(np.array(slots, dtype=np.int32))
        return games.observe()


def _command(data):
    return Command(
        data["kind"],
        data["source"],
        None if data["targets"] is None else tuple(data["targets"]),
        None if data["order"] is None else tuple(data["order"]),
    )


@lru_cache(maxsize=4)
def load_boss_dataset(path):
    return BossDataset(path)


def _boss_entry(episode, seed):
    commands = []
    for step in episode.transitions:
        observation, command = step.observation, step.trace.command
        if (
            step.accepted
            and command.kind == 0
            and command.source == 2
            and observation["run.counts"][0] == 1
        ):
            return {
                "seed": seed,
                "deck": "Red",
                "stake": "White",
                "commands": commands,
                "observation_digest": observation_digest(observation),
                "source_outcome": episode.end_reason,
                "boss_id": int(observation["blind_offers.cat"][2, 1]),
                "joker_ids": observation["jokers.cat"][:, 0].tolist(),
                "deck_cards": int(observation["run.counts"][7]),
                "consumables": int(observation["run.counts"][6]),
                "hand_levels": observation["poker_hand_counts"][:, 0].tolist(),
                "enhanced_cards": int(
                    sum(
                        m
                        for row, m in zip(
                            observation["deck_catalogue.cat"],
                            observation["deck_multiplicity"],
                        )
                        if row[2] != 0
                    )
                ),
            }
        if step.accepted:
            commands.append(asdict(command))
    return None


def collect_dataset(checkpoint, output, games=2000, seed=9_200_000, holdout=200):
    from simulation.rollout import collect_runs
    from simulation.training_evaluation import load_policy

    if games <= holdout or holdout <= 0:
        raise ValueError("collection must exceed a positive holdout size")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"boss dataset already exists: {output}")
    torch.manual_seed(12345)
    model = load_policy(checkpoint)
    records, failures = [], Counter()
    for offset in range(0, games, 32):
        count = min(32, games - offset)
        episodes = collect_runs(
            model,
            list(range(seed + offset, seed + offset + count)),
            [engine.Deck.Red] * count,
            [engine.Stake.White] * count,
            4096,
            16,
            stochastic=True,
            stop_after_ante=1,
        )
        for index, episode in enumerate(episodes):
            record = _boss_entry(episode, seed + offset + index)
            if record is None:
                failures[episode.end_reason] += 1
            else:
                records.append(record)
        print(
            f"Collected {offset + count}/{games} games; {len(records)} boss entries",
            flush=True,
        )
    if len(records) <= holdout:
        raise ValueError("too few boss entries for training plus holdout")
    order = np.random.default_rng(12345).permutation(len(records))
    records = [records[index] for index in order]
    data = {
        "version": 1,
        "schema_version": SCHEMA_VERSION,
        "source_checkpoint": str(checkpoint),
        "source_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        "games_played": games,
        "ended_before_entry": dict(failures),
        "splits": {"train": records[holdout:], "evaluation": records[:holdout]},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(data) + "\n")
    temporary.replace(output)
    return data


def extend_evaluation_dataset(
    checkpoint, original, output, *, size=256, seed=9_300_000, max_games=2048
):
    """Append fresh held-out entries, preserving every training and prior eval record."""
    from simulation.rollout import collect_runs
    from simulation.training_evaluation import load_policy

    dataset = BossDataset(original)
    if size <= len(dataset.splits["evaluation"]) or max_games <= 0:
        raise ValueError(
            "extension needs a larger evaluation size and positive game budget"
        )
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"boss dataset already exists: {output}")
    used = {r["seed"] for records in dataset.splits.values() for r in records}
    if any(seed <= value < seed + max_games for value in used):
        raise ValueError("new collection seed range overlaps existing corpus entries")
    data = json.loads(Path(original).read_text())
    model = load_policy(checkpoint)
    torch.manual_seed(12345)
    played = 0
    while len(data["splits"]["evaluation"]) < size and played < max_games:
        count = min(32, max_games - played)
        episodes = collect_runs(
            model,
            list(range(seed + played, seed + played + count)),
            [engine.Deck.Red] * count,
            [engine.Stake.White] * count,
            4096,
            16,
            stochastic=True,
            stop_after_ante=1,
        )
        for index, episode in enumerate(episodes):
            record = _boss_entry(episode, seed + played + index)
            if record is not None and len(data["splits"]["evaluation"]) < size:
                data["splits"]["evaluation"].append(record)
        played += count
        print(
            f"Held-out extension: {len(data['splits']['evaluation'])}/{size} entries",
            flush=True,
        )
    if len(data["splits"]["evaluation"]) != size:
        raise ValueError("not enough fresh boss entries within the collection budget")
    data["evaluation_extension"] = {
        "original_sha256": hashlib.sha256(Path(original).read_bytes()).hexdigest(),
        "source_checkpoint": str(checkpoint),
        "source_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        "seed_start": seed,
        "games_played": played,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(data) + "\n")
    temporary.replace(output)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    parser.add_argument(
        "--extend-evaluation",
        metavar="CORPUS",
        help="extend this corpus with fresh held-out entries",
    )
    parser.add_argument("--evaluation-size", type=int, default=256)
    parser.add_argument("--games", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=9_200_000)
    parser.add_argument("--holdout", type=int, default=200)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.extend_evaluation:
        extend_evaluation_dataset(
            args.checkpoint,
            args.extend_evaluation,
            args.output,
            size=args.evaluation_size,
            seed=args.seed,
        )
    else:
        collect_dataset(
            args.checkpoint, args.output, args.games, args.seed, args.holdout
        )


if __name__ == "__main__":
    main()
