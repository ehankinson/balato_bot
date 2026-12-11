import json
from pathlib import Path

import numpy as np
import pytest
import torch
from simulation.boss_curriculum import BossDataset, observation_digest
from simulation.decoder import Command, pack_commands
from simulation.env import BatchEnv, GameEnv
from simulation.policy import ModelConfig
from simulation.agent import PairedPolicy, policy_optimizers
from simulation.policy_actions import policy_observation
from simulation.rollout import collect_runs
from simulation.training_config import TrainingConfig
from simulation.training_evaluation import evaluate_model

import balatro_engine as engine

FIXTURE = str(Path(__file__).parent / "fixtures/boss_entries.json")


@pytest.fixture(scope="module", autouse=True)
def single_threaded():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def replay(record):
    game = engine.new(record["seed"], deck=engine.Deck.Red, stake=engine.Stake.White)
    for data in record["commands"]:
        Command(
            data["kind"],
            data["source"],
            None if data["targets"] is None else tuple(data["targets"]),
            None if data["order"] is None else tuple(data["order"]),
        ).apply(game)
    return game


def test_replay_preserves_real_deck_upgrades_jokers_and_consumables():
    dataset = BossDataset(FIXTURE)
    record = dataset.record(0, "train")
    before = replay(record).observe()
    assert observation_digest(before) == record["observation_digest"]
    assert record["enhanced_cards"] > 0 and max(record["hand_levels"]) > 1
    env = GameEnv(boss_dataset=FIXTURE)
    after = env.reset(0)
    for table in ["jokers", "consumables", "poker_hands", "deck_catalogue"]:
        for field in ["cat", "num", "present"]:
            np.testing.assert_array_equal(
                before[f"{table}.{field}"], after[f"{table}.{field}"]
            )
    np.testing.assert_array_equal(
        before["deck_multiplicity"], after["deck_multiplicity"]
    )
    assert after["run.cat"][0] == 1 and after["blind.cat"][0] == 2
    assert env.game.blind_target == 600 and after["blind.flags"][0]
    assert not after["hand.flags"][:, :2].any()
    assert env.accepted_commands == 0
    assert not after["action_kinds"][[0, 1, 12]].any()


def test_single_batch_equivalence_split_selection_and_partial_reset():
    env = BatchEnv([0, 1], boss_dataset=FIXTURE)
    for sample, observation in enumerate(env.snapshots):
        single = GameEnv(boss_dataset=FIXTURE)
        expected = single.reset(sample)
        for key in expected:
            np.testing.assert_array_equal(observation[key], expected[key], err_msg=key)
    unaffected = {key: value.copy() for key, value in env.snapshots[1].items()}
    env.reset([0], [2])
    assert env.states[0].accepted_commands == 0
    for key, value in unaffected.items():
        np.testing.assert_array_equal(env.snapshots[1][key], value)
    evaluation = GameEnv(boss_dataset=FIXTURE, boss_split="evaluation")
    eval_observation = evaluation.reset(0)
    assert (
        BossDataset(FIXTURE).record(0, "evaluation")["seed"]
        != BossDataset(FIXTURE).record(0, "train")["seed"]
    )
    assert not np.array_equal(
        eval_observation["jokers.cat"], env.snapshots[0]["jokers.cat"]
    )


@pytest.fixture
def plain_dataset(tmp_path):
    records = []
    for seed in [0, 1]:
        game = engine.new(seed)
        commands = []
        for blind in [0, 1]:
            command = Command(1, source=blind)
            command.apply(game)
            commands.append(command)
            while game.decision_point == 3:
                command = Command(13)
                command.apply(game)
                commands.append(command)
        records.append(
            {
                "seed": seed,
                "deck": "Red",
                "stake": "White",
                "commands": [
                    {
                        "kind": c.kind,
                        "source": c.source,
                        "targets": c.targets,
                        "order": c.order,
                    }
                    for c in commands
                ],
                "observation_digest": observation_digest(game.observe()),
            }
        )
    path = tmp_path / "plain.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "schema_version": 1,
                "splits": {"train": records[:1], "evaluation": records[1:]},
            }
        )
    )
    return str(path)


@pytest.mark.parametrize("batched", [False, True])
def test_plain_boss_loss_is_terminal_and_has_no_prefix_rewards(batched, plain_dataset):
    if batched:
        env = BatchEnv([0], boss_dataset=plain_dataset)

        def step(command):
            return env.step(pack_commands([command])).results[0]
    else:
        env = GameEnv(boss_dataset=plain_dataset)
        env.reset(0)
        step = env.step
    rewards = []
    for _ in range(4):
        result = step(Command(2, targets=(0,)))
        rewards.append(result.reward)
    assert rewards == [0, 0, 0, -25]
    assert result.terminated and not result.truncated and result.end_reason == "loss"
    assert result.completed_blind_target == 600
    with pytest.raises(RuntimeError, match="reset"):
        step(Command(2, targets=(0,)))


def test_replay_mismatch_and_leaking_split_fail_clearly(tmp_path):
    data = json.loads(Path(FIXTURE).read_text())
    data["splits"]["train"][0]["observation_digest"] = "incorrect"
    path = tmp_path / "mismatch.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="recorded entry"):
        GameEnv(boss_dataset=str(path)).reset(0)
    data["splits"]["evaluation"] = [data["splits"]["train"][0]]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="disjoint"):
        BossDataset(path)


def test_native_batch_start_validates_all_slots_before_mutation():
    games = engine.new_batch(np.array([0, 1], dtype=np.uint64))
    from simulation.encoder import unbatch_observations

    for blind in [0, 1]:
        result = games.step(pack_commands([Command(1, source=blind), None]))
        assert result["accepted"][0]
        while unbatch_observations(games.observe())[0]["run.cat"][0] == 3:
            games.step(pack_commands([Command(13), None]))
    before = games.observe()
    assert unbatch_observations(before)[0]["run.cat"][3] == 2
    with pytest.raises(ValueError):
        games.start_boss_practice(np.array([0, 1], dtype=np.int32))
    for key in before:
        np.testing.assert_array_equal(before[key], games.observe()[key])


@pytest.mark.parametrize(
    "options",
    [
        {"small_blind_only": True},
        {"stop_after_ante": 0},
        {"decks": ("Green",)},
    ],
)
def test_incompatible_curricula_are_rejected(options):
    config = {"boss_dataset": FIXTURE, "decks": ("Red",)}
    config.update(options)
    with pytest.raises(ValueError, match="boss curriculum"):
        TrainingConfig(**config)


@pytest.mark.parametrize("boss_abilities", [False, True])
def test_evaluation_uses_holdout_and_rollouts_start_inside_boss(
    monkeypatch, boss_abilities
):
    torch.manual_seed(10)
    model = PairedPolicy(ModelConfig(16, 2, 1))
    episodes = collect_runs(
        model,
        [0, 1],
        [engine.Deck.Red] * 2,
        [engine.Stake.White] * 2,
        1,
        2,
        boss_dataset=FIXTURE,
        boss_abilities=boss_abilities,
        stochastic=False,
    )
    assert all(
        len(ep.transitions) == 1 and ep.end_reason == "horizon" for ep in episodes
    )
    assert all(ep.transitions[0].observation["blind.cat"][0] == 2 for ep in episodes)
    import simulation.training_evaluation as module

    original = module.collect_runs
    splits = []

    def collect(*args, **kwargs):
        splits.append((kwargs["boss_split"], kwargs["boss_abilities"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "collect_runs", collect)
    metrics = evaluate_model(
        model,
        2,
        0,
        1,
        decks=(engine.Deck.Red,),
        boss_dataset=FIXTURE,
        boss_abilities=boss_abilities,
    )
    assert splits == [("evaluation", boss_abilities)]
    assert metrics.truncations == 2 and metrics.win_rate == 0


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("boss_abilities", [False, True])
def test_training_entry_point_handles_corpus_workers_and_new_task_evaluation(
    tmp_path, workers, boss_abilities
):
    from dataclasses import replace

    from simulation.trainer import train
    from simulation.training_evaluation import CheckpointHistory, EvaluationMetrics
    from torch.optim import Adam

    torch.manual_seed(11)
    source_config = TrainingConfig(
        model=ModelConfig(16, 2, 1),
        decks=("Red",),
        checkpoint_path=str(tmp_path / "source.pt"),
    )
    model = PairedPolicy(source_config.model)
    CheckpointHistory(source_config).save(
        model,
        policy_optimizers(model, 1e-3),
        7,
        EvaluationMetrics(2, 0, 3, 0, 0, 0),
        freshly_evaluated=True,
    )
    source_bytes = Path(source_config.checkpoint_path).read_bytes()
    config = replace(
        source_config,
        boss_dataset=FIXTURE,
        boss_abilities=boss_abilities,
        resume_checkpoint=source_config.checkpoint_path,
        checkpoint_path=str(tmp_path / "boss.pt"),
        tensorboard_log_dir=str(tmp_path / "logs"),
        iterations=1,
        episodes_per_update=2,
        rollout_workers=workers,
        horizon=1,
        ppo_epochs=1,
        minibatch_size=2,
        evaluation_interval=1,
        evaluation_episodes=2,
    )
    train(config)
    checkpoint = torch.load(config.checkpoint_path, weights_only=True)
    assert checkpoint["iterations_completed"] == 8
    assert checkpoint["training_config"]["boss_abilities"] is boss_abilities
    assert checkpoint["training_config"]["boss_dataset"] == FIXTURE
    assert checkpoint["evaluation"]["truncations"] == 2
    assert checkpoint["best_evaluation"]["truncations"] == 2
    best = torch.load(tmp_path / "boss.best.pt", weights_only=True)
    assert best["iterations_completed"] == 7  # Preserve the initial baseline on ties.
    assert Path(source_config.checkpoint_path).read_bytes() == source_bytes


@pytest.mark.parametrize("batched", [False, True])
def test_boss_clear_keeps_win_reward_and_ends_before_shop_with_shaping(batched):
    if batched:
        env = BatchEnv([1], boss_dataset=FIXTURE)

        def step(command):
            return env.step(pack_commands([command])).results[0]
    else:
        env = GameEnv(boss_dataset=FIXTURE)
        env.reset(1)
        step = env.step
    first = step(Command(2, targets=(0, 1, 2, 3, 4)))
    assert first.accepted and first.reward == -15 and not first.terminated
    assert first.winning_hand_available
    last = step(Command(2, targets=(0, 1, 2, 3, 4)))
    assert last.accepted and last.reward == 75
    assert last.completed_blind_score == 888 and last.completed_blind_target == 600
    assert last.terminated and not last.truncated and last.end_reason == "win"
    assert last.observation["run.cat"][0] == 2
    with pytest.raises(RuntimeError, match="reset"):
        step(Command(12))


def test_boss_dataset_environment_path(monkeypatch):
    monkeypatch.setenv("BALATRO_BOSS_DATASET", FIXTURE)
    monkeypatch.setenv("BALATRO_DECKS", "Red")
    config = TrainingConfig.from_env()
    assert config.boss_dataset == FIXTURE and not config.small_blind_only


ABILITIES_FIXTURE = str(Path(__file__).parent / "fixtures/boss_abilities_entries.json")


@pytest.mark.parametrize("sample", [0, 1])
def test_enabled_abilities_match_normal_boss_selection_with_real_card_debuffs(sample):
    dataset = BossDataset(ABILITIES_FIXTURE)
    record = dataset.record(sample, "train")
    game = replay(record)
    Command(0, source=2).apply(game)
    expected = policy_observation(game.observe(), ())
    env = GameEnv(boss_dataset=ABILITIES_FIXTURE, boss_abilities=True)
    observation = env.reset(sample)
    for key in expected:
        np.testing.assert_array_equal(observation[key], expected[key], err_msg=key)
    assert not observation["blind.flags"][0]
    assert observation["hand.flags"][:, 1].any()
    neutral = GameEnv(boss_dataset=ABILITIES_FIXTURE)
    neutral_observation = neutral.reset(sample)
    assert neutral_observation["blind.flags"][0]
    assert not neutral_observation["hand.flags"][:, 1].any()
    np.testing.assert_array_equal(
        neutral_observation["jokers.cat"], observation["jokers.cat"]
    )


def test_enabled_batch_matches_single_and_preserves_other_slots_on_reset():
    env = BatchEnv([0, 1], boss_dataset=ABILITIES_FIXTURE, boss_abilities=True)
    for sample, observation in enumerate(env.snapshots):
        single = GameEnv(boss_dataset=ABILITIES_FIXTURE, boss_abilities=True)
        expected = single.reset(sample)
        for key in expected:
            np.testing.assert_array_equal(observation[key], expected[key], err_msg=key)
    other = {key: value.copy() for key, value in env.snapshots[1].items()}
    env.reset([0], [1])
    single = GameEnv(boss_dataset=ABILITIES_FIXTURE, boss_abilities=True)
    expected = single.reset(1)
    for key in expected:
        np.testing.assert_array_equal(env.snapshots[0][key], expected[key], err_msg=key)
        np.testing.assert_array_equal(env.snapshots[1][key], other[key], err_msg=key)


def test_real_manacle_reduces_hand_size_and_neutral_mode_does_not():
    enabled = GameEnv(boss_dataset=FIXTURE, boss_abilities=True)
    neutral = GameEnv(boss_dataset=FIXTURE, boss_abilities=False)
    active = enabled.reset(0)
    plain = neutral.reset(0)
    assert len(active["hand.present"]) == len(plain["hand.present"]) - 1
    assert not active["blind.flags"][0] and plain["blind.flags"][0]


def test_boss_abilities_setting_requires_dataset_and_parses_environment(monkeypatch):
    with pytest.raises(ValueError, match="requires a boss dataset"):
        TrainingConfig(boss_abilities=True)
    with pytest.raises(ValueError, match="requires a boss dataset"):
        GameEnv(boss_abilities=True)
    with pytest.raises(ValueError, match="requires a boss dataset"):
        BatchEnv([0], boss_abilities=True)
    monkeypatch.setenv("BALATRO_BOSS_DATASET", FIXTURE)
    monkeypatch.setenv("BALATRO_DECKS", "Red")
    monkeypatch.setenv("BALATRO_BOSS_ABILITIES", "true")
    assert TrainingConfig.from_env().boss_abilities
    monkeypatch.setenv("BALATRO_BOSS_ABILITIES", "false")
    assert not TrainingConfig.from_env().boss_abilities


@pytest.mark.parametrize("boss_abilities", [False, True])
def test_enabling_abilities_resets_neutral_evaluation_and_best_grade(
    tmp_path, boss_abilities
):
    from dataclasses import replace

    from simulation.trainer import train
    from simulation.training_evaluation import CheckpointHistory, EvaluationMetrics
    from torch.optim import Adam

    config = TrainingConfig(
        model=ModelConfig(16, 2, 1),
        decks=("Red",),
        boss_dataset=FIXTURE,
        checkpoint_path=str(tmp_path / "boss.pt"),
        tensorboard_log_dir=str(tmp_path / "logs"),
        iterations=1,
        episodes_per_update=1,
        horizon=1,
        ppo_epochs=1,
        minibatch_size=1,
        evaluation_interval=1,
        evaluation_episodes=1,
    )
    model = PairedPolicy(config.model)
    with torch.no_grad():
        model.policies["blind"].action_head.weight.zero_()
        model.policies["blind"].action_head.bias.fill_(-1000)
        model.policies["blind"].action_head.bias[3] = 1000  # Always discard: horizon=1 must cut off.
    CheckpointHistory(config).save(
        model,
        policy_optimizers(model, 1e-3),
        4,
        EvaluationMetrics(1, 0, 4, 0, 0, 0),
        freshly_evaluated=True,
    )
    old = torch.load(config.checkpoint_path, weights_only=True)
    del old["training_config"]["boss_abilities"]
    torch.save(old, config.checkpoint_path)
    train(
        replace(
            config,
            resume_checkpoint=config.checkpoint_path,
            boss_abilities=boss_abilities,
        )
    )
    checkpoint = torch.load(config.checkpoint_path, weights_only=True)
    best = torch.load(tmp_path / "boss.best.pt", weights_only=True)
    assert checkpoint["training_config"]["boss_abilities"] is boss_abilities
    assert checkpoint["evaluation"]["truncations"] == 1
    assert best["best_evaluation"]["truncations"] == int(boss_abilities)
    assert best["iterations_completed"] == 4


def test_extending_evaluation_adds_only_fresh_entries_and_preserves_old_corpus(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    import simulation.training_evaluation as evaluation
    from simulation import rollout
    from simulation.boss_curriculum import extend_evaluation_dataset

    source = tmp_path / "source.pt"
    source.write_bytes(b"test source model")
    original = Path(FIXTURE).read_bytes()
    monkeypatch.setattr(evaluation, "load_policy", lambda path: None)

    def collect(model, seeds, *args, **kwargs):
        episodes = []
        for seed in seeds:
            game = engine.new(seed)
            steps = []
            for blind in [0, 1]:
                command = Command(1, source=blind)
                steps.append(
                    SimpleNamespace(
                        accepted=True,
                        trace=SimpleNamespace(command=command),
                        observation=game.observe(),
                    )
                )
                command.apply(game)
                while game.decision_point == 3:
                    command = Command(13)
                    steps.append(
                        SimpleNamespace(
                            accepted=True,
                            trace=SimpleNamespace(command=command),
                            observation=game.observe(),
                        )
                    )
                    command.apply(game)
            steps.append(
                SimpleNamespace(
                    accepted=True,
                    trace=SimpleNamespace(command=Command(0, source=2)),
                    observation=game.observe(),
                )
            )
            episodes.append(SimpleNamespace(transitions=steps, end_reason="loss"))
        return episodes

    monkeypatch.setattr(rollout, "collect_runs", collect)
    path = tmp_path / "extended.json"
    result = extend_evaluation_dataset(
        source, FIXTURE, path, size=3, seed=9800000, max_games=32
    )
    old = json.loads(original)
    assert result["splits"]["train"] == old["splits"]["train"]
    assert result["splits"]["evaluation"][:1] == old["splits"]["evaluation"]
    assert len(result["splits"]["evaluation"]) == 3
    assert Path(FIXTURE).read_bytes() == original
    dataset = BossDataset(path)
    assert dataset.game(1, "evaluation").blind_target == 600
    with pytest.raises(FileExistsError):
        extend_evaluation_dataset(source, FIXTURE, path, size=3, seed=9800000)
    with pytest.raises(ValueError, match="overlaps"):
        extend_evaluation_dataset(
            source,
            FIXTURE,
            tmp_path / "bad.json",
            size=3,
            seed=old["splits"]["train"][0]["seed"],
        )
