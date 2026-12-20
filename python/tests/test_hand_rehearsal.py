from conftest import paired_fixture
from simulation.agent import policy_optimizers
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from simulation.decoder import ActionTrace, Command
from simulation.env import GameEnv
from simulation.hand_rehearsal import (
    BossReplayEntry,
    HandRehearsal,
    format_rehearsal_summary,
)
from simulation.policy import GamePolicy, ModelConfig
from simulation.rollout import Episode, Transition
from simulation.training_config import TrainingConfig
from simulation.training_evaluation import (
    CheckpointHistory,
    EvaluationMetrics,
    load_checkpoint,
    load_policy,
)
from torch.optim import Adam

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module", autouse=True)
def single_threaded():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def model():
    torch.manual_seed(91)
    return GamePolicy(ModelConfig(16, 2, 1, use_hand_head=True))


@pytest.fixture
def config(tmp_path, model):
    return TrainingConfig(
        model=model.config,
        decks=("Red",),
        hand_rehearsal_interval=25,
        hand_rehearsal_capacity=25,
        checkpoint_path=str(tmp_path / "ante.pt"),
        tensorboard_log_dir=str(tmp_path / "logs"),
    )


def recorded_episode(corpus="winning_hand_entries.json", sample=0, enter_boss=True):
    record = json.loads((FIXTURES / corpus).read_text())["splits"]["train"][sample]
    env = GameEnv(stop_after_ante=1)
    observation = env.reset(record["seed"])
    transitions = []
    commands = [
        Command(
            c["kind"],
            c["source"],
            tuple(c["targets"]) if c["targets"] is not None else None,
            tuple(c["order"]) if c["order"] is not None else None,
        )
        for c in record["commands"]
    ]
    if enter_boss:
        commands.append(Command(0, source=2))
    for command in commands:
        result = env.step(command)
        assert result.accepted
        transitions.append(
            Transition(
                observation,
                result.observation,
                ActionTrace(command, (), True),
                0.0,
                0.0,
                result.reward,
                True,
                result.terminated,
                result.truncated,
                None,
                result.completed_blind_score,
                result.completed_blind_target,
            )
        )
        observation = result.observation
    if enter_boss and observation["action_kinds"][3]:
        # Retain a real later decision too, rather than only the initial deal.
        command = Command(3, targets=(0,))
        result = env.step(command)
        assert result.accepted
        transitions.append(
            Transition(
                observation,
                result.observation,
                ActionTrace(command, (), True),
                0.0,
                0.0,
                result.reward,
                True,
                result.terminated,
                result.truncated,
                None,
                result.completed_blind_score,
                result.completed_blind_target,
            )
        )
    episode = Episode(tuple(transitions), 0.0, result.end_reason, env.accepted_commands)
    return episode, record, env


def test_capture_and_replay_preserve_purchased_jokers_deck_and_actual_boss(
    config, model
):
    episode, record, env = recorded_episode()
    before = {k: v.copy() for k, v in env.game.observe().items()}
    rehearsal = HandRehearsal(model, config)
    assert rehearsal.capture([episode], [record["seed"]], ["Red"], ["White"]) == 1
    entry = rehearsal.entries[0]
    questions, skipped = entry.questions()
    assert skipped == 0 and len(questions) == 2
    boss_start = next(
        t.next_observation
        for t in episode.transitions
        if t.trace.command == Command(0, source=2)
    )
    assert len(boss_start["jokers.present"]) > 0
    for name in (
        "jokers.cat",
        "joker_values.num",
        "deck_catalogue.cat",
        "deck_multiplicity",
        "poker_hand_counts",
        "blind.cat",
        "blind.flags",
        "hand.flags",
        "hand.cat",
    ):
        np.testing.assert_array_equal(questions[0].observation[name], boss_start[name])
    np.testing.assert_array_equal(
        questions[-1].observation["hand.cat"], before["hand.cat"]
    )
    labels = env.game.certain_hand_scores()
    assert questions[-1].scores == tuple(x["score"] for x in labels)
    for key, value in before.items():
        np.testing.assert_array_equal(value, env.game.observe()[key])


def test_replay_respects_psychic_non_scoring_small_plays(config, model):
    episode, record, _ = recorded_episode("winning_hand_entries.json", sample=1)
    entry = BossReplayEntry.entries_from_episode(episode, record["seed"], "Red", "White")[0]
    questions, _ = entry.questions()
    assert questions and int(questions[0].observation["blind.cat"][1]) == 9
    for question in questions:
        assert all(
            score == 0
            for targets, score in zip(question.targets, question.scores)
            if len(targets) < 5
        )
        assert any(
            score > 0
            for targets, score in zip(question.targets, question.scores)
            if len(targets) == 5
        )


def test_buffer_keeps_last_25_entries_in_training_game_order(config, model):
    episode, record, _ = recorded_episode()
    entry = BossReplayEntry.entries_from_episode(episode, record["seed"], "Red", "White")[0]
    rehearsal = HandRehearsal(model, config)
    # A prepopulated valid buffer must discard its oldest entries on new capture.
    rehearsal.entries.extend(replace(entry, seed=i) for i in range(25))
    rehearsal.capture(
        [episode, episode], [record["seed"], record["seed"]], ["Red"] * 2, ["White"] * 2
    )
    assert len(rehearsal.entries) == 25
    assert [e.seed for e in list(rehearsal.entries)[:23]] == list(range(2, 25))
    assert list(rehearsal.entries)[-1].seed == record["seed"]
    rehearsal.save_buffer(config.checkpoint_path, 25)
    payload = json.loads(
        Path(config.checkpoint_path).with_suffix(".boss-replay.json").read_text()
    )
    assert len(payload["entries"]) == 25 and payload["training_iteration"] == 25
    assert payload["entries"][-1]["entry_commands"][-1]["source"] == 2


def test_runs_without_boss_entries_and_mismatched_metadata(config, model):
    rehearsal = HandRehearsal(model, config)
    episode, record, _ = recorded_episode(enter_boss=False)
    assert rehearsal.capture([episode], [record["seed"]], ["Red"], ["White"]) == 0
    metrics = rehearsal.run(model, 25)
    assert metrics["updates"] == 0 and metrics["practice_questions"] == 0
    assert "No scoreable training" in format_rehearsal_summary(25, metrics)
    with pytest.raises(ValueError, match="metadata"):
        rehearsal.capture([episode], [], ["Red"], ["White"])


def test_five_supervised_updates_change_same_model_without_touching_actor_heads(
    config, model
):
    rehearsal = HandRehearsal(model, config)
    episode, record, _ = recorded_episode()
    rehearsal.capture([episode], [record["seed"]], ["Red"], ["White"])
    before = {k: v.clone() for k, v in model.state_dict().items()}
    metrics = rehearsal.run(model, 25)
    assert metrics["updates"] == 5 and rehearsal.updates_completed == 5
    assert metrics["practice_questions"] == 1
    assert not torch.equal(
        before["hand_head.head.0.weight"], model.hand_head.head[0].weight
    )
    assert not torch.equal(
        before["attention.0.linear1.weight"], model.attention[0].linear1.weight
    )
    torch.testing.assert_close(before["action_head.weight"], model.action_head.weight)
    torch.testing.assert_close(before["value_head.weight"], model.value_head.weight)
    assert sum(isinstance(m, GamePolicy) for m in model.modules()) == 1
    assert all(p.requires_grad for p in model.parameters())
    assert (
        not rehearsal.due(24)
        and rehearsal.due(25)
        and not rehearsal.due(26)
        and rehearsal.due(50)
    )


def test_unknown_scores_are_skipped_instead_of_fabricated(config, model, monkeypatch):
    import simulation.hand_rehearsal as module

    episode, record, _ = recorded_episode()
    rehearsal = HandRehearsal(model, config)
    rehearsal.capture([episode], [record["seed"]], ["Red"], ["White"])
    monkeypatch.setattr(module, "question_from_game", lambda *args: None)
    metrics = rehearsal.run(model, 25)
    assert metrics["uncertain_states"] == 2 and metrics["updates"] == 0


def test_bad_replay_digest_fails_without_training(config, model):
    episode, record, _ = recorded_episode()
    entry = BossReplayEntry.entries_from_episode(episode, record["seed"], "Red", "White")[0]
    with pytest.raises(ValueError, match="recorded entry"):
        replace(entry, entry_digest="invalid").questions()


def test_checkpoint_roundtrip_restores_buffer_optimizer_and_practice_progress(
    config, model
):
    rehearsal = HandRehearsal(model, config)
    episode, record, _ = recorded_episode()
    rehearsal.capture([episode], [record["seed"]], ["Red"], ["White"])
    rehearsal.run(model, 25)
    state = rehearsal.state_dict()
    history = CheckpointHistory(config)
    grade = EvaluationMetrics(4, 0.0, 3.0, 1, 0, 0)
    pair = paired_fixture(model)
    history.save(
        pair,
        policy_optimizers(pair, 1e-3),
        25,
        grade,
        freshly_evaluated=True,
        snapshot=True,
        hand_rehearsal_state=state,
    )
    for path in (
        Path(config.checkpoint_path),
        history.best_path,
        Path(config.checkpoint_path).parent / "checkpoints/ante.iter_000025.pt",
    ):
        restored = load_policy(path)
        checkpoint = load_checkpoint(path, restored)
        resumed = HandRehearsal(
            restored.policies["blind"],
            replace(config, resume_optimizer=True),
            checkpoint.hand_rehearsal_state,
        )
        assert resumed.updates_completed == 5
        assert [e.to_state() for e in resumed.entries] == [
            e.to_state() for e in rehearsal.entries
        ]
        for key, value in rehearsal.optimizer.state_dict()["state"].items():
            torch.testing.assert_close(
                value["exp_avg"],
                resumed.optimizer.state_dict()["state"][key]["exp_avg"],
            )
    rehearsal.run(model, 50)
    resumed.run(restored.policies["blind"], 50)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, restored.policies["blind"].state_dict()[key], rtol=0, atol=0)


@pytest.mark.parametrize(
    "field,value",
    [
        ("hand_rehearsal_interval", -1),
        ("hand_rehearsal_updates", 0),
        ("hand_rehearsal_capacity", 0),
        ("hand_rehearsal_batch_size", 0),
    ],
)
def test_invalid_rehearsal_configuration(config, field, value):
    with pytest.raises(ValueError, match=field):
        replace(config, **{field: value})


def test_rehearsal_requires_full_ante_and_a_shared_hand_head(config):
    for changes in (
        {"small_blind_only": True},
        {"boss_dataset": "unneeded.json"},
        {"model": ModelConfig(16, 2, 1)},
        {"stop_after_ante": 0},
    ):
        with pytest.raises(ValueError, match="hand rehearsal"):
            replace(config, **changes)


def test_trainer_rehearses_at_25_keeps_last_25_training_entries_and_resumes(
    config, model, monkeypatch, capsys
):
    import simulation.trainer as module
    from simulation.ppo import PPOUpdateMetrics
    from simulation.training_evaluation import save_checkpoint

    # Skip the first two blinds so every short seeded rollout reaches a boss.
    # All rollouts and replay labels still use the real public game APIs.
    with torch.no_grad():
        model.action_head.weight.zero_()
        model.action_head.bias.fill_(-10000)
        for kind, priority in ((1, 10000), (0, 9000), (2, 8000), (13, 7000)):
            model.action_head.bias[kind] = priority
    source = Path(config.checkpoint_path).with_name("source.pt")
    pair = paired_fixture(model)
    save_checkpoint(source, pair, policy_optimizers(pair, 1e-3), 0, None, config)
    run = replace(
        config,
        iterations=26,
        episodes_per_update=1,
        rollout_batch_size=1,
        horizon=100,
        ppo_epochs=1,
        checkpoint_interval=0,
        evaluation_interval=25,
        evaluation_episodes=1,
        resume_checkpoint=str(source),
    )
    monkeypatch.setattr(
        module, "update_policy", lambda *args: PPOUpdateMetrics(0.0, 0.0, 0.0, 1)
    )
    module.train(run)
    checkpoint = torch.load(run.checkpoint_path, weights_only=True)
    state = checkpoint["hand_rehearsal"]
    assert checkpoint["iterations_completed"] == 26 and state["updates_completed"] == 5
    assert [e["seed"] for e in state["entries"]] == list(
        range(run.seed + 1, run.seed + 26)
    )
    assert run.evaluation_seed not in {e["seed"] for e in state["entries"]}
    assert len(state["heldout_entries"]) == 1
    fixed_holdout = state["heldout_entries"]
    saved = json.loads(
        Path(run.checkpoint_path).with_suffix(".boss-replay.json").read_text()
    )
    assert saved["training_iteration"] == 26 and len(saved["entries"]) == 25
    lines = [
        line
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("Hand rehearsal |")
    ]
    assert (
        len(lines) == 1 and "Iteration: 25 | Updates: 5 | Boss queue: 25/25" in lines[0]
    )
    module.train(
        replace(
            run,
            iterations=24,
            resume_checkpoint=run.checkpoint_path,
            resume_optimizer=True,
        )
    )
    checkpoint = torch.load(run.checkpoint_path, weights_only=True)
    assert checkpoint["iterations_completed"] == 50
    assert checkpoint["hand_rehearsal"]["updates_completed"] == 10
    assert checkpoint["hand_rehearsal"]["heldout_entries"] == fixed_holdout
    assert [e["seed"] for e in checkpoint["hand_rehearsal"]["entries"]] == list(
        range(run.seed + 25, run.seed + 50)
    )
    lines = [
        line
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("Hand rehearsal |")
    ]
    assert len(lines) == 1 and "Iteration: 50 | Updates: 5" in lines[0]


def test_rehearsal_environment_configuration(monkeypatch):
    monkeypatch.setenv("BALATRO_MODEL_USE_HAND_HEAD", "true")
    for suffix, value in (
        ("INTERVAL", 25),
        ("UPDATES", 5),
        ("CAPACITY", 25),
        ("BATCH_SIZE", 32),
    ):
        monkeypatch.setenv("BALATRO_HAND_REHEARSAL_" + suffix, str(value))
    config = TrainingConfig.from_env()
    assert (
        config.hand_rehearsal_interval,
        config.hand_rehearsal_updates,
        config.hand_rehearsal_capacity,
        config.hand_rehearsal_batch_size,
    ) == (25, 5, 25, 32)


def test_interrupted_rehearsal_resumes_remaining_updates_on_same_model(
    config, model, monkeypatch
):
    import simulation.hand_rehearsal as module

    episode, record, _ = recorded_episode()
    rehearsal = HandRehearsal(model, config)
    rehearsal.capture([episode], [record["seed"]], ["Red"], ["White"])
    original_update = module.update_practice
    calls = 0

    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise KeyboardInterrupt
        return original_update(*args, **kwargs)

    monkeypatch.setattr(module, "update_practice", interrupted)
    with pytest.raises(KeyboardInterrupt):
        rehearsal.run(model, 25)
    assert rehearsal.updates_completed == 2 and rehearsal.pending_iteration == 25
    state = rehearsal.state_dict()
    assert state["pending_updates_remaining"] == 3
    resumed = HandRehearsal(model, replace(config, resume_optimizer=True), state)
    monkeypatch.setattr(module, "update_practice", original_update)
    metrics = resumed.run(model, 25)
    assert metrics["updates"] == 3 and resumed.updates_completed == 5
    assert resumed.pending_iteration is None and resumed.pending_updates_remaining == 0
    reset = HandRehearsal(model, config, resumed.state_dict())
    assert not reset.optimizer.state and len(reset.entries) == 1
    assert reset.updates_completed == 5


def test_trainer_completes_pending_rehearsal_before_next_ppo_iteration(
    config, model, monkeypatch
):
    import simulation.hand_rehearsal as module
    from simulation import trainer
    from simulation.ppo import PPOUpdateMetrics
    from simulation.training_evaluation import save_checkpoint

    episode, record, _ = recorded_episode()
    rehearsal = HandRehearsal(model, config)
    rehearsal.capture([episode], [record["seed"]], ["Red"], ["White"])
    original_update = module.update_practice

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(module, "update_practice", interrupted)
    with pytest.raises(KeyboardInterrupt):
        rehearsal.run(model, 25)
    # PPO 25 already ran; iteration 25 is committed only after its practice completes.
    source = Path(config.checkpoint_path).with_name("interrupted.pt")
    pair = paired_fixture(model)
    save_checkpoint(
        source,
        pair,
        policy_optimizers(pair, 1e-3),
        24,
        None,
        config,
        hand_rehearsal_state=rehearsal.state_dict(),
    )
    monkeypatch.setattr(module, "update_practice", original_update)
    seen = []

    def update(*args):
        seen.append(1)
        return PPOUpdateMetrics(0.0, 0.0, 0.0, 1)

    monkeypatch.setattr(trainer, "update_policy", update)
    trainer.train(
        replace(
            config,
            iterations=2,
            episodes_per_update=1,
            horizon=2,
            evaluation_episodes=1,
            evaluation_interval=100,
            resume_checkpoint=str(source),
            resume_optimizer=True,
        )
    )
    final = torch.load(config.checkpoint_path, weights_only=True)
    assert final["iterations_completed"] == 26 and len(seen) == 1
    assert final["hand_rehearsal"]["updates_completed"] == 5
    assert final["hand_rehearsal"]["pending_iteration"] is None


def heldout_rehearsal(model, config):
    training, training_record, _ = recorded_episode()
    evaluation, evaluation_record, _ = recorded_episode(sample=1)
    config = replace(
        config, evaluation_seed=evaluation_record["seed"], evaluation_episodes=1
    )
    rehearsal = HandRehearsal(model, config)
    rehearsal.capture([training], [training_record["seed"]], ["Red"], ["White"])
    rehearsal.capture_evaluation([BossReplayEntry.entries_from_episode(
        evaluation, config.evaluation_seed, "Red", "White"
    )])
    return rehearsal, config, training_record, evaluation_record


def test_heldout_hands_are_measured_and_never_passed_to_training(
    config, model, monkeypatch
):
    import simulation.hand_rehearsal as module

    rehearsal, _, train_record, held_record = heldout_rehearsal(model, config)
    seen = []
    original = module.update_practice

    def update(model, optimizer, questions, max_norm):
        seen.extend(q.source_seed for q in questions)
        assert all(q.source_seed == train_record["seed"] for q in questions)
        return original(model, optimizer, questions, max_norm)

    monkeypatch.setattr(module, "update_practice", update)
    metrics = rehearsal.run(model, 25)
    assert seen and held_record["seed"] not in seen
    assert metrics["heldout_questions"] == 2 and metrics["heldout_boss_entries"] == 1
    assert 0 <= metrics["heldout_accuracy_after"] <= 1
    text = format_rehearsal_summary(25, metrics)
    assert "Practice sample:" in text and "Held-out score recognition:" in text
    assert "Buffer best hand:" not in text


def test_perfect_practice_is_not_reported_as_perfect_heldout(
    config, model, monkeypatch
):
    import simulation.hand_rehearsal as module

    rehearsal, _, train_record, _ = heldout_rehearsal(model, config)

    def grade(model, questions):
        training = questions[0].source_seed == train_record["seed"]
        return {
            "accuracy": 1.0 if training else 0.25,
            "score_quality": 1.0 if training else 0.5,
            "policy_best_hand_rate": 0.5,
        }

    monkeypatch.setattr(module, "evaluate_practice", grade)
    metrics = rehearsal.run(model, 25)
    text = format_rehearsal_summary(25, metrics)
    assert "Practice sample: 100.0% -> 100.0%" in text
    assert "Held-out score recognition: 25.0% -> 25.0%" in text


def test_training_sources_cannot_enter_holdout_or_ppo(config, model):
    rehearsal, config, _, held_record = heldout_rehearsal(model, config)
    episode, _, _ = recorded_episode(sample=1)
    original = list(rehearsal.entries)
    with pytest.raises(ValueError, match="cannot enter PPO"):
        rehearsal.capture([episode], [held_record["seed"]], ["Red"], ["White"])
    assert list(rehearsal.entries) == original
    # Reservation also covers evaluation games which never reached a boss.
    reserved = replace(config, evaluation_seed=3, evaluation_episodes=4)
    buffer = HandRehearsal(model, reserved)
    with pytest.raises(ValueError, match="cannot enter PPO"):
        buffer.capture([episode], [4], ["Red"], ["White"])


def test_heldout_set_is_fixed_and_survives_checkpoint_state(config, model):
    rehearsal, config, _, _ = heldout_rehearsal(model, config)
    original = [e.to_state() for e in rehearsal.heldout_entries]
    original_questions, _ = rehearsal._heldout_sample()
    # Re-evaluating the same source never swaps in different policy trajectories.
    episode, _, _ = recorded_episode(sample=1)
    rehearsal.capture_evaluation([BossReplayEntry.entries_from_episode(
        episode, config.evaluation_seed, "Red", "White"
    )])
    assert [e.to_state() for e in rehearsal.heldout_entries] == original
    restored = HandRehearsal(
        model, replace(config, resume_optimizer=True), rehearsal.state_dict()
    )
    assert [e.to_state() for e in restored.heldout_entries] == original
    restored_questions, _ = restored._heldout_sample()
    assert [(q.source_seed, q.variant, q.scores) for q in original_questions] == [
        (q.source_seed, q.variant, q.scores) for q in restored_questions
    ]


def test_large_fifo_queue_and_old_checkpoint_migration(config, model):
    episode, record, _ = recorded_episode()
    old = HandRehearsal(model, config)
    old.capture([episode], [record["seed"]], ["Red"], ["White"])
    state = old.state_dict()
    state["version"] = 1
    state.pop("heldout_entries")
    expanded = HandRehearsal(
        model, replace(config, hand_rehearsal_capacity=2500), state
    )
    assert expanded.entries.maxlen == 2500 and len(expanded.entries) == 1
    entry = expanded.entries[0]
    expanded.entries.extend(replace(entry, seed=i) for i in range(2501))
    assert len(expanded.entries) == 2500
    assert expanded.entries[0].seed == 1 and expanded.entries[-1].seed == 2500
    assert expanded.state_dict()["version"] == 3 and not expanded.heldout_entries


def test_sampling_visits_large_pool_without_materializing_all_labels(
    config, model, monkeypatch
):
    from simulation.hand_ranking_data import HandQuestion

    episode, record, _ = recorded_episode()
    entry = BossReplayEntry.entries_from_episode(episode, record["seed"], "Red", "White")[0]
    rehearsal = HandRehearsal(model, replace(config, hand_rehearsal_capacity=2500))
    rehearsal.entries.extend(replace(entry, seed=i) for i in range(2500))
    calls = []

    def questions(e):
        calls.append(e.seed)
        return [HandQuestion({}, ((0,),), (10,), e.seed, 0)], 0

    monkeypatch.setattr(BossReplayEntry, "questions", questions)
    examined = {}
    import numpy as np

    batch = rehearsal._sample_questions(32, np.random.default_rng(92), examined)
    assert len(batch) == 32 and len(calls) == 32
    assert len({q.source_seed for q in batch}) == 32
    assert any(q.source_seed > 1000 for q in batch)
    for seed in range(100):
        rehearsal._questions(replace(entry, seed=seed))
    assert len(rehearsal._question_cache) <= 64


def test_empty_heldout_is_unavailable_not_zero_accuracy(config, model):
    rehearsal = HandRehearsal(model, config)
    episode, record, _ = recorded_episode()
    rehearsal.capture([episode], [record["seed"]], ["Red"], ["White"])
    metrics = rehearsal.run(model, 25)
    assert "heldout_accuracy_after" not in metrics
    assert "Held-out score recognition: unavailable" in format_rehearsal_summary(25, metrics)


def test_rehearsal_follows_policy_play_to_the_next_draw(config, model):
    episode, record, env = recorded_episode()
    before = env.game.observe()
    command = Command(2, targets=(0,))
    result = env.step(command)
    assert result.accepted and not result.terminated
    step = replace(
        episode.transitions[-1], observation=before,
        next_observation=result.observation, trace=ActionTrace(command, (), True),
        reward=result.reward, terminated=result.terminated, truncated=result.truncated,
    )
    episode = replace(episode, transitions=(*episode.transitions, step))
    rehearsal = HandRehearsal(model, config)
    rehearsal.capture([episode], [record["seed"]], ["Red"], ["White"])
    questions, skipped = rehearsal.entries[0].questions()
    assert skipped == 0 and len(questions) == 3
    np.testing.assert_array_equal(questions[-1].observation["hand.cat"], result.observation["hand.cat"])
    assert int(questions[-1].observation["blind.counts"][0]) == int(before["blind.counts"][0]) - 1


def test_old_ranking_optimizer_is_reset_but_model_and_replay_survive(config, model):
    episode, record, _ = recorded_episode()
    old = HandRehearsal(model, config)
    old.capture([episode], [record["seed"]], ["Red"], ["White"])
    # Simulate momentum from the previous objective on the action-output row.
    model.hand_head.head[-1].weight.sum().backward()
    old.optimizer.step()
    state = old.state_dict()
    state["version"] = 2
    assert state["optimizer_state_dict"]["state"]
    weights = {k: v.clone() for k, v in model.state_dict().items()}
    restored = HandRehearsal(model, replace(config, resume_optimizer=True), state)
    assert not restored.optimizer.state
    assert restored.entries[0] == old.entries[0]
    for key, value in weights.items():
        torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
    actor_row = model.hand_head.head[-1].weight[0].detach().clone()
    restored.run(model, 25)
    torch.testing.assert_close(model.hand_head.head[-1].weight[0], actor_row, rtol=0, atol=0)
    resumed = HandRehearsal(model, replace(config, resume_optimizer=True), restored.state_dict())
    assert resumed.optimizer.state and resumed.state_dict()["version"] == 3


def test_trainer_rejects_training_seed_overlap_with_evaluation(config):
    from simulation.trainer import train

    with pytest.raises(ValueError, match="training seed range overlaps"):
        train(
            replace(
                config,
                iterations=2,
                episodes_per_update=2,
                evaluation_seed=config.seed + 1,
                evaluation_episodes=1,
            )
        )
    assert not Path(config.checkpoint_path).exists()


def test_loaded_queue_cannot_include_saved_heldout_sources(config, model):
    rehearsal, config, _, _ = heldout_rehearsal(model, config)
    state = rehearsal.state_dict()
    state["entries"].append(state["heldout_entries"][0])
    with pytest.raises(ValueError, match="cannot enter PPO"):
        HandRehearsal(model, config, state)


def test_heldout_question_limit_and_unknown_label_accounting(config, model):
    rehearsal, config, _, _ = heldout_rehearsal(model, config)
    limited = HandRehearsal(
        model,
        replace(config, hand_rehearsal_evaluation_questions=1),
        rehearsal.state_dict(),
    )
    sample, skipped = limited._heldout_sample()
    assert len(sample) == 1 and skipped == 0
    restored = HandRehearsal(
        model,
        replace(config, hand_rehearsal_evaluation_questions=1),
        limited.state_dict(),
    )
    other, _ = restored._heldout_sample()
    assert (sample[0].source_seed, sample[0].variant) == (
        other[0].source_seed,
        other[0].variant,
    )

    for seed in range(10):
        resumed = HandRehearsal(
            model,
            replace(config, seed=seed, hand_rehearsal_evaluation_questions=1),
            limited.state_dict(),
        )
        fixed, _ = resumed._heldout_sample()
        assert (fixed[0].source_seed, fixed[0].variant) == (
            sample[0].source_seed,
            sample[0].variant,
        )


@pytest.mark.parametrize(
    "field", ["hand_rehearsal_holdout_capacity", "hand_rehearsal_evaluation_questions"]
)
def test_hand_holdout_configuration_requires_positive_counts(config, field):
    with pytest.raises(ValueError, match=field):
        replace(config, **{field: 0})


def test_ante_two_rehearsal_captures_each_boss_and_stops_at_its_end(config, model, monkeypatch):
    import balatro_engine as engine
    from simulation.hand_ranking import legal_hand_targets
    from simulation.reward import ANTE2_REWARDS

    env = GameEnv(deck=engine.Deck.Checkered, stop_after_ante=2, rewards=ANTE2_REWARDS)
    observation = env.reset(0)
    transitions = []

    def step(command):
        nonlocal observation
        result = env.step(command)
        assert result.accepted
        transitions.append(
            Transition(
                observation, result.observation, ActionTrace(command, (), True),
                0.0, 0.0, result.reward, True, result.terminated, result.truncated,
                None, result.completed_blind_score, result.completed_blind_target,
            )
        )
        observation = result.observation
        return result

    # Established seeded flush route clears the complete first ante.
    for command in [
        Command(0, source=0),
        Command(2, targets=(0, 1, 4, 5, 6)),
        Command(2, targets=(0, 1, 3, 6, 7)),
        Command(12), Command(0, source=1),
        Command(2, targets=(0, 1, 3, 4, 7)),
        Command(2, targets=(0, 1, 2, 3, 5)),
        Command(12), Command(0, source=2),
        Command(3, targets=(1, 2, 3, 6)),
        Command(2, targets=(0, 1, 2, 3, 4)),
        Command(2, targets=(1, 2, 3, 4, 6)),
    ]:
        result = step(command)
    assert result.reward == 10 and not env.done
    for command in [Command(12), Command(1, source=0), Command(1, source=1), Command(0, source=2)]:
        step(command)
    assert observation["run.counts"][0] == 2
    while not env.done:
        scores = env.game.certain_hand_scores()
        targets = (
            tuple(max(scores, key=lambda s: s["score"])["targets"])
            if scores else legal_hand_targets(env.game)[0]
        )
        result = step(Command(2, targets=targets))
    episode = Episode(tuple(transitions), 0.0, result.end_reason, env.accepted_commands)
    stage = replace(config, stop_after_ante=2, decks=("Checkered",))
    rehearsal = HandRehearsal(model, stage)
    assert rehearsal.capture([episode], [0], ["Checkered"], ["White"]) == 2
    entries = list(rehearsal.entries)
    for ante, entry in enumerate(entries, 1):
        questions, _ = entry.questions()
        assert questions
        assert all(q.observation["blind.cat"][0] == 2 for q in questions)
        assert all(q.observation["run.counts"][0] == ante for q in questions)
        assert not any(c.kind in (0, 1, 12) for c in entry.boss_commands)
    assert len(entries[1].entry_commands) > len(entries[0].entry_commands)
    for capacity in (1, 2):
        holdout = HandRehearsal(model, replace(
            stage, evaluation_seed=0, evaluation_episodes=1,
            hand_rehearsal_holdout_capacity=capacity,
        ))
        holdout.capture_evaluation([entries])
        assert len(holdout.heldout_entries) == capacity
    from simulation.training_evaluation import evaluate_model
    monkeypatch.setattr("simulation.training_evaluation.collect_runs", lambda *a, **kw: [episode])
    evaluation = evaluate_model(None, 1, 0, 100, stop_after_ante=2)
    assert evaluation.ante1_clear_rate == 1.0
    assert evaluation.win_rate == (1.0 if result.end_reason == "win" else 0.0)


def test_new_ante_target_refreshes_holdout_and_preserves_training_replay(config, model):
    from simulation.trainer import train
    from simulation.training_evaluation import save_checkpoint

    rehearsal, source, _, _ = heldout_rehearsal(model, config)
    pair = paired_fixture(model)
    save_checkpoint(
        source.checkpoint_path, pair, policy_optimizers(pair, 1e-3), 0, None, source,
        hand_rehearsal_state=rehearsal.state_dict(),
    )
    original = Path(source.checkpoint_path).read_bytes()
    destination = replace(
        source, stop_after_ante=2, iterations=1, horizon=1, episodes_per_update=1,
        ppo_epochs=1, evaluation_interval=1,
        resume_checkpoint=source.checkpoint_path,
        checkpoint_path=str(Path(source.checkpoint_path).with_name("ante2.pt")),
        tensorboard_log_dir=str(Path(source.tensorboard_log_dir).with_name("ante2_logs")),
    )
    train(destination)
    saved = torch.load(destination.checkpoint_path, weights_only=True)
    assert saved["hand_rehearsal"]["heldout_entries"] == []
    assert saved["hand_rehearsal"]["entries"] == rehearsal.state_dict()["entries"]
    assert Path(source.checkpoint_path).read_bytes() == original


def test_rehearsal_learning_rate_on_creation_and_resume(config, model, monkeypatch):
    monkeypatch.setenv("BALATRO_HAND_REHEARSAL_LEARNING_RATE", "0.0001")
    rate = TrainingConfig.from_env().hand_rehearsal_learning_rate
    assert rate == 0.0001
    config = replace(config, learning_rate=0.0003, hand_rehearsal_learning_rate=rate)
    initial = HandRehearsal(model, config)
    assert initial.optimizer.param_groups[0]["lr"] == 0.0001
    state = initial.state_dict()
    state["optimizer_state_dict"]["param_groups"][0]["lr"] = 0.0005
    resumed = HandRehearsal(model, replace(config, resume_optimizer=True), state)
    assert resumed.optimizer.param_groups[0]["lr"] == 0.0001
    monkeypatch.setenv("BALATRO_HAND_REHEARSAL_LEARNING_RATE", "")
    assert TrainingConfig.from_env().hand_rehearsal_learning_rate is None
    shared = HandRehearsal(model, replace(config, hand_rehearsal_learning_rate=None))
    assert shared.optimizer.param_groups[0]["lr"] == 0.0003


@pytest.mark.parametrize("rate", [0, -0.01, float("nan"), float("inf")])
def test_invalid_rehearsal_learning_rate(rate):
    with pytest.raises(ValueError, match="hand_rehearsal_learning_rate"):
        TrainingConfig(hand_rehearsal_learning_rate=rate)
