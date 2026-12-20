from conftest import paired_fixture
from simulation.agent import policy_optimizers
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from simulation.boss_curriculum import BossDataset
from simulation.hand_practice import (
    HandPracticeConfig,
    _training_batch,
    evaluate_practice,
    load_practice,
    train_hand_practice,
    update_practice,
)
from simulation.hand_ranking import (
    CandidatePredictions,
    legal_hand_targets,
    score_prediction_loss,
)
from simulation.hand_ranking_data import (
    collect_questions,
    load_questions,
    question_metadata,
    save_questions,
)
from simulation.policy import GamePolicy, ModelConfig
from simulation.training_config import TrainingConfig
from simulation.training_evaluation import save_checkpoint
from torch.optim import SGD, Adam

import balatro_engine as engine

FIXTURE = str(Path(__file__).parent / "fixtures/winning_hand_entries.json")


@pytest.fixture(scope="module", autouse=True)
def single_threaded():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def questions():
    return collect_questions(FIXTURE, variants=2, seed=93)


@pytest.fixture
def setup(tmp_path):
    torch.manual_seed(93)
    encoder = GamePolicy(ModelConfig(16, 2, 1, use_hand_head=True))
    source = tmp_path / "source.pt"
    pair = paired_fixture(encoder)
    save_checkpoint(
        source,
        pair,
        policy_optimizers(pair, 1e-3),
        10,
        None,
        TrainingConfig(model=encoder.config),
    )
    config = HandPracticeConfig(
        source_checkpoint=str(source),
        boss_dataset=FIXTURE,
        questions_path=str(tmp_path / "questions.pt"),
        checkpoint_path=str(tmp_path / "ranker.pt"),
        tensorboard_log_dir=str(tmp_path / "logs"),
        iterations=2,
        questions_per_update=2,
        variants_per_setup=2,
        evaluation_setups=1,
        evaluation_interval=1,
    )
    return encoder, config


def assert_same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


def test_public_scores_and_legal_candidates_match_actual_play_without_mutation():
    dataset = BossDataset(FIXTURE)
    game = dataset.game(0, "train")
    before = game.observe()
    scores = game.certain_hand_scores()
    assert len(scores) == 218
    assert tuple(tuple(x["targets"]) for x in scores) == legal_hand_targets(game)
    for item in (scores[0], scores[-1], max(scores, key=lambda x: x["score"])):
        other = dataset.game(0, "train")
        from simulation.decoder import Command

        Command(2, targets=tuple(item["targets"])).apply(other)
        assert other.blind_score == item["score"]
    assert_same(game.observe(), before)
    with pytest.raises(ValueError):
        engine.new(1).certain_hand_scores()


def test_questions_are_independent_label_every_candidate_and_split_by_source(questions):
    splits, counts = questions
    dataset = BossDataset(FIXTURE)
    train = {r["seed"] for r in dataset.splits["train"]}
    held = {r["seed"] for r in dataset.splits["evaluation"]}
    assert counts["train"]["questions"] == len(splits["train"])
    assert {q.source_seed for q in splits["train"]} <= train
    assert {q.source_seed for q in splits["evaluation"]} <= held
    assert not train & held
    for split, qs in splits.items():
        assert {q.variant for q in qs} == {0, 1}
        for q in qs:
            assert len(q.targets) == len(q.scores) == 218
            assert max(q.scores) > 0
        initial = [q for q in qs if q.variant == 0]
        for q in initial:
            sample = next(
                i
                for i, r in enumerate(dataset.splits[split])
                if r["seed"] == q.source_seed
            )
            game = dataset.game(sample, split)
            assert_same(game.observe(), q.observation)
            labels = game.certain_hand_scores()
            assert q.scores == tuple(x["score"] for x in labels)
    repeat, _ = collect_questions(FIXTURE, variants=2, seed=93)
    for a, b in zip(splits["train"], repeat["train"]):
        assert a.scores == b.scores and a.targets == b.targets
        assert_same(a.observation, b.observation)
    # Variation deals cards but does not play/scoring a blind or reward an episode.
    first, second = splits["train"][:2]
    assert first.source_seed == second.source_seed
    assert not np.array_equal(
        first.observation["hand.cat"], second.observation["hand.cat"]
    )


def test_cache_roundtrip_and_cross_split_leak_are_rejected(tmp_path, questions):
    splits, counts = questions
    p = tmp_path / "questions.pt"
    metadata = question_metadata(FIXTURE, 2, 93)
    save_questions(p, splits, counts, metadata)
    restored, stats = load_questions(p, metadata, FIXTURE)
    assert stats == counts
    for a, b in zip(restored["train"], splits["train"]):
        assert a.scores == b.scores and a.targets == b.targets
        assert_same(a.observation, b.observation)
    with pytest.raises(FileExistsError):
        save_questions(p, splits, counts, metadata)
    with pytest.raises(ValueError, match="different corpus"):
        load_questions(p, {**metadata, "seed": 94}, FIXTURE)
    data = torch.load(p, weights_only=True)
    data["splits"]["train"][0]["source_seed"] = splits["evaluation"][0].source_seed
    torch.save(data, p)
    with pytest.raises(ValueError, match="leaks"):
        load_questions(p, metadata, FIXTURE)


def test_score_loss_teaches_every_candidate_without_training_policy_preferences():
    logits = torch.tensor([1.0, -1.0, 2.0], requires_grad=True)
    pred = CandidatePredictions(
        logits, torch.tensor([0.0, 1.0, 2.0], requires_grad=True)
    )
    loss = score_prediction_loss(pred, (100, 25, 100))
    loss.backward()
    assert logits.grad is None
    assert pred.log_scores.grad.abs().min() > 0
    # A lower-scoring wrong candidate changes supervision even if the max stays put.
    other = score_prediction_loss(pred, (100, 75, 100))
    assert float(other.detach()) != float(loss.detach())
    tied = CandidatePredictions(torch.tensor([3.0, -2.0]), torch.zeros(2))
    assert float(score_prediction_loss(tied, (0, 0))) == 0


def test_candidate_predictions_use_no_labels_and_selection_never_calls_oracle(
    setup, questions
):
    model, _ = setup
    q = questions[0]["train"][0]
    a = model.choose(q.observation, q.targets)
    changed = replace(q, scores=tuple(reversed(q.scores)))
    assert model.choose(changed.observation, changed.targets) == a
    game = BossDataset(FIXTURE).game(0, "train")
    before = game.observe()

    class NoOracle:
        def __getattr__(self, name):
            if name == "certain_hand_scores":
                raise AssertionError("inference must not read score labels")
            return getattr(game, name)

    selection = model.select_hand(NoOracle())
    assert selection.targets in q.targets and math.isfinite(selection.predicted_score)
    assert_same(game.observe(), before)


def test_score_recognition_can_disagree_with_the_hand_actually_played(setup, questions, monkeypatch):
    from simulation.decoder import decode_action

    model, _ = setup
    game = BossDataset(FIXTURE).game(0, "train")
    from simulation.hand_ranking_data import question_from_game
    question = question_from_game(game, 0, 0)

    def predictions(encoded, candidates, slots=None):
        result = []
        for selections in candidates:
            logits = encoded.state.new_zeros(len(selections))
            scores = encoded.state.new_zeros(len(selections))
            logits[0] = 10
            scores[1] = math.log1p(100)
            result.append(CandidatePredictions(logits, scores))
        return result

    monkeypatch.setattr(model.hand_head, "forward", predictions)
    with torch.no_grad():
        model.action_head.weight.zero_()
        model.action_head.bias.fill_(-1000)
        model.action_head.bias[2] = 1000
    query = model.predict_best_hand(question.observation, question.targets)
    assert query.targets == question.targets[1]
    assert model.choose(question.observation, question.targets).targets == question.targets[0]
    decoded = decode_action(model, model([question.observation]), game, question.observation, stochastic=False)
    assert decoded.trace.command.targets == question.targets[0]
    labels = (10, 100) + (0,) * (len(question.targets) - 2)
    grade = evaluate_practice(model, [replace(question, scores=labels)])
    assert grade["accuracy"] == 1 and grade["policy_best_hand_rate"] == 0


def test_supervised_updates_improve_loss_and_leave_unused_policy_heads_unchanged(
    setup, questions
):
    model, _ = setup
    qs = questions[0]["train"][:2]
    optimizer = Adam(model.parameters(), lr=1e-3)

    def loss():
        pred = model.rank_hands([q.observation for q in qs], [q.targets for q in qs])
        return sum(
            float(score_prediction_loss(p, q.scores).detach())
            for p, q in zip(pred, qs)
        )

    before = loss()
    unused = {
        k: v.clone()
        for k, v in model.state_dict().items()
        if k.startswith(("action_head.", "value_head.", "history.", "target_query."))
    }
    for _ in range(15):
        metrics = update_practice(model, optimizer, qs)
    assert loss() < before
    assert all(math.isfinite(v) for v in metrics.values())
    for k, v in unused.items():
        torch.testing.assert_close(v, model.state_dict()[k])


def test_evaluation_is_single_choice_tie_aware_and_restores_model_mode(
    setup, questions
):
    model, _ = setup
    q = questions[0]["evaluation"][0]
    chosen = model.predict_best_hand(q.observation, q.targets).targets
    index = q.targets.index(chosen)
    scores = tuple(
        50 if i == index or i == (index + 1) % len(q.targets) else 25
        for i in range(len(q.targets))
    )
    labelled = replace(q, scores=scores)
    model.train()
    result = evaluate_practice(model, [labelled])
    assert result["accuracy"] == 1 and result["score_quality"] == 1
    assert result["initial_accuracy"] == 1 and model.training
    assert evaluate_practice(model, [labelled]) == result
    with pytest.raises(ValueError):
        evaluate_practice(model, [])


def test_minibatch_chunking_preserves_loss_and_parameter_updates(setup, questions):
    a, _ = setup
    b = GamePolicy(a.config, a.limits)
    b.load_state_dict(a.state_dict())
    qs = questions[0]["train"][:3]
    b.chunk_bounds = lambda observations: [(i, i + 1) for i in range(len(observations))]
    # SGD compares accumulated gradients directly. Adam can amplify tiny
    # cancellation errors in the ranking bias, whose true gradient is zero.
    ma = update_practice(a, SGD(a.parameters(), lr=1e-4), qs)
    mb = update_practice(b, SGD(b.parameters(), lr=1e-4), qs)
    assert ma["score_loss"] == pytest.approx(mb["score_loss"], rel=1e-5)
    for k, v in a.state_dict().items():
        torch.testing.assert_close(v, b.state_dict()[k], atol=2e-5, rtol=2e-4)


def test_training_saves_new_format_and_preserves_source(setup):
    _, config = setup
    original = Path(config.source_checkpoint).read_bytes()
    trained = train_hand_practice(config)
    loaded, payload = load_practice(config.checkpoint_path)
    assert (
        payload["practice"]["updates"] == 2
        and payload["architecture"] == "paired_shop_blind_v1"
    )
    assert payload["practice"]["evaluation"]["questions"] > 0
    for k, v in trained.state_dict().items():
        torch.testing.assert_close(v, loaded.state_dict()[k])
    source = torch.load(config.source_checkpoint, weights_only=True)
    for k, v in trained.state_dict().items():
        if k.startswith("policies.shop."):
            torch.testing.assert_close(v, source["state_dict"][k], rtol=0, atol=0)
    assert Path(config.source_checkpoint).read_bytes() == original
    assert Path(config.checkpoint_path).with_name("ranker.best.pt").exists()
    metadata = json.loads(Path(config.checkpoint_path).with_suffix(".json").read_text())
    assert metadata["selection"] == "score_prediction_accuracy_then_score_quality"
    with pytest.raises(FileExistsError):
        train_hand_practice(config)
    with pytest.raises(ValueError, match="hand-practice"):
        load_practice(config.source_checkpoint)


def test_resume_loads_ranker_and_optimizer_and_keeps_old_outputs(setup):
    _, config = setup
    train_hand_practice(replace(config, iterations=1))
    before = Path(config.checkpoint_path).read_bytes()
    resumed = replace(
        config,
        resume_checkpoint=config.checkpoint_path,
        checkpoint_path=str(Path(config.checkpoint_path).with_name("continued.pt")),
        iterations=1,
    )
    train_hand_practice(resumed)
    _, payload = load_practice(resumed.checkpoint_path)
    assert payload["practice"]["updates"] == 2
    assert Path(config.checkpoint_path).read_bytes() == before


def test_collect_only_and_evaluate_only_do_not_create_ranker_outputs(setup):
    _, config = setup
    assert train_hand_practice(config, collect_only=True) is None
    assert Path(config.questions_path).exists()
    train_hand_practice(config, evaluate_only=True)
    assert not Path(config.checkpoint_path).exists()
    assert not Path(config.tensorboard_log_dir).exists()


def test_training_batches_visit_all_questions_before_repeating(questions):
    qs = questions[0]["train"]
    batches = [
        _training_batch(qs, i, 3, 93) for i in range(1, math.ceil(len(qs) / 3) + 1)
    ]
    assert {id(q) for b in batches for q in b} == {id(q) for q in qs}
    assert sum(len(b) for b in batches) == len(qs)
    assert [id(q) for q in batches[0]] == [id(q) for q in _training_batch(qs, 1, 3, 93)]


@pytest.mark.parametrize(
    "field,value",
    [
        ("iterations", 0),
        ("questions_per_update", 0),
        ("variants_per_setup", 0),
        ("evaluation_setups", 0),
        ("learning_rate", float("nan")),
        ("max_gradient_norm", 0),
        ("seed", -1),
    ],
)
def test_invalid_configuration(field, value):
    with pytest.raises(ValueError):
        replace(HandPracticeConfig(), **{field: value})


def test_paths_and_separate_environment_prefix(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="separate"):
        HandPracticeConfig(
            boss_dataset=str(tmp_path / "ranker.json"),
            checkpoint_path=str(tmp_path / "ranker.pt"),
        )
    monkeypatch.setenv("BALATRO_ITERATIONS", "9999")
    monkeypatch.setenv("BALATRO_HAND_PRACTICE_ITERATIONS", "3")
    assert HandPracticeConfig.from_env().iterations == 3


@pytest.mark.parametrize("targets", [(), ((0, 0),), ((1, 0),), ((99,),)])
def test_invalid_candidates_are_rejected(setup, questions, targets):
    model, _ = setup
    q = questions[0]["train"][0]
    with pytest.raises(ValueError):
        model.rank_hands([q.observation], [targets])


@pytest.mark.parametrize("mutation", ["score", "target", "variant"])
def test_corrupt_cached_questions_are_rejected(tmp_path, questions, mutation):
    splits, counts = questions
    p = tmp_path / "data.pt"
    metadata = question_metadata(FIXTURE, 2, 93)
    save_questions(p, splits, counts, metadata)
    raw = torch.load(p, weights_only=True)
    q = raw["splits"]["train"][0]
    if mutation == "score":
        q["scores"] = (-1,) + tuple(q["scores"][1:])
    elif mutation == "target":
        q["targets"] = ((99,),) + tuple(q["targets"][1:])
    else:
        q["variant"] = 99
    torch.save(raw, p)
    with pytest.raises(ValueError, match="invalid hand question"):
        load_questions(p, metadata, FIXTURE)


def test_all_uncertain_sources_fail_collection_instead_of_inventing_labels(monkeypatch):
    import simulation.hand_ranking_data as module

    actual = BossDataset(FIXTURE)

    class UncertainGame:
        def __init__(self, game):
            self.game = game

        def __getattr__(self, name):
            return getattr(self.game, name)

        def certain_hand_scores(self):
            return None

    class Dataset:
        splits = actual.splits

        def game(self, *args):
            return UncertainGame(actual.game(*args))

    monkeypatch.setattr(module, "BossDataset", lambda path: Dataset())
    with pytest.raises(ValueError, match="no deterministic"):
        collect_questions(FIXTURE, variants=2, seed=93)


def test_nan_predictions_are_not_reported_as_valid_accuracy(setup, questions):
    model, _ = setup
    with torch.no_grad():
        model.hand_head.head[-1].bias[0] = float("nan")
    q = questions[0]["evaluation"][0]
    with pytest.raises(FloatingPointError, match="non-finite"):
        evaluate_practice(model, [q])
    with pytest.raises(FloatingPointError, match="non-finite"):
        model.choose(q.observation, q.targets)
    with pytest.raises(FloatingPointError, match="non-finite"):
        update_practice(model, Adam(model.parameters(), lr=1e-4), [q])


def test_interrupted_update_saves_no_stale_grade_and_preserves_source(
    setup, monkeypatch
):
    import simulation.hand_practice as module

    _, config = setup
    before = Path(config.source_checkpoint).read_bytes()

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(module, "update_practice", interrupt)
    train_hand_practice(config)
    _, state = load_practice(config.checkpoint_path)
    assert state["practice"]["updates"] == 0 and state["practice"]["evaluation"] is None
    assert Path(config.source_checkpoint).read_bytes() == before
    _, best = load_practice(Path(config.checkpoint_path).with_name("ranker.best.pt"))
    assert best["practice"]["evaluation"] is not None


def test_best_checkpoint_uses_accuracy_and_score_quality_ties(setup, monkeypatch):
    import simulation.hand_practice as module

    _, config = setup
    qualities = iter((0.4, 0.9, 0.8))

    def grade(*args):
        return {
            "accuracy": 0.5,
            "score_quality": next(qualities),
            "correct": 1,
            "questions": 2,
            "initial_accuracy": 0.5,
            "initial_correct": 1,
            "initial_questions": 2,
            "mean_log_score_error": 1.0,
        }

    monkeypatch.setattr(module, "evaluate_practice", grade)
    train_hand_practice(config)
    _, state = load_practice(Path(config.checkpoint_path).with_name("ranker.best.pt"))
    assert state["practice"]["updates"] == 1
    assert state["practice"]["evaluation"]["score_quality"] == 0.9
    _, latest = load_practice(config.checkpoint_path)
    assert (
        latest["practice"]["updates"] == 2
        and latest["practice"]["evaluation"]["score_quality"] == 0.8
    )


def test_resume_rejects_a_different_question_configuration(setup):
    _, config = setup
    train_hand_practice(replace(config, iterations=1))
    changed = replace(
        config,
        resume_checkpoint=config.checkpoint_path,
        checkpoint_path=str(Path(config.checkpoint_path).with_name("other.pt")),
        variants_per_setup=1,
        questions_path=str(Path(config.questions_path).with_name("other-data.pt")),
    )
    with pytest.raises(ValueError, match="resume practice"):
        train_hand_practice(changed)


def test_existing_sidecar_is_preserved_before_collection(setup):
    _, config = setup
    sidecar = Path(config.checkpoint_path).with_suffix(".json")
    sidecar.write_text("existing metadata")
    with pytest.raises(FileExistsError):
        train_hand_practice(config)
    assert sidecar.read_text() == "existing metadata"
    assert not Path(config.questions_path).exists()


def test_hidden_rank_and_suit_values_do_not_leak_into_count_features(setup, questions):
    model, _ = setup
    q = questions[0]["train"][0]
    hidden = {k: v.copy() for k, v in q.observation.items()}
    hidden["hand.visible"][:, :2] = False
    changed = {k: v.copy() for k, v in hidden.items()}
    changed["hand.cat"][:, :2] = 99
    a = model.rank_hands([hidden], [q.targets])[0]
    b = model.rank_hands([changed], [q.targets])[0]
    torch.testing.assert_close(a.logits, b.logits)
    torch.testing.assert_close(a.log_scores, b.log_scores)


def test_a_single_question_can_be_learned_to_an_exact_best_choice(setup, questions):
    model, _ = setup
    q = questions[0]["train"][0]
    optimizer = Adam(model.parameters(), lr=3e-3)
    for _ in range(80):
        update_practice(model, optimizer, [q])
    chosen = model.predict_best_hand(q.observation, q.targets)
    assert q.scores[q.targets.index(chosen.targets)] == max(q.scores)


def test_training_sampler_resamples_reproducibly_without_touching_evaluation(questions):
    from simulation.hand_ranking_data import TrainingQuestionSampler

    splits, _ = questions
    held = [
        {k: v.copy() for k, v in q.observation.items()} for q in splits["evaluation"]
    ]
    sampler = TrainingQuestionSampler(BossDataset(FIXTURE), 93)
    a = sampler.refresh(splits["train"], 100)
    b = sampler.refresh(splits["train"], 100)
    c = sampler.refresh(splits["train"], 101)
    expected = sum(q.variant > 0 for q in splits["train"])
    assert a.resampled == expected and a.retained == len(splits["train"]) - expected
    assert len(a.questions) == len(splits["train"]) and a.uncertain_attempts == 0
    for original, x, y in zip(splits["train"], a.questions, b.questions):
        assert x.scores == y.scores and x.targets == y.targets
        assert_same(x.observation, y.observation)
        if original.variant == 0:
            assert x is original
    assert any(
        not np.array_equal(x.observation["hand.cat"], y.observation["hand.cat"])
        for x, y in zip(a.questions, c.questions)
    )
    assert any(
        not np.array_equal(x.observation["hand.cat"], y.observation["hand.cat"])
        for x, y in zip(a.questions, splits["train"])
    )
    for before, q in zip(held, splits["evaluation"]):
        assert_same(before, q.observation)


def test_resampled_labels_match_the_actual_new_native_state(questions, monkeypatch):
    from simulation.hand_ranking_data import TrainingQuestionSampler

    dataset = BossDataset(FIXTURE)
    original = dataset.game
    games = []

    def track(*args):
        game = original(*args)
        games.append(game)
        return game

    monkeypatch.setattr(dataset, "game", track)
    sampler = TrainingQuestionSampler(dataset, 93)
    template = next(q for q in questions[0]["train"] if q.variant > 0)
    batch = sampler.refresh([template], 42)
    assert batch.resampled == 1
    labels = games[-1].certain_hand_scores()
    fresh = batch.questions[0]
    assert_same(fresh.observation, games[-1].observe())
    assert fresh.scores == tuple(x["score"] for x in labels)
    assert fresh.targets == tuple(tuple(x["targets"]) for x in labels)


def test_training_sampler_rejects_held_out_sources_before_game_creation(
    questions, monkeypatch
):
    from simulation.hand_ranking_data import TrainingQuestionSampler

    dataset = BossDataset(FIXTURE)
    sampler = TrainingQuestionSampler(dataset, 93)

    def forbidden(*args):
        raise AssertionError("held-out game must not be opened for training")

    monkeypatch.setattr(dataset, "game", forbidden)
    with pytest.raises(ValueError, match="held-out"):
        sampler.refresh(questions[0]["evaluation"], 42)


def test_uncertain_resampling_is_bounded_and_reuses_a_certified_template(
    questions, monkeypatch
):
    from simulation.hand_ranking_data import TrainingQuestionSampler

    dataset = BossDataset(FIXTURE)
    original = dataset.game

    class Uncertain:
        def __init__(self, game):
            self.game = game

        def __getattr__(self, name):
            return getattr(self.game, name)

        def certain_hand_scores(self):
            return None

    monkeypatch.setattr(dataset, "game", lambda *args: Uncertain(original(*args)))
    template = next(q for q in questions[0]["train"] if q.variant > 0)
    batch = TrainingQuestionSampler(dataset, 93, max_attempts=2).refresh([template], 42)
    assert batch.questions[0] is template
    assert (
        batch.resampled == 0 and batch.retained == 1 and batch.uncertain_attempts == 2
    )


def test_training_entry_point_uses_fresh_sampler_and_records_it(
    setup, monkeypatch, capsys
):
    from simulation.hand_ranking_data import TRAINING_SAMPLER, TrainingQuestionSampler

    _, config = setup
    refresh = TrainingQuestionSampler.refresh
    calls = []

    def observe(self, templates, update):
        result = refresh(self, templates, update)
        calls.append((update, result.resampled, result.retained))
        return result

    monkeypatch.setattr(TrainingQuestionSampler, "refresh", observe)
    train_hand_practice(config)
    assert len(calls) == config.iterations
    assert sum(fresh for _, fresh, _ in calls) > 0
    assert "Resampled:" in capsys.readouterr().out
    _, state = load_practice(config.checkpoint_path)
    assert state["practice"]["training_sampler"] == TRAINING_SAMPLER
    sidecar = json.loads(Path(config.checkpoint_path).with_suffix(".json").read_text())
    assert sidecar["training_sampler"] == TRAINING_SAMPLER


@pytest.mark.parametrize("seed,attempts", [(-1, 12), (93, 0)])
def test_training_sampler_validates_settings(seed, attempts):
    from simulation.hand_ranking_data import TrainingQuestionSampler

    with pytest.raises(ValueError):
        TrainingQuestionSampler(BossDataset(FIXTURE), seed, max_attempts=attempts)


def test_accuracy_target_stops_after_a_successful_evaluation(setup, monkeypatch):
    import simulation.hand_practice as module

    _, config = setup
    config = replace(config, iterations=5, target_accuracy=0.9)
    grades = iter((0.5, 0.95))

    def grade(*args):
        accuracy = next(grades)
        return {
            "accuracy": accuracy,
            "score_quality": accuracy,
            "correct": 1,
            "questions": 2,
            "initial_accuracy": accuracy,
            "initial_questions": 2,
            "initial_correct": 1,
            "mean_log_score_error": 1.0,
        }

    monkeypatch.setattr(module, "evaluate_practice", grade)
    train_hand_practice(config)
    _, state = load_practice(config.checkpoint_path)
    assert (
        state["practice"]["updates"] == 1
        and state["practice"]["evaluation"]["accuracy"] == 0.95
    )


def test_accuracy_target_already_met_preserves_baseline_without_updates(
    setup, monkeypatch
):
    import simulation.hand_practice as module

    _, config = setup
    config = replace(config, target_accuracy=0.01)

    def grade(*args):
        return {
            "accuracy": 1.0,
            "score_quality": 1.0,
            "correct": 1,
            "questions": 1,
            "initial_accuracy": 1.0,
            "initial_questions": 1,
            "initial_correct": 1,
            "mean_log_score_error": 1.0,
        }

    monkeypatch.setattr(module, "evaluate_practice", grade)

    def forbidden(*args):
        raise AssertionError("already reached target")

    monkeypatch.setattr(module, "update_practice", forbidden)
    train_hand_practice(config)
    _, state = load_practice(config.checkpoint_path)
    assert (
        state["practice"]["updates"] == 0
        and state["practice"]["evaluation"]["accuracy"] == 1
    )


def test_source_and_resume_may_refer_to_same_preserved_checkpoint(tmp_path):
    source = str(tmp_path / "main.pt")
    config = HandPracticeConfig(
        source_checkpoint=source,
        resume_checkpoint=source,
        checkpoint_path=str(tmp_path / "continued.pt"),
    )
    assert config.source_checkpoint == config.resume_checkpoint
    with pytest.raises(ValueError, match="separate"):
        replace(config, checkpoint_path=source)
