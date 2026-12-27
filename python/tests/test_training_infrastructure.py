from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch

from simulation.agent import PairedPolicy, policy_optimizers
from simulation.policy import ModelConfig
from simulation.ppo import PPOUpdateMetrics
from simulation.reward import RewardConfig
from simulation.rollout import Episode
from simulation.trainer import train
from simulation.training_config import TrainingConfig
from simulation.training_evaluation import (
    EvaluationMetrics,
    evaluate_model,
    load_checkpoint,
    load_policy,
    save_checkpoint,
)
from simulation.training_logging import (
    format_iteration_summary,
    write_iteration_metrics,
)


@pytest.fixture(scope="module", autouse=True)
def single_threaded():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("from_env", [False, True])
def test_default_objective_is_undiscounted_without_an_accepted_action_cost(
    monkeypatch, from_env
):
    for name in (
        "GAMMA",
        "GAE_LAMBDA",
        "STOP_AFTER_ANTE",
    ):
        monkeypatch.delenv(f"BALATRO_{name}", raising=False)
    config = TrainingConfig.from_env() if from_env else TrainingConfig()
    assert config.gamma == 1.0
    assert config.gae_lambda == 0.95
    assert config.stop_after_ante == 1
    assert asdict(config.rewards) == {
        "small_blind": 25.0,
        "big_blind": 50.0,
        "boss_blind": 75.0,
        "loss": -25.0,
        "rejected_attempt": -0.1,
        "avoidable_discard": -15.0,
        "missed_winning_play": -15.0,
        "delayed_win": 0.0,
        "mistake_limit": 0,
        "strong_hand_discard": 0.0,
        "ante1_completion": None,
        "blind_reward_ante": None,
        "ante1_loss": None,
        "ante2_loss": None,
        "small_blind_entry": None,
        "optional_blind_entry": 0.0,
        "optional_blind_skip": 0.0,
        "unused_hand_bonus": 0.0,
        "joker_inventory": 0.0,
    }


def test_configuration_uses_full_game_model_and_resource_settings(monkeypatch):
    monkeypatch.setenv("BALATRO_HORIZON", "37")
    monkeypatch.setenv("BALATRO_MODEL_WIDTH", "32")
    monkeypatch.setenv("BALATRO_LIMITS_MAX_COLLECTION_ROWS", "100")
    monkeypatch.setenv("BALATRO_GAMMA", "0.9")
    monkeypatch.setenv("BALATRO_GAE_LAMBDA", "0.8")
    config = TrainingConfig.from_env()
    assert config.horizon == 37 and config.model.width == 32
    assert config.limits.max_collection_rows == 100
    assert config.rewards == RewardConfig()
    assert config.gamma == 0.9
    assert config.gae_lambda == 0.8


@pytest.mark.parametrize("raw", ["999", "not-a-number"])
def test_environment_cannot_override_reward_file_defaults(monkeypatch, raw):
    for name in RewardConfig.__dataclass_fields__:
        monkeypatch.setenv(f"BALATRO_REWARDS_{name.upper()}", raw)
    assert TrainingConfig.from_env().rewards == RewardConfig()


@pytest.mark.parametrize("raw, expected", [("1", 1), ("3", 3), ("8", 8), ("0", 0)])
def test_endless_setting_is_read_from_environment(monkeypatch, raw, expected):
    monkeypatch.setenv("BALATRO_STOP_AFTER_ANTE", raw)
    assert TrainingConfig.from_env().stop_after_ante == expected


@pytest.mark.parametrize(
    "options",
    [
        {"horizon": 0},
        {"checkpoint_interval": -1},
        {"checkpoint_interval": 1.5},
        {"checkpoint_interval": True},
        {"stop_after_ante": -1},
        {"stop_after_ante": True},
        {"stop_after_ante": 1.5},
        {"decks": ("fake",)},
        {"minibatch_size": 0},
        {"rollout_workers": 0},
        {"gamma": 2},
        {"seed": -1},
        {"stake": "fake"},
        {"value_loss_coefficient": -1},
        {"value_loss_coefficient": float("nan")},
        {"value_loss_coefficient": float("inf")},
    ],
)
def test_invalid_training_configuration_is_rejected(options):
    with pytest.raises(ValueError):
        TrainingConfig(**options)


def test_value_loss_weight_defaults_and_environment(monkeypatch):
    monkeypatch.delenv("BALATRO_VALUE_LOSS_COEFFICIENT", raising=False)
    assert TrainingConfig.from_env().value_loss_coefficient == 0.5
    monkeypatch.setenv("BALATRO_VALUE_LOSS_COEFFICIENT", "0.0005")
    assert TrainingConfig.from_env().value_loss_coefficient == 0.0005


def test_checkpoint_round_trip_saves_the_entire_joint_model_and_configuration(tmp_path):
    config = TrainingConfig(
        model=ModelConfig(16, 2, 1), stop_after_ante=0, small_blind_only=True
    )
    model = PairedPolicy(config.model, config.limits)
    optimizer = policy_optimizers(model, config.learning_rate)
    evaluation = EvaluationMetrics(2, 0, 1.5, 1, 1, 0)
    path = tmp_path / "policy.pt"
    expected = {
        key: tensor.detach().clone() for key, tensor in model.state_dict().items()
    }
    save_checkpoint(path, model, optimizer, 12, evaluation, config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    state = load_checkpoint(path, model, optimizer, load_optimizer=True)
    assert state.iterations_completed == 12 and state.evaluation == evaluation
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, expected[key])
    loaded = load_policy(path)
    assert loaded.config == config.model and loaded.limits == config.limits
    contents = torch.load(path, weights_only=True)
    assert contents["schema_version"] == 1
    assert contents["training_config"]["horizon"] == 4096
    assert contents["training_config"]["stop_after_ante"] == 0
    assert contents["training_config"]["small_blind_only"] is True
    assert contents["training_config"]["gamma"] == 1.0
    assert contents["training_config"]["gae_lambda"] == 0.95
    assert contents["training_config"]["rewards"] == asdict(config.rewards)
    assert contents["resource_limits"]["max_tokens"] == config.limits.max_tokens


@pytest.mark.parametrize(
    "mismatch", ["old", "schema", "architecture", "config", "limits"]
)
def test_incompatible_checkpoint_rejection_precedes_weight_mutation(tmp_path, mismatch):
    config = TrainingConfig(model=ModelConfig(16, 2, 1))
    model = PairedPolicy(config.model)
    path = tmp_path / "bad.pt"
    save_checkpoint(path, model, policy_optimizers(model, 1e-3), 0, None, config)
    checkpoint = torch.load(path, weights_only=True)
    if mismatch == "old":
        checkpoint = {
            "state_dict": checkpoint["state_dict"],
            "input_size": 275,
            "architecture_version": 2,
        }
    elif mismatch == "schema":
        checkpoint["schema_version"] = 2
    elif mismatch == "architecture":
        checkpoint["architecture"] = "other"
    elif mismatch == "config":
        checkpoint["model_config"]["depth"] += 1
    else:
        checkpoint["resource_limits"]["max_tokens"] += 1
    torch.save(checkpoint, path)
    before = model.policies["blind"].action_head.weight.detach().clone()
    with pytest.raises(ValueError, match="incompatible|do not match"):
        load_checkpoint(path, model)
    torch.testing.assert_close(model.policies["blind"].action_head.weight, before)


def test_seeded_evaluation_is_repeatable_and_preserves_model_mode():
    torch.manual_seed(5)
    model = PairedPolicy(ModelConfig(16, 2, 1))
    model.train()
    left = evaluate_model(model, episodes=2, seed=10, horizon=4)
    right = evaluate_model(model, episodes=2, seed=10, horizon=4)
    assert left == right and model.training
    assert left.episodes == 2
    assert left.losses + left.truncations == 2


def test_metrics_distinguish_wins_losses_and_truncations(monkeypatch):
    episodes = [
        SimpleNamespace(
            end_reason=reason,
            ante_eight_cleared=reason == "win",
            accepted_commands=1,
            final_observation={"run.counts": [0, 1]},
            transitions=[
                SimpleNamespace(
                    accepted=True,
                    truncated=reason == "horizon",
                    reward=reward,
                    winning_hand_available=False,
                    strong_hand_available=False,
                    observation={"run.counts": [1, 0], "run.cat": [0]},
                    next_observation={"run.counts": [1, 0]},
                    completed_blind_score=None,
                )
            ],
        )
        for reason, reward in [("win", 25.0), ("loss", -25.0), ("horizon", 0.0)]
    ]
    monkeypatch.setattr(
        "simulation.training_evaluation.collect_runs", lambda *args, **kwargs: episodes
    )
    evaluation = evaluate_model(None, episodes=3, seed=0, horizon=1)
    assert evaluation.ante_eight_rate == pytest.approx(1 / 3)
    assert evaluation.win_rate == pytest.approx(1 / 3)
    assert evaluation.losses == 1 and evaluation.truncations == 1
    values = {}
    writer = SimpleNamespace(
        add_scalar=lambda name, value, step: values.update({name: value})
    )
    summary = write_iteration_metrics(
        writer,
        1,
        episodes,
        PPOUpdateMetrics(0, 0, 0, 1),
        rollout_seconds=2.0,
        train_seconds=3.0,
        eval_seconds=4.0,
        save_seconds=5.0,
        total_seconds=15.0,
    )
    assert summary["rollout/wins"] == 1
    assert summary["rollout/win_rate"] == pytest.approx(1 / 3)
    assert summary["rollout/losses"] == 1
    assert summary["rollout/truncations"] == 1
    assert summary["rollout/ante_eight_rate"] == pytest.approx(1 / 3)
    assert summary["rollout/seconds"] == 2.0
    assert summary["timing/train_seconds"] == 3.0
    assert summary["timing/eval_seconds"] == 4.0
    assert summary["timing/save_seconds"] == 5.0
    assert summary["timing/total_seconds"] == 15.0
    assert summary["ppo/update_count"] == 1
    assert summary["rollout/actions_per_second"] == 1.5
    assert summary["rollout/valid_action_rate"] == 1.0
    assert summary["rollout/episodes"] == 3
    assert summary["rollout/average_actions"] == 1.0
    assert summary == values


@pytest.mark.parametrize("end_reason", ["loss", "horizon", "rejection_limit"])
@pytest.mark.parametrize("reached", [False, True])
def test_endless_metrics_retain_ante_eight_milestone_after_episode_ends(
    monkeypatch, end_reason, reached
):
    lost = end_reason == "loss"
    flags = [[False, reached], [lost, reached or lost]]
    episode = Episode(
        tuple(
            SimpleNamespace(
                observation={"run.counts": [9, 24]},
                next_observation={"run.flags": state, "run.counts": [9, 25]},
                accepted=True,
                truncated=index == 1 and not lost,
                reward=0.0,
                winning_hand_available=False,
                strong_hand_available=False,
                completed_blind_score=None,
            )
            for index, state in enumerate(flags)
        ),
        bootstrap_value=0.0 if lost else 2.0,
        end_reason=end_reason,
        accepted_commands=2,
    )
    assert episode.ante_eight_cleared is reached

    def collect(*args, **kwargs):
        assert kwargs["stop_after_ante"] == 0
        return [episode]

    monkeypatch.setattr("simulation.training_evaluation.collect_runs", collect)
    evaluation = evaluate_model(None, episodes=1, seed=0, horizon=2, stop_after_ante=0)
    assert evaluation.ante_eight_rate == float(reached)
    assert evaluation.losses == int(lost)
    assert evaluation.truncations == int(not lost)
    summary = write_iteration_metrics(
        SimpleNamespace(add_scalar=lambda *args: None),
        1,
        [episode],
        PPOUpdateMetrics(0, 0, 0, 1),
        rollout_seconds=1.0,
        train_seconds=0.0,
        eval_seconds=0.0,
        save_seconds=0.0,
        total_seconds=1.0,
    )
    assert summary["rollout/ante_eight_rate"] == float(reached)
    assert summary["rollout/wins"] == 0
    assert summary["rollout/losses"] == int(lost)


@pytest.mark.parametrize("target", [0, 1, 3, 8])
@pytest.mark.parametrize("small_blind_only", [False, True])
def test_evaluation_cli_selects_episode_objective(
    monkeypatch, target, small_blind_only, capsys
):
    import simulation.eval as eval_module

    monkeypatch.setattr(
        "sys.argv",
        [
            "eval",
            "policy.pt",
            "--stop-after-ante",
            str(target),
            *(["--small-blind-only"] if small_blind_only else []),
        ],
    )
    model = object()
    monkeypatch.setattr(eval_module, "load_policy", lambda *args: model)

    def evaluate(actual_model, *args, **kwargs):
        assert actual_model is model
        assert kwargs["stop_after_ante"] == target
        assert kwargs["small_blind_only"] is small_blind_only
        return "evaluated"

    monkeypatch.setattr(eval_module, "evaluate_model", evaluate)
    eval_module.main()
    assert capsys.readouterr().out.strip() == "evaluated"


@pytest.mark.parametrize(
    "final_counts, average_ante, average_round",
    [
        ([(1, 1)], 1.0, 1.0),
        ([(1, 1), (3, 7), (8, 25)], 4.0, 11.0),
        ([(0, 2), (2, 3)], 1.0, 2.5),
    ],
)
def test_progress_metrics_average_final_counters_per_game(
    final_counts, average_ante, average_round
):
    episodes = [
        SimpleNamespace(
            end_reason=("loss", "horizon", "win")[index],
            ante_eight_cleared=index == 2,
            accepted_commands=index + 1,
            final_observation={"run.counts": counts},
            transitions=[
                SimpleNamespace(
                    accepted=True,
                    truncated=index == 1,
                    reward=0.0,
                    winning_hand_available=False,
                    strong_hand_available=False,
                    completed_blind_score=None,
                )
                for _ in range(index + 1)
            ],
        )
        for index, counts in enumerate(final_counts)
    ]
    values = {}
    writer = SimpleNamespace(
        add_scalar=lambda name, value, step: values.update({name: value})
    )
    summary = write_iteration_metrics(
        writer,
        1,
        episodes,
        PPOUpdateMetrics(0, 0, 0, 1),
        rollout_seconds=1.0,
        train_seconds=0.0,
        eval_seconds=0.0,
        save_seconds=0.0,
        total_seconds=1.0,
    )
    assert summary["rollout/average_ante"] == average_ante
    assert summary["rollout/average_round"] == average_round
    assert summary == values
    line = format_iteration_summary(1, summary)
    assert f"Avg ante: {average_ante:.2f} | Avg round: {average_round:.2f}" in line
    assert "Wins:" not in line and "Losses:" not in line
    assert "Success:" in line


@pytest.mark.parametrize(
    "games, cleared_count, cleared_median, death_count, death_quartiles, displayed",
    [
        pytest.param(
            [
                ("horizon", [(True, 100, 300), (True, 200, 300), (True, 300, 300)]),
                ("loss", [(True, 1000, 2000)]),
            ],
            3,
            200.0,
            1,
            (50.0, 50.0, 50.0),
            "50.0% of target",
            id="cleared-blinds-do-not-enter-death-percent",
        ),
        pytest.param(
            [("loss", [(True, 0, 400)])],
            0,
            0.0,
            1,
            (0.0, 0.0, 0.0),
            "0.0% of target",
            id="zero-score-death-is-a-true-zero-percent",
        ),
        pytest.param(
            [("horizon", [(True, None, None), (False, None, None)])],
            0,
            0.0,
            0,
            (0.0, 0.0, 0.0),
            "N/A",
            id="no-completed-blinds-are-unavailable",
        ),
        pytest.param(
            [
                ("loss", [(True, 100, 200)]),
                ("loss", [(True, 150, 200)]),
                ("loss", [(True, 50, 200)]),
                ("loss", [(True, 200, 200)]),
            ],
            0,
            0.0,
            4,
            (43.75, 62.5, 81.25),
            "62.5% of target",
            id="death-quartiles-use-inclusive-method",
        ),
        pytest.param(
            [("loss", [(True, 2**64 - 2048, 2**64 - 1)])],
            0,
            0.0,
            1,
            (
                100 * (2**64 - 2048) / (2**64 - 1),
                100 * (2**64 - 2048) / (2**64 - 1),
                100 * (2**64 - 2048) / (2**64 - 1),
            ),
            f"{100 * (2**64 - 2048) / (2**64 - 1):.1f}% of target",
            id="uint64-scores-divided-exactly-as-python-ints",
        ),
    ],
)
def test_blind_outcome_logging_splits_cleared_and_death_blinds(
    games, cleared_count, cleared_median, death_count, death_quartiles, displayed
):
    episodes = [
        SimpleNamespace(
            end_reason=reason,
            ante_eight_cleared=reason == "win",
            final_observation={"run.counts": [1, 1]},
            accepted_commands=sum(accepted for accepted, _, _ in attempts),
            transitions=[
                SimpleNamespace(
                    accepted=accepted,
                    truncated=reason == "horizon" and index == len(attempts) - 1,
                    reward=0.0,
                    winning_hand_available=False,
                    strong_hand_available=False,
                    completed_blind_score=score,
                    completed_blind_target=target,
                )
                for index, (accepted, score, target) in enumerate(attempts)
            ],
        )
        for reason, attempts in games
    ]
    scalars = []
    writer = SimpleNamespace(
        add_scalar=lambda name, value, step: scalars.append((name, value, step))
    )
    summary = write_iteration_metrics(
        writer,
        7,
        episodes,
        PPOUpdateMetrics(0, 0, 0, 1),
        rollout_seconds=1.0,
        train_seconds=0.0,
        eval_seconds=0.0,
        save_seconds=0.0,
        total_seconds=1.0,
    )
    assert summary["rollout/cleared_blinds"] == cleared_count
    assert summary["rollout/median_cleared_blind_score"] == cleared_median
    assert summary["rollout/death_blinds"] == death_count
    assert (
        summary["rollout/death_blind_percent_p25"],
        summary["rollout/death_blind_percent_median"],
        summary["rollout/death_blind_percent_p75"],
    ) == pytest.approx(death_quartiles)
    assert {name: value for name, value, _ in scalars} == summary
    assert {step for _, _, step in scalars} == {7}
    line = format_iteration_summary(7, summary)
    assert f" | Cleared blinds: {cleared_count} | " in line
    assert "Death blind:" not in line and displayed not in line
    assert "\n" not in line


def test_death_blind_without_a_positive_target_is_rejected():
    episode = SimpleNamespace(
        end_reason="loss",
        ante_eight_cleared=False,
        final_observation={"run.counts": [1, 1]},
        accepted_commands=1,
        transitions=[
            SimpleNamespace(
                accepted=True,
                truncated=False,
                reward=0.0,
                winning_hand_available=False,
                strong_hand_available=False,
                completed_blind_score=300,
                completed_blind_target=0,
            )
        ],
    )
    writer = SimpleNamespace(add_scalar=lambda *args: None)
    with pytest.raises(ValueError, match="positive target"):
        write_iteration_metrics(
            writer,
            1,
            [episode],
            PPOUpdateMetrics(0, 0, 0, 1),
            rollout_seconds=1.0,
            train_seconds=0.0,
            eval_seconds=0.0,
            save_seconds=0.0,
            total_seconds=1.0,
        )


@pytest.mark.parametrize(
    "wins, rate, reward, expected",
    [
        (0, 0.0, -1.3025, "Success: 0.0% | Avg reward: -1.30"),
        (1, 0.25, 5.126, "Success: 25.0% | Avg reward: 5.13"),
        (4, 1.0, 25.0, "Success: 100.0% | Avg reward: 25.00"),
    ],
)
def test_console_summary_is_compact(wins, rate, reward, expected):
    summary = {
        "rollout/episodes": wins + 3,
        "rollout/average_ante": 2.125,
        "rollout/average_round": 4.875,
        "rollout/average_actions": 30.25,
        "rollout/seconds": 1.1421456249663606,
        "rollout/actions_per_second": 105.94095652519248,
        "rollout/valid_action_rate": 2 / 3,
        "rollout/losses": 2,
        "rollout/truncations": 1,
        "rollout/wins": wins,
        "rollout/ante_eight_rate": rate,
        "rollout/win_rate": rate,
        "rollout/average_reward": reward,
        "rollout/cleared_blinds": 2,
        "rollout/death_blinds": 3,
        "rollout/death_blind_percent_median": 61.5,
        "ppo/policy_loss": 0.005289161112159491,
        "ppo/update_count": 42,
        "timing/train_seconds": 10.126,
        "timing/eval_seconds": 0.0,
        "timing/save_seconds": 1.234,
        "timing/total_seconds": 12.502,
        "rollout/rejected_attempts": 2,
    }
    line = format_iteration_summary(7, summary)
    for removed in (
        "Truncated:",
        "Death blind:",
        "Valid:",
        "Rollout:",
        "Train:",
        "Eval:",
        "Save:",
    ):
        assert removed not in line
    assert line == (
        f"Iteration 7 | Games: {wins + 3} | Avg ante: 2.12 | "
        f"Avg round: 4.88 | {expected} | "
        "Cleared blinds: 2 | Actions/s: 105.9 | Rejected: 2 | "
        "Avg actions/game: 30.2 | Total: 12.50s | PPO updates: 42"
    )


@pytest.mark.parametrize(
    "accepted", [[False, False], [True, False, True], [True, True]]
)
def test_action_throughput_counts_only_accepted_commands(accepted):
    episode = SimpleNamespace(
        accepted_commands=sum(accepted),
        end_reason="horizon",
        ante_eight_cleared=False,
        final_observation={"run.counts": [1, 1]},
        transitions=[
            SimpleNamespace(
                accepted=value,
                truncated=False,
                reward=0,
                winning_hand_available=False,
                strong_hand_available=False,
                completed_blind_score=None,
            )
            for value in accepted
        ],
    )
    writer = SimpleNamespace(add_scalar=lambda *args: None)
    summary = write_iteration_metrics(
        writer,
        1,
        [episode],
        PPOUpdateMetrics(0, 0, 0, 1),
        rollout_seconds=0.5,
        train_seconds=100.0,
        eval_seconds=0.0,
        save_seconds=0.0,
        total_seconds=100.5,
    )
    assert summary["rollout/actions_per_second"] == sum(accepted) / 0.5
    assert summary["rollout/valid_action_rate"] == pytest.approx(
        sum(accepted) / len(accepted)
    )
    assert summary["rollout/rejected_attempts"] == len(accepted) - sum(accepted)
    assert summary["rollout/average_actions"] == sum(accepted)


def test_valid_action_rate_weights_attempts_not_games():
    episodes = [
        SimpleNamespace(
            accepted_commands=sum(accepted),
            end_reason="horizon",
            ante_eight_cleared=False,
            final_observation={"run.counts": [1, 1]},
            transitions=[
                SimpleNamespace(
                    accepted=value,
                    truncated=False,
                    reward=0,
                    winning_hand_available=False,
                    strong_hand_available=False,
                    completed_blind_score=None,
                )
                for value in accepted
            ],
        )
        for accepted in [[True], [False, False, True]]
    ]
    values = {}
    writer = SimpleNamespace(
        add_scalar=lambda name, value, step: values.update({name: value})
    )
    summary = write_iteration_metrics(
        writer,
        1,
        episodes,
        PPOUpdateMetrics(0, 0, 0, 1),
        rollout_seconds=0.5,
        train_seconds=0.0,
        eval_seconds=0.0,
        save_seconds=0.0,
        total_seconds=0.5,
    )
    assert summary["rollout/valid_action_rate"] == 0.5
    assert summary["rollout/average_actions"] == 1.0
    assert summary["rollout/episodes"] == 2
    assert summary == values


@pytest.mark.parametrize("seconds", [0, -1, float("nan"), float("inf")])
def test_action_throughput_rejects_invalid_elapsed_time(seconds):
    with pytest.raises(ValueError, match="finite and positive"):
        write_iteration_metrics(
            None,
            1,
            [],
            None,
            rollout_seconds=seconds,
            train_seconds=0.0,
            eval_seconds=0.0,
            save_seconds=0.0,
            total_seconds=1.0,
        )


@pytest.mark.parametrize(
    "name", ["train_seconds", "eval_seconds", "save_seconds", "total_seconds"]
)
@pytest.mark.parametrize("seconds", [-1, float("nan"), float("inf"), -float("inf")])
def test_iteration_metrics_reject_invalid_stage_durations(name, seconds):
    timings = {
        "train_seconds": 1.0,
        "eval_seconds": 2.0,
        "save_seconds": 3.0,
        "total_seconds": 7.0,
    }
    timings[name] = seconds
    with pytest.raises(ValueError, match=f"{name} must be finite and non-negative"):
        write_iteration_metrics(None, 1, [], None, rollout_seconds=1.0, **timings)


@pytest.mark.parametrize("total_seconds", [0.0, 1.0, 3.0, 6.0, 9.99])
def test_iteration_total_must_include_all_stages(total_seconds):
    with pytest.raises(ValueError, match="must include rollout, train, eval, and save"):
        write_iteration_metrics(
            None,
            1,
            [],
            None,
            rollout_seconds=1.0,
            train_seconds=2.0,
            eval_seconds=3.0,
            save_seconds=4.0,
            total_seconds=total_seconds,
        )


@pytest.fixture
def timed_trainer(monkeypatch):
    import simulation.rollout_pool as rollout_pool_module
    import simulation.trainer as trainer_module

    clock = [100.0]
    events, scalars, saves = [], {}, []
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    episode = SimpleNamespace(
        accepted_commands=2,
        end_reason="horizon",
        ante_eight_cleared=False,
        final_observation={"run.counts": [1, 1]},
        transitions=[
            SimpleNamespace(
                accepted=True,
                truncated=True,
                reward=0.0,
                winning_hand_available=False,
                strong_hand_available=False,
                completed_blind_score=None,
            )
        ]
        * 2,
    )
    state = SimpleNamespace(interrupt=None, interrupt_call=2)
    calls = {"collect": 0, "update": 0, "evaluate": 0, "save": 0}

    def advance(seconds):
        clock[0] += seconds

    def stage(name, seconds):
        calls[name] += 1
        events.append((name, clock[0]))
        advance(seconds)
        if state.interrupt == name and calls[name] == state.interrupt_call:
            raise KeyboardInterrupt

    def make_model(*args):
        advance(3.0)
        return model

    def make_optimizer(*args, **kwargs):
        advance(2.0)
        return {role: SimpleNamespace(param_groups=[{"lr": 0.0}]) for role in ("shop", "blind")}

    class Writer:
        def __init__(self, *args):
            advance(1.0)

        def __enter__(self):
            advance(3.0)
            return self

        def __exit__(self, *args):
            advance(11.0)

        def add_scalar(self, name, value, step):
            scalars[step, name] = value
            events.append((name, clock[0]))
            if name == "rollout/episodes":
                advance(7.0)
            elif name == "timing/setup_seconds":
                advance(1.0)
            elif name == "timing/final_save_seconds":
                advance(2.0)

        def flush(self):
            advance(4.0)

    def collect(*args, **kwargs):
        stage("collect", 2.0)
        return [episode]

    def update(*args):
        with torch.no_grad():
            model.weight.add_(1.0)
        stage("update", 3.0)
        return PPOUpdateMetrics(0, 0, 0, 6)

    def evaluate(*args, **kwargs):
        stage("evaluate", 5.0)
        return EvaluationMetrics(1, 0, 1, 0, 1, 0)

    def save(
        path,
        model,
        optimizer,
        completed,
        evaluation,
        config,
        *,
        best_evaluation=None,
        evaluation_success_streak=0,
    ):
        stage("save", 7.0)
        saves.append((completed, model.weight.item(), evaluation))

    def record_print(line, **kwargs):
        events.append((line, clock[0]))
        print(line, **kwargs)

    monkeypatch.setattr(trainer_module, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(trainer_module, "PairedPolicy", make_model)
    monkeypatch.setattr(trainer_module, "policy_optimizers", make_optimizer)
    monkeypatch.setattr(trainer_module, "SummaryWriter", Writer)
    monkeypatch.setattr(rollout_pool_module, "collect_runs", collect)
    monkeypatch.setattr(trainer_module, "update_policy", update)
    monkeypatch.setattr(trainer_module, "evaluate_model", evaluate)
    monkeypatch.setattr("simulation.training_evaluation.save_checkpoint", save)
    monkeypatch.setattr(trainer_module, "print", record_print, raising=False)
    return SimpleNamespace(
        config=TrainingConfig(
            iterations=2,
            evaluation_interval=2,
            device="cpu",
            save_best_checkpoint=False,
            checkpoint_interval=0,
        ),
        model=model,
        scalars=scalars,
        saves=saves,
        events=events,
        state=state,
        calls=calls,
        clock=clock,
    )


def test_trainer_attributes_stages_to_same_update_and_logs_after_save(
    timed_trainer, capsys
):
    run = timed_trainer
    assert train(run.config) is run.model
    for step, eval_seconds, save_seconds, total_seconds in [
        (1, 0, 0, 5),
        (2, 5, 7, 21),
    ]:
        assert run.scalars[step, "rollout/seconds"] == 2
        assert run.scalars[step, "rollout/actions_per_second"] == 1
        assert run.scalars[step, "rollout/cleared_blinds"] == 0
        assert run.scalars[step, "rollout/death_blinds"] == 0
        assert run.scalars[step, "rollout/death_blind_percent_median"] == 0.0
        assert run.scalars[step, "ppo/update_count"] == 6
        assert run.scalars[step, "timing/train_seconds"] == 3
        assert run.scalars[step, "timing/eval_seconds"] == eval_seconds
        assert run.scalars[step, "timing/save_seconds"] == save_seconds
        # Evaluation logging takes four seconds, included only in Total.
        assert run.scalars[step, "timing/total_seconds"] == total_seconds
    assert run.calls == {"collect": 2, "update": 2, "evaluate": 1, "save": 1}
    assert run.scalars[0, "timing/setup_seconds"] == 9
    assert run.scalars[2, "timing/final_save_seconds"] == 0
    lines = [
        line
        for line in capsys.readouterr().out.splitlines()
        if not line.startswith("Evaluation |")
    ]
    assert len(lines) == 3
    for line in lines[:2]:
        assert " | Cleared blinds: 0 | " in line
    assert lines[0].endswith("Total: 5.00s | PPO updates: 6")
    assert lines[1].endswith("Total: 21.00s | PPO updates: 6")
    assert lines[2] == (
        "Train call | Total: 63.00s (excludes process startup and this summary)"
    )
    event_names = [name for name, _ in run.events]
    assert event_names.index("save") < event_names.index(lines[1])
    iteration_logs = [
        index for index, name in enumerate(event_names) if name == "rollout/episodes"
    ]
    assert event_names.index("save") < iteration_logs[1]
    assert run.clock[0] - 100 == 63


def test_final_save_is_separate_from_iteration_and_included_in_run_total(
    timed_trainer, capsys
):
    run = timed_trainer
    train(replace(run.config, iterations=1))
    assert run.calls == {"collect": 1, "update": 1, "evaluate": 0, "save": 1}
    assert run.scalars[1, "timing/total_seconds"] == 5
    assert run.scalars[1, "timing/save_seconds"] == 0
    assert run.scalars[1, "timing/final_save_seconds"] == 7
    lines = [
        line
        for line in capsys.readouterr().out.splitlines()
        if not line.startswith("Evaluation |")
    ]
    assert lines[-1] == (
        "Train call | Total: 42.00s (excludes process startup and this summary)"
    )
    event_names = [name for name, _ in run.events]
    assert event_names.index(lines[0]) < event_names.index("save")
    assert run.clock[0] - 100 == 42


@pytest.mark.parametrize(
    "stage, completed, weight, partial_seconds",
    [
        ("collect", 1, 1, 2),
        ("update", 1, 2, 5),
        ("evaluate", 2, 2, 10),
        ("save", 2, 2, 21),
    ],
)
def test_interruption_saves_current_weights_even_after_previous_checkpoint(
    timed_trainer, capsys, stage, completed, weight, partial_seconds
):
    run = timed_trainer
    run.state.interrupt = stage
    train(replace(run.config, evaluation_interval=1))
    assert len(run.saves) == 2
    assert run.saves[0][:2] == (1, 1)
    assert run.saves[1][:2] == (completed, weight)
    assert (run.saves[1][2] is None) == (stage in {"update", "evaluate"})
    assert run.scalars[completed, "timing/final_save_seconds"] == 7
    assert (2, "timing/total_seconds") not in run.scalars
    lines = [
        line
        for line in capsys.readouterr().out.splitlines()
        if not line.startswith("Evaluation |")
    ]
    assert len(lines) == 3
    assert lines[1] == "Training interrupted; saving current state"
    other_seconds = 21 + partial_seconds
    total_seconds = 9 + 21 + 7 + other_seconds
    assert lines[-1] == (
        f"Train call | Total: {total_seconds:.2f}s (excludes process startup and this summary)"
    )
    assert run.clock[0] - 100 == total_seconds


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="MPS unavailable"
            ),
        ),
    ],
)
def test_training_entry_point_saves_and_resumes_joint_policy(
    tmp_path, device, monkeypatch, capsys
):
    import simulation.rollout_pool as rollout_pool_module
    import simulation.trainer as trainer_module

    clock = [0.0]
    rollout_rewards = []
    update_configs = []
    collect = rollout_pool_module.collect_runs
    update = trainer_module.update_policy

    def timed_collect(*args, **kwargs):
        rollout_rewards.append(args[-1])
        result = collect(*args, **kwargs)
        clock[0] += 2.0
        return result

    def timed_update(*args, **kwargs):
        update_configs.append(args[-1])
        result = update(*args, **kwargs)
        clock[0] += 100.0
        return result

    monkeypatch.setattr(trainer_module, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(rollout_pool_module, "collect_runs", timed_collect)
    monkeypatch.setattr(trainer_module, "update_policy", timed_update)
    config = TrainingConfig(
        device=device,
        iterations=1,
        episodes_per_update=1,
        ppo_epochs=1,
        minibatch_size=2,
        horizon=3,
        model=ModelConfig(16, 2, 1),
        evaluation_interval=1,
        evaluation_episodes=1,
        checkpoint_path=str(tmp_path / "policy.pt"),
        tensorboard_log_dir=str(tmp_path / "logs"),
    )
    train(config)
    checkpoint = torch.load(config.checkpoint_path, weights_only=True)
    assert checkpoint["iterations_completed"] == 1
    assert checkpoint["evaluation"]["episodes"] == 1
    resumed_config = replace(
        config,
        resume_checkpoint=config.checkpoint_path,
        resume_optimizer=True,
        rewards=replace(config.rewards, small_blind=2.0, loss=-30.0),
        gamma=0.9,
    )
    train(resumed_config)
    checkpoint = torch.load(config.checkpoint_path, weights_only=True)
    assert checkpoint["iterations_completed"] == 2
    assert rollout_rewards == [config.rewards, resumed_config.rewards]
    assert update_configs == [config, resumed_config]
    assert checkpoint["training_config"]["rewards"] == asdict(resumed_config.rewards)
    assert checkpoint["training_config"]["gamma"] == resumed_config.gamma
    # Three accepted commands / two rollout seconds; exclude the PPO time.
    lines = capsys.readouterr().out.splitlines()
    evaluation_lines = [line for line in lines if line.startswith("Evaluation |")]
    assert len(evaluation_lines) == 2
    lines = [line for line in lines if not line.startswith("Evaluation |")]
    assert len(lines) == 4
    for line in lines[1::2]:
        assert line == (
            "Train call | Total: 102.00s (excludes process startup and this summary)"
        )
    for iteration, line in enumerate(lines[::2], start=1):
        assert line.startswith(
            f"Iteration {iteration} | Games: 1 | Avg ante: 1.00 | Avg round: 1.00 | "
        )
        assert "Success: 0.0% | Avg reward:" in line
        assert "Wins:" not in line and "Losses:" not in line
        assert line.endswith(
            " | Cleared blinds: 0 | Actions/s: 1.5 | Rejected: 0 | "
            "Avg actions/game: 3.0 | Total: 102.00s | PPO updates: 2"
        )
        assert "rollout/" not in line and "ppo/" not in line


@pytest.mark.parametrize(
    "raw, expected", [("true", True), ("false", False), ("1", True), ("0", False)]
)
def test_small_blind_mode_is_read_from_environment(monkeypatch, raw, expected):
    monkeypatch.setenv("BALATRO_SMALL_BLIND_ONLY", raw)
    assert TrainingConfig.from_env().small_blind_only is expected


def test_checkpoint_history_saves_are_all_included_in_iteration_timing(timed_trainer):
    run = timed_trainer
    train(replace(run.config, save_best_checkpoint=True, checkpoint_interval=2))
    assert run.calls["save"] == 3  # Best, historical snapshot, and latest.
    assert run.scalars[2, "timing/save_seconds"] == 21
    assert run.scalars[2, "timing/total_seconds"] == 35
    assert run.scalars[2, "timing/final_save_seconds"] == 0


def test_snapshot_schedule_is_independent_of_evaluation_and_keeps_scores_current(
    timed_trainer,
):
    run = timed_trainer
    train(
        replace(
            run.config,
            iterations=3,
            evaluation_interval=2,
            checkpoint_interval=1,
            save_best_checkpoint=True,
        )
    )
    assert run.calls["evaluate"] == 1
    assert [saved[0] for saved in run.saves] == [1, 1, 2, 2, 2, 3, 3]
    assert all(saved[2] is None for saved in run.saves if saved[0] != 2)
    assert all(saved[2] is not None for saved in run.saves if saved[0] == 2)


def test_evaluation_prints_separately_only_on_scheduled_updates(timed_trainer, capsys):
    run = timed_trainer
    train(replace(run.config, iterations=3, evaluation_interval=2))
    lines = capsys.readouterr().out.splitlines()
    evaluations = [line for line in lines if line.startswith("Evaluation |")]
    assert len(evaluations) == 1
    assert "Iteration: 2 | Games: 1 | Success: 0.0% (0/1)" in evaluations[0]
    assert "Seed: 1000000 | Actions: deterministic" in evaluations[0]
    assert (
        lines.index(evaluations[0])
        == next(i for i, line in enumerate(lines) if line.startswith("Iteration 2 |"))
        + 1
    )


def test_evaluation_summary_shows_wins_losses_and_cutoffs():
    from simulation.training_logging import format_evaluation_summary

    current = EvaluationMetrics(256, 0, 3, 50, 6, 0)
    best = EvaluationMetrics(256, 0, 3, 30, 0, 0)
    line = format_evaluation_summary(1800, current, 20260728, best)
    assert "Games: 256 | Success: 78.1% (200/256)" in line
    assert "Losses: 50 | Cutoffs: 6 | Seed: 20260728" in line
    assert "Best: 88.3%" in line
