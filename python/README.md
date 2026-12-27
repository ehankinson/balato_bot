# Training the paired Balatro agent

For the [standalone RTX 4070 benchmark](PERFORMANCE.md#rtx-4070-benchmark),
run this from the repository root with uv, Rust and an NVIDIA driver installed.

```sh
uv run --locked --python 3.14 python/benchmark_4070.py --cuda-rollouts
```

The benchmark includes the iteration 9,200 checkpoint. The training experiments
below refer to local profiles and checkpoint directories and are independent
of the benchmark.

The agent contains two independent `GamePolicy` networks in `PairedPolicy`:

- **Shop / strategy:** blind selection/skipping, shops, purchases, sales, rerolls,
  packs, and consumable use outside combat.
- **Blind:** play/discard decisions, card selection, consumables and reordering
  during combat. Its hand-ranking head belongs to this same blind network.

Each specialist has its own encoder, actor, value head, and PPO optimizer.
They share the visible game state and team objective, with no shared weights.
The phase router chooses who acts. A pack follows its recorded return phase.

## PPO divergence safeguard

Set `BALATRO_TARGET_KL=0.02` to limit how far each specialist moves during a
rollout update. Zero or an absent setting disables the check. This threshold
is independent of `BALATRO_CLIP_RATIO` and is measured in nats per action.

Before each optimizer step, the trainer estimates KL divergence from the
rollout policy to the current policy using the recorded full action log
probabilities. It averages `expm1(log_ratio) - log_ratio` across the entire
minibatch, weighting attention chunks by their number of decisions. If that
mean exceeds the threshold, it discards the pending gradients and skips the
rest of that specialist's PPO work for this iteration. Earlier optimizer steps
remain in place. The other specialist and the separate blind advice update
can still run. Both policies train again on the next rollout.

A line such as `KL stop: blind 0.0325` identifies the specialist that stopped.
The event log records each specialist's peak estimate and stop flag under
`ppo/shop_peak_kl`, `ppo/blind_peak_kl`, `ppo/shop_kl_stopped` and
`ppo/blind_kl_stopped`. The estimate is sampled before a step, so a large
step can still occur. No checkpoint is restored automatically.

## Training with action win probabilities

From `python/`, use the release engine with `GameBatch.resample_futures`.
Start the Ante 1 experiment with

```sh
uv run --no-sync --env-file ante1-branches.env -m simulation.trainer
```

The profile loads `tmp/ante1_finetune_256/latest.best.pt`, adds an action
value head to each specialist, resets the optimizers and runs 2,500 additional
updates of 64 Red deck, White stake games. Only the Ante 1 boss win (+100)
and death (−100) pay rewards. Hand recognition and winning selection training
are disabled. Saves go to `tmp/ante1_branches_64/` and events to
`runs/ante1_branches_64/`. Keep the source checkpoint in place. After an
interruption append `--resume-latest` to restore the new heads and optimizers
and finish the remaining updates. Every 25 updates the policy plays 1,024
fixed and 256 fresh evaluation games without search.

The original games finish before branching. At each branch interval, sample
up to one play/discard decision per visited blind and one shopping decision per
visited shop. Half the shop samples explicitly target the initial inventory.
Cap each specialist's sample at `BALATRO_BRANCH_POSITIONS_PER_ROLE` (8).
The sample comes from the current rollout only. Replay the recorded commands
and verify the public observation before comparing alternatives.

Each specialist predicts the probability of clearing the target ante for
each complete command, including the chosen source and cards. The shortlist
includes the greedy command when its legality is known. It covers different
kinds, pack slots, and alternative hands or discards, up to
`BALATRO_BRANCH_ACTIONS` (3–6). Skip positions with fewer than two commands.
For every candidate, force that one command then play both policies
deterministically to termination. All candidates get the same set of future
engine seeds. Drop a seed for the entire comparison if any candidate times
out. The profile uses `BALATRO_BRANCH_FUTURES=64`, up to 6,144 partial games
per update. Lower this to 8 or 16 for faster, noisier measurements.

Only the original games enter PPO. Afterwards each specialist takes one
gradient-clipped auxiliary Adam step using its own optimizer. Binary
cross-entropy fits the measured win fractions. A pairwise loss on policy
log probabilities favours better actions in proportion to their win-rate
gap. Ties teach the win predictor without a preference target. This separate
step is outside PPO's KL stop. During play the actor chooses commands directly.
The win predictor shares its encoder and learns alongside the actor.

`alternatives ahead` counts positions where a challenger beat the first
candidate. `win prediction MAE` is the mean absolute gap between pre-update
predictions and sampled win rates, averaged by position. It includes sampling
noise. Compare unassisted evaluations over elapsed time to judge progress.

For a control run, set `BALATRO_BRANCH_INTERVAL=0` and use separate
checkpoint and log paths. The same mechanism also supports the full
`ante2_terminal` curriculum via `ante2-branches.env`. Its new checkpoints
go to `tmp/ante2_action_values_w96/`.

## Ante 1 rewards

The `ante1` profile gives the team +100 for beating the boss and −100 for death.
All other actions earn zero, including skipping or clearing the Small and Big Blinds.

For full Ante 1 training with milestones, use `BALATRO_REWARD_PROFILE=ante1_milestone`
and `BALATRO_STOP_AFTER_ANTE=1`. Clearing Small, Big and Boss earns +10, +20 and
+100 respectively. Death costs 100 points. Skipping earns zero.

The first two mistakes per blind cost 10 points each, shared across both types.
`Missed plays` counts plays that fail to clear when a guaranteed win was available.
`Broken wins` counts discards that touch every guaranteed winning combination
in the current hand. A discard that leaves any such combination intact is free.
The engine checks before drawing replacements. Both counts include mistakes
after the penalty cap. Reordering, shopping and using consumables are free.
Success still requires beating the boss. The profile stays fixed for the run.

For the optional finishing exercise, set `BALATRO_REWARD_PROFILE=ante1_finish`
and `BALATRO_STOP_AFTER_ANTE=1`. Before each action during a blind, the engine
checks whether a legal hand is certain to clear the remaining target. If so,
each accepted action that leaves the blind uncleared costs 25 points, including
discards, reorders, consumables and lower-scoring plays. Any clearing hand is
fine. A missed win ending in death earns −125. The penalty can repeat while a
win remains available. Hidden cards and uncertain scores cannot certify a win.
`Delayed wins` counts these actions per training batch. Evaluation success
still measures boss clears. Switch back to `ante1` or the later ante profiles
to remove this incentive.

## Blind advice for Ante 1

Set `BALATRO_MODEL_USE_BLIND_ADVICE=true` for the paired model. At blind
selection the blind specialist uses the visible pre-deal state to estimate
its chance of clearing the offered blind and send 16 learned features to the
shop specialist. The shop still chooses the action. This is one-way communication
at selection only. It adds no rewards and never looks ahead at the draw.

Each completed, entered blind supplies a win or loss label for its own offer.
Skipped and unfinished blinds supply no label. Binary cross-entropy trains the
message and probability layers without changing the card-playing encoder.
PPO trains the shop to use the message and replays the original 17 values
even when both policies update concurrently. The estimate starts at 50% and
the receiver starts at zero influence. The log compares mean predicted odds
with the actual clear rate for those same completed blinds. Neither measures
full-ante success or tells us how skipped blinds would have played out.

For transfer, set `BALATRO_RESUME_CHECKPOINT` to the best Small Blind checkpoint,
`BALATRO_RESUME_OPTIMIZER=false`, `BALATRO_SMALL_BLIND_ONLY=false`,
`BALATRO_STOP_AFTER_ANTE=1` and `BALATRO_REWARD_PROFILE=ante1`. Keep all other
model dimensions and resource limits identical. Use new log and checkpoint
paths. The trainer keeps the source iteration number and adds the configured
iteration budget. To resume an interrupted advice run use its own environment
file with `--resume-latest`.

## First Small Blind practice

From `python/`, start a fresh pair with
`uv run --no-sync --env-file small-blind.env -m simulation.trainer`.
This runs 10,000 iterations with 1,024 games each and a KL threshold of 0.08.
Append `--resume-latest` only to continue this run after interruption.
Checkpoints go to `tmp/small_blind_kl08_w96/`.

Set `BALATRO_SMALL_BLIND_ONLY=true` and `BALATRO_REWARD_PROFILE=small_blind`. On Red Deck and White Stake each
game starts with the shop policy choosing whether to play the 300-point blind.
Selecting earns +5 immediately. Skipping ends the episode unsuccessfully for 0.
The blind policy earns +50 for clearing plus +1 per unused hand and −100 for
dying. With four starting hands, the combined total ranges from +58 for a
one-hand win to +55 for a fourth-hand win. A loss totals −95.
During this practice only, the shop return ends at selection.
With no entry reward configured (`small_blind_entry=None`), Small Blind mode
auto-enters for blind-only practice.
Use separate outputs for each stage. Set `BALATRO_EARLY_STOP_SUCCESS_RATE=0`
to run the full iteration budget. Switching back to Ante 1 requires the
`ante1` profile and disabling Small Blind mode.

### Small Blind finishing practice

From `python/`, start both runs in separate terminals without a resume flag.
Both start at iteration zero with the same initialization seed and training
deals. Each plays 1,280,000 training games (5,000 × 256 or 1,250 × 1,024).
Evaluation runs every 25,600 games. Logs and checkpoints are separate.

```sh
uv run --no-sync --env-file small-blind-finish-256.env -m simulation.trainer
uv run --no-sync --env-file small-blind-finish-1024.env -m simulation.trainer
```

Use `--resume-latest` only after an interruption. The `small_blind_finish`
profile gives the shop +5 for entering and zero for skipping. The blind
policy gets +50 for clearing and −100 for death, with no unused-hand bonus.
Whenever a guaranteed win exists before an action, each accepted action that
fails to clear costs another 5 points, including reorders and discards that
preserve a winner. There is no cap. Any winning hand qualifies. The engine
checks legal scores for feedback only and never forces the move.

`One-shot` is the percentage of training games won on the first play.
Opportunities count games where a one-play win was available at any point
up to that play, including before a discard. `Delayed wins` counts actions
throughout the blind. Evaluation success counts clears in any number of hands.
After comparison, the corresponding `ante1-256.env` and `ante1-1024.env`
profiles load each run's best checkpoint when launched separately.

### Small Blind hand recognition

These profiles start fresh and keep the finishing rewards, seeds and game
budgets above. They write separate checkpoints under
`tmp/small_blind_recognition_256` and `tmp/small_blind_recognition_1024`.

```sh
uv run --no-sync --env-file small-blind-recognition-256.env -m simulation.trainer
uv run --no-sync --env-file small-blind-recognition-1024.env -m simulation.trainer
```

After each rollout, the trainer samples one position before a play or discard
per game with an eligible action. Rust scores every legal play in that position.
The blind model learns to estimate points and recognize every play that covers
the remaining target. Positions with no winner also teach the model. Uncertain
scores are skipped. PPO still chooses actions. The labels never enter gameplay.

`BALATRO_HAND_RECOGNITION_WEIGHT=0.1` scales this extra loss during blind PPO
updates. Zero disables it by default. It requires the hand head and either
Small Blind selection practice or full Ante 1. The shop receives no recognition loss.

The first update and each evaluation interval show diagnostics on the new
training sample **before** updating. Among positions with a win available,
`Score pick wins` checks the highest predicted score and `Policy hand wins`
checks the preferred card subset if the bot plays. Neither measures how often
the bot actually plays that hand. Use evaluation success to compare runs.

### Full Ante 1 with hand recognition

From `python/`, start with the best 256-game Small Blind recognition checkpoint.

```sh
uv run --no-sync --env-file ante1-recognition-256.env -m simulation.trainer
```

The trainer loads `tmp/small_blind_recognition_256/latest.best.pt`, starts fresh
optimizers, and evaluates the whole ante before 5,000 additional iterations of
256 games. Iteration numbers continue from the source checkpoint. Both policies
share +100 for clearing the boss and −100 for dying. All other rewards are zero.
The blind model also learns from one sampled play or discard position per game
across all three blinds, skipping uncertain labels. Recognition weight is 0.1.

Every 100 iterations the trainer evaluates 1,024 fixed and 256 fresh games.
Checkpoints go to `tmp/ante1_recognition_256/`. After an interruption, append
`--resume-latest` to finish the remaining iterations.

### Ante 1 blind entry and shop bonuses

To compare against the terminal reward run, start a separate experiment from
the same Small Blind checkpoint in `python/`.

```sh
uv run --no-sync --env-file ante1-exploration-256.env -m simulation.trainer
```

The `ante1_exploration` profile pays +15 for selecting the Small or Big Blind
and another +15 for clearing each and reaching its shop. Each accepted skip
costs 50 points (−100 for skipping both). Entering the mandatory boss, shopping
and leaving the shop give zero. The most a game
can earn in bonuses is +60. The terminal rewards remain +100 for beating the
boss and −100 for dying. Both policies still learn from the final outcome.
The bonuses stay fixed throughout this experiment.

`Skipped both` measures the fraction of training games that skipped both
optional blinds. `Shops/game` counts optional blinds cleared per game.
Compare evaluation success across profiles because the reward scales differ.
Outputs go to `tmp/ante1_exploration_15_skip50_256/` and `runs/ante1_exploration_15_skip50_256/`.

### Fine-tune the best Ante 1 exploration checkpoint

From `python/`, run the following once the exploration run finishes.

```sh
uv run --no-sync --env-file ante1-finetune-256.env -m simulation.trainer
```

This loads both policies and optimizer states from the exploration run's
`latest.best.pt`. Both learning rates drop to 0.00005 for 2,500 more iterations
of 256 games. Rewards, hand recognition and evaluation settings stay unchanged.
Iteration numbers and training seeds continue from the best checkpoint, so
deals played after that checkpoint in the original run repeat first.
New checkpoints and logs go under `tmp/ante1_finetune_256/` and
`runs/ante1_finetune_256/`. Append `--resume-latest` only after interrupting
this fine-tuning run.

### Teach the blind policy to play winning hands

Start from the best fine-tuned Ante 1 checkpoint in `python/`.

```sh
uv run --no-sync --env-file ante1-selection-256.env -m simulation.trainer
```

This runs 2,500 more iterations of 256 games, restoring the paired policies
and optimizers from `tmp/ante1_finetune_256/latest.best.pt`. Both learning rates
stay at 0.00005. Checkpoints and logs go to `tmp/ante1_selection_256/` and
`runs/ante1_selection_256/`. Add `--resume-latest` only after an interruption.

The usual score practice still samples one play or discard position per game.
With `BALATRO_WINNING_SELECTION_WEIGHT=0.01`, training also checks every
accepted decision where playing cards was legal. It skips positions where the
engine cannot certify the scores or no hand covers the remaining target.
For the others, the blind policy learns to raise the probability of choosing
Play and selecting any winning combination. All winners count equally,
including exact clears. The loss uses the legal actions recorded at rollout
time and shares PPO's optimizer and KL stop. Zero disables this additional
loss. It requires hand recognition.

At the first update and evaluation intervals, `Played winner when available`
counts immediate winning plays divided by eligible decisions in that training
batch. Repeated opportunities in one game count separately. This measures
the actions actually taken before training on those labels. The trainer
never overrides a move or changes rewards. Use unassisted fixed and fresh
Ante 1 evaluations to judge progress.

## Learned deck summaries

The default `BALATRO_MODEL_DECK_TOKENS=0` keeps every catalogue row. A
positive budget adds separate learned pooling to each specialist. Each
query weights all visible card embeddings, including their multiplicity
features. The transformer sees at most the requested number of summaries.
The hand, Jokers, shop and action targets keep their original slots.
PPO updates the new weights along with the rest of the model.

To compare 8, 12 and 16 summaries using a full-catalogue checkpoint, run
from `python/` with a new output directory.

```sh
uv run --no-sync -m simulation.deck_practice tmp/ante2/extension_28500.best.pt tmp/deck_experiment --games 32 --epochs 12 --evaluation-games 128
```

The CPU experiment collects the teacher's Ante 4 Red Deck, White Stake
games once. It freezes the copied weights and teaches only the new queries
and offsets. Its loss matches legal action probabilities, the log probability
of the recorded action including conditional choices, the run representation
and critic value. It caches the practice batches in RAM. Evaluation uses
separate fixed seeds. Each student file starts at PPO iteration zero with
fresh optimizers. It contains both specialists and needs no teacher at runtime.

To start ordinary PPO from a student, match the teacher's width, heads,
depth and hand head, set the budget to match its file and choose separate
output paths. For example, with the Ante 4 profile loaded, use

```sh
uv run --no-sync --env-file .env env BALATRO_MODEL_DECK_TOKENS=12 BALATRO_RESUME_CHECKPOINT=tmp/deck_experiment/deck_12.pt BALATRO_RESUME_OPTIMIZER=false BALATRO_CHECKPOINT_PATH=tmp/deck_ppo/latest.pt BALATRO_TENSORBOARD_LOG_DIR=runs/deck_ppo python -m simulation.trainer
```

For a fresh wider pair, clear the resume checkpoint, disable optimizer
resume, use a new output directory and set `BALATRO_MODEL_WIDTH=96`.
Changing width changes the weight shapes. The experiment above preserves
the original width. See [deck measurements](PERFORMANCE.md#learned-deck-summaries).

For shared inference on one accelerator, set `BALATRO_CENTRALIZED_INFERENCE=true`.
The learner owns both specialists, and `BALATRO_ROLLOUT_WORKERS` sets the number
of Rust threads for each batch. The default remains the CPU process pool. See
[shared inference setup](PERFORMANCE.md#shared-inference) for the benchmark,
device settings and limits.

The batched decoder requires the Rust extension from this branch. From
`python/`, rebuild after switching branches. Use a Python environment with the
appropriate PyTorch build for your device.

```sh
uv run --no-sync maturin develop --release --manifest-path ../balatro_engine/Cargo.toml --uv
```

See [performance measurements and CUDA benchmarks](PERFORMANCE.md) for the
RTX 4070 commands. Checkpoints and local `.env` files stay outside Git. The
checked-in `.env.example` starts a fresh Ante 1 run. The local Ante 4 profile
described below needs the existing paired checkpoint.

From `python/`, start the configured Ante 4 run with:

```sh
uv run --env-file .env -m simulation.trainer
```

The current `.env` continues the **best Ante 2 pair at iteration 27,700 (909/1,024 wins)**.
Previous checkpoints are preserved. After interruption, continue the paired
run rather than starting from that source again:

```sh
uv run --env-file .env -m simulation.trainer --resume-latest
```

The profile plays Red deck / White stake through the end of Ante 4, with normal
boss effects. It stops before the Ante 4 boss shop. Settings are:

- 1,024 training games per PPO iteration across eighteen rollout workers. Each
  worker collects 56 or 57 games in one batch with a capacity of 64. Changing
  the batch size changes the order of stochastic draws.
- Training game seeds start at `BALATRO_SEED + completed_iterations *
  BALATRO_EPISODES_PER_UPDATE`. Increasing the game count at resume skips
  ahead. Reducing it can reuse earlier seeds. The trainer checks upcoming
  training seeds against the fixed evaluation range when fresh
  evaluation is enabled.
- Six CPU threads for model updates; each rollout worker uses one thread.
- `BALATRO_PARALLEL_PPO=true` runs the independent CPU specialists concurrently
  after computing shared team targets; shuffles retain the sequential RNG order.
- Both PPO optimizers use learning rate **0.0001** and entropy coefficient **0.01**.
- PPO critic MSE uses `BALATRO_VALUE_LOSS_COEFFICIENT` (default `0.5`). This
  controls its gradient contribution without rescaling rewards, returns,
  advantages, or the reported raw value loss. The main run retains this default;
  isolated experiments can override it without editing the PPO implementation.
- `BALATRO_PREFETCH_PPO=false` keeps CPU preparation on the learner thread.
  Enable [PPO prefetch](PERFORMANCE.md#ppo-prefetch) to prepare the next
  chunk on a CPU worker while the current one trains. GPU learners require
  `BALATRO_PARALLEL_PPO=false`.
- `BALATRO_CACHE_PPO_INPUTS=false` keeps preparation per minibatch. Setting
  it to `true` reuses CPU feature tables across epochs at higher memory cost.
  See [Mac measurements](PERFORMANCE.md#ppo-input-preparation).
- Two PPO epochs, minibatch size 256 per specialist. With four times as many
  games, expect about four times as many optimizer steps per iteration at the
  same average game length. Evaluation intervals still count
  iterations.
- At baseline and every 100 iterations, evaluate deterministic actions separately on
  1,024 fixed games starting at seed 20260728 and 256 fresh random games.
  CPU evaluation reuses the rollout workers. Each worker returns compact results
  in seed order.
  Only fixed games determine best checkpoints and early stopping.
  Fresh games use a local sampler seeded by the fixed seed plus the iteration,
  drawing distinct seeds from the upper half of the unsigned 64-bit range.
  Set `BALATRO_FRESH_EVALUATION_EPISODES=0` to disable them. Logs report
  `evaluation/win_rate` and `fresh_evaluation/win_rate` separately.
- 5,000 additional PPO iterations, ending at iteration 32,700 unless the success target is met.
- Stop after three consecutive scheduled evaluations reach at least 90% success.
  `BALATRO_EARLY_STOP_SUCCESS_RATE=0.90` sets the target and
  `BALATRO_EARLY_STOP_EVALUATIONS=3` sets the required streak. A result below the
  target resets the streak; a rate of `0` disables early stopping. With 1,024 games,
  reaching 90% requires at least 922 wins. Startup baselines do not count.
  The streak is saved in checkpoints and restored on resume when the evaluation
  task and target settings match. Changing those settings resets the streak.
  The stopping iteration is saved before training exits normally.

Outputs are `tmp/ante4/restart_32700.pt`, `tmp/ante4/restart_32700.best.pt`, and
`runs/paired_ante4_restart_32700`. The completed run and its best checkpoint remain
in `tmp/ante2/extension_28500*.pt`. One checkpoint contains both policies, both PPO optimizer
states and curriculum metadata.
Best checkpoints are selected by the complete pair's evaluation success.
A checkpoint resumes the matched pair rather than mixing independently chosen
shop and blind weights.

## Shared rewards and learning

Amounts are in `simulation/reward.py`, selected by
`BALATRO_REWARD_PROFILE=ante4`:

| Outcome | Team reward |
| --- | ---: |
| Any blind cleared in Antes 1–3 | 0 |
| Ante 4 Small Blind clear | +25 |
| Ante 4 Big Blind clear | +50 |
| Ante 4 Boss Blind clear (success) | +75 |
| Death in Ante 1 | -100 |
| Death in Ante 2 | -75 |
| Death in Ante 3 or 4 | -50 |

Death penalties add to rewards already earned. Clearing both early Ante 4
blinds and losing to its boss earns +25 overall and counts as a loss.

Discard, rejected-action, and Joker inventory shaping are disabled for this
profile. The game emits one reward stream; rewards are not counted twice.

Rollouts use a fixed snapshot of the pair. Returns and GAE are computed over
complete game trajectories, including boundaries between the two policies.
The next state's value comes from whichever specialist controls that state.
Only after computing those targets are decisions separated by owner for PPO.
Consequently shop decisions receive feedback from subsequent blind outcomes.
Each optimizer updates only its specialist, and both finish before new games
are collected. Scalar logs include `ppo/shop_update_count` and
`ppo/blind_update_count`.

During PPO replay, the [final attention layer](PERFORMANCE.md#final-attention-layer-during-ppo)
uses all game context but computes outputs only for the run token and the
collections needed by the saved actions. Both specialists use this automatically.

The blind model [shares first-layer calculations across legal hands](PERFORMANCE.md#sharing-computation-across-candidate-hands)
during play and PPO. Existing model and optimizer checkpoints work
unchanged. Floating-point rounding can affect close decisions.

Checkpoints also record the native engine's game-rules version. A resume after
the Black Hole pack-generation correction keeps both policies, both PPO
optimizers, and the iteration budget. It discards outdated evaluation grades. The previous best is archived under `checkpoints/*.rules_1.*.best.pt`
before the corrected-rule baseline is saved. Earlier win rates are not directly
comparable across engine versions.

Black Hole uses a separate 3-in-1,000 replacement roll for eligible Celestial
and Spectral pack slots, including Omen Globe's Spectral draws. It is excluded
from ordinary Spectral pools, shop offers, and Joker-generated Spectrals.
Telescope's forced first Planet and ordinary duplicate suppression remain in
effect; Showman can permit duplicates. Rebuild the native engine after Rust
changes before restarting Python training.

## Evaluation and analysis

Evaluation prints full-objective success and Ante 1 completion separately.
Training success uses sampled actions; evaluation chooses the highest-probability
legal actions. Compare the fixed evaluation results when assessing progress.

```sh
uv run -m simulation.eval tmp/ante4/restart_32700.best.pt --decks Red --stake White --stop-after-ante 4 --episodes 1024 --seed 20260728
```

Scalar event files are written under `runs/paired_ante4_restart_32700`, including training
reward/success, evaluation success, Ante 1 survival, per-policy update counts,
and blind forecasts when enabled. Optional graph viewer:

```sh
uv run tensorboard --logdir runs/paired_ante4_restart_32700 --host 127.0.0.1 --port 6006 --reload_interval 5
```

Standalone `simulation.hand_practice` loads/saves a complete pair and trains
only its blind member. `simulation.training_benchmark` measures paired rollout
and PPO; `simulation.benchmark` is a lower-level specialist microbenchmark.

See [PERFORMANCE.md](PERFORMANCE.md) for measured CPU/GPU comparisons,
worker/thread settings, and the limits of extrapolating to later antes.

## Archived models

Old single-policy checkpoints remain untouched. Paired training rejects their
architecture; the fresh run does not import their weights. Explicit conversion
is available for separate experiments:

```sh
uv run -m simulation.convert_checkpoint SOURCE DESTINATION
```

Conversion copies an archived policy into independent shop and blind networks,
resets PPO optimizers, and preserves the source. It is never applied implicitly.
Local `.env` profiles, models, checkpoints, and generated run data are ignored
by Git; `.env.example` is the committed configuration template.
