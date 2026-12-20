# Training the paired Balatro agent

The agent contains two independent `GamePolicy` networks in `PairedPolicy`:

- **Shop / strategy:** blind selection/skipping, shops, purchases, sales, rerolls,
  packs, and consumable use outside combat.
- **Blind:** play/discard decisions, card selection, consumables and reordering
  during combat. Its hand-ranking head belongs to this same blind network.

Each specialist has its own encoder, actor, value head, and PPO optimizer.
They share the visible game state and team objective, with no shared weights.
The phase router chooses who acts; a pack follows its recorded return phase.
There is no learned coordinator or separate inference-time hand scorer.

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
  training seeds against the fixed evaluation range when rehearsal or fresh
  evaluation is enabled.
- Six CPU threads for model updates; each rollout worker uses one thread.
- `BALATRO_PARALLEL_PPO=true` runs the independent CPU specialists concurrently
  after computing shared team targets; shuffles retain the sequential RNG order.
- Both PPO optimizers use learning rate **0.0001** and entropy coefficient **0.01**.
  Blind rehearsal keeps its previous rate of **0.0001** via
  `BALATRO_HAND_REHEARSAL_LEARNING_RATE`. A blank or absent override uses the PPO rate.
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
  same average game length. Evaluation and rehearsal intervals still count
  iterations.
- At baseline and every 100 iterations, evaluate deterministic actions separately on
  1,024 fixed games starting at seed 20260728 and 256 fresh random games.
  CPU evaluation reuses the rollout workers. Each worker returns compact results
  in seed order and supplies boss replays only while the holdout needs entries.
  Only fixed games determine best checkpoints, early stopping and rehearsal holdouts.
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
states, the blind rehearsal optimizer, replay queues, and curriculum metadata.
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
during play, PPO and rehearsal. Existing model and optimizer checkpoints work
unchanged. Floating-point rounding can affect close decisions.

## Blind hand rehearsal

Every **10 PPO iterations**, **100 supervised updates** teach only the blind
specialist to predict legal hand scores using the native scorer. Score regression
and a tie-aware highest-score recognition loss train the score-prediction output,
not the policy's action-preference logits. This is an auxiliary
loss, not an extra game reward. It cannot change shop weights or its PPO
optimizer. Native scores never enter either policy's inference observations.
Concealed or random scoring that cannot supply certain labels is skipped.

Real rollouts keep using the policy's choices. Rehearsal reconstructs those
boss encounters and labels the opening hand and later states after actual plays,
discards and other actions. It never substitutes the oracle's preferred play.
`GamePolicy.predict_best_hand` answers which hand has the highest predicted
score; `choose`/`select_hand` and game decoding use the policy's playing preferences.
The score and policy outputs share hidden layers, so auxiliary updates can still
indirectly change behavior; this is not an isolated or frozen scoring model.

The rolling queue contains the latest **2,500 reached boss encounters** from
training games, across all four antes. Each encounter retains its full command
prefix and only that boss's actions, preserving acquired Jokers, upgrades,
deck changes, and boss effects. Each update samples up to 32 questions from
this queue. Replays are stored in `tmp/ante4/restart_32700.boss-replay.json` and in the
checkpoint.

Checkpoints also record the native engine's game-rules version. A resume after
the Black Hole pack-generation correction keeps both policies, both PPO
optimizers, and the iteration budget, but discards old seed/command rehearsal
histories and old evaluation grades. New games rebuild the queue and fixed
holdout. The previous best is archived under `checkpoints/*.rules_1.*.best.pt`
before the corrected-rule baseline is saved. Earlier win rates are not directly
comparable across engine versions.

Black Hole uses a separate 3-in-1,000 replacement roll for eligible Celestial
and Spectral pack slots, including Omen Globe's Spectral draws. It is excluded
from ordinary Spectral pools, shop offers, and Joker-generated Spectrals.
Telescope's forced first Planet and ordinary duplicate suppression remain in
effect; Showman can permit duplicates. Rebuild the native engine after Rust
changes before restarting Python training.

A separate fixed holdout contains up to 64 evaluation boss encounters and up
to 256 scoreable questions. Evaluation seeds and held-out records cannot enter
PPO or rehearsal training. Practice-sample accuracy is training accuracy;
held-out accuracy measures separate situations. Both are printed before and
after rehearsal. Changing the ante target refreshes the holdout, while normal
resumes retain its identities. Interrupted rehearsal resumes before the next
PPO iteration.

Printed held-out accuracy and score quality now measure **score recognition**,
using predicted scores rather than playing preferences. Policy top-score choice
rate is a separate diagnostic, not a rehearsal objective. Earlier logs measured
policy preferences, so their accuracy percentages are not directly comparable.
Score recognition can improve even when a strategic policy chooses another hand.

Existing paired weights and both PPO optimizers resume unchanged. Rehearsal
state version 3 records the new objective. Loading an older rehearsal state keeps
its replay queues and progress, but resets only the auxiliary Adam history to
discard momentum from the old policy-ranking objective. Standalone hand practice
likewise resets old blind practice optimizer history when changing objectives.

The main settings are `BALATRO_HAND_REHEARSAL_INTERVAL=10`,
`BALATRO_HAND_REHEARSAL_UPDATES=100`,
`BALATRO_HAND_REHEARSAL_CAPACITY=2500`, and
`BALATRO_HAND_REHEARSAL_BATCH_SIZE=32`. An interval of zero disables rehearsal.
It requires a positive full-ante target and an enabled blind hand head.

## Evaluation and analysis

Evaluation prints full-objective success and Ante 1 completion separately.
Training success uses sampled actions; evaluation chooses the highest-probability
legal actions. Compare the fixed evaluation results when assessing progress.

```sh
uv run -m simulation.eval tmp/ante4/restart_32700.best.pt --decks Red --stake White --stop-after-ante 4 --episodes 1024 --seed 20260728
```

Scalar event files are written under `runs/paired_ante4_restart_32700`, including training
reward/success, evaluation success, Ante 1 survival, per-policy update counts,
and hand rehearsal measurements. Optional graph viewer:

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
