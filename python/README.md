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

From `python/`, start the configured fresh run with:

```sh
uv run --env-file .env -m simulation.trainer
```

The current `.env` uses **fresh random weights for both policies**. The resume
source is blank; previous checkpoints are preserved. Do not pass
`--resume-latest` on this first launch. After interruption, continue the paired
run with:

```sh
uv run --env-file .env -m simulation.trainer --resume-latest
```

The profile plays Red deck / White stake through the end of Ante 1, with normal
boss effects. It stops before the Ante 1 boss shop. Settings are:

- 256 training games per PPO iteration; four rollout workers, batch size 16.
- Learning rate **0.0001** for each PPO optimizer and blind hand rehearsal.
- Two PPO epochs, minibatch size 256 per specialist.
- Fixed 256-game deterministic evaluation every 100 iterations.
- 10,000 PPO iterations for this fresh run.

Outputs are `tmp/paired_ante1.pt`, `tmp/paired_ante1.best.pt`, and
`runs/paired_ante1`. One checkpoint contains both policies, both PPO optimizer
states, the blind rehearsal optimizer, replay queues, and curriculum metadata.
Best checkpoints are selected by the complete pair's evaluation success.
A checkpoint resumes the matched pair rather than mixing independently chosen
shop and blind weights.

## Shared rewards and learning

Amounts are in `simulation/reward.py`, selected by
`BALATRO_REWARD_PROFILE=ante1`:

| Outcome | Team reward |
| --- | ---: |
| Small Blind clear | +10 |
| Big Blind clear | +25 |
| Boss Blind clear | +50 |
| Death | -100 |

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

## Blind hand rehearsal

Every **10 PPO iterations**, **100 supervised updates** teach only the blind
specialist to rank legal hands using the native scorer. This is an auxiliary
loss, not an extra game reward. It cannot change shop weights or its PPO
optimizer. Native scores never enter either policy's inference observations.
Concealed or random scoring that cannot supply certain labels is skipped.

The rolling queue contains the latest **2,500 reached boss encounters** from
training games, from Ante 1. Each encounter retains its full command
prefix and only that boss's actions, preserving acquired Jokers, upgrades,
deck changes, and boss effects. Each update samples up to 32 questions from
this queue. Replays are stored in `tmp/paired_ante1.boss-replay.json` and in the
checkpoint.

A separate fixed holdout contains up to 64 evaluation boss encounters and up
to 256 scoreable questions. Evaluation seeds and held-out records cannot enter
PPO or rehearsal training. Practice-sample accuracy is training accuracy;
held-out accuracy measures separate situations. Both are printed before and
after rehearsal. Changing the ante target refreshes the holdout, while normal
resumes retain its identities. Interrupted rehearsal resumes before the next
PPO iteration.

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
uv run -m simulation.eval tmp/paired_ante1.best.pt --decks Red --stake White --stop-after-ante 1 --episodes 256 --seed 20260728
```

Scalar event files are written under `runs/paired_ante1`, including training
reward/success, evaluation success, Ante 1 survival, per-policy update counts,
and hand rehearsal measurements. Optional graph viewer:

```sh
uv run tensorboard --logdir runs/paired_ante1 --host 127.0.0.1 --port 6006 --reload_interval 5
```

Standalone `simulation.hand_practice` loads/saves a complete pair and trains
only its blind member. `simulation.training_benchmark` measures paired rollout
and PPO; `simulation.benchmark` is a lower-level specialist microbenchmark.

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
