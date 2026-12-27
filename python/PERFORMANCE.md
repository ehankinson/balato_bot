# Training performance

## Learned deck summaries

The full-catalogue pair at iteration 27,700 taught three students. Each
copied the existing weights and learned only its shop and blind pooling
queries and offsets. Each slot computes a softmax over the visible cards.
The main transformer adds the log of visible row count divided by active
slot count to each summary key. This compensates for fewer keys without
assuming each summary corresponds to a particular rank or suit. Empty
catalogues contribute no visible keys. Resource checks conservatively
use the original catalogue length.

The [practice command](README.md#learned-deck-summaries) used four workers
to sample 32 training games from seed 12345. Each student saw 1,984 shop
decisions and 3,197 blind decisions over 12 epochs. No games from the fixed
evaluation range starting at seed 20260728 were used for distillation.

| Model | Ante 4 clears on 128 fixed games | Median PPO time |
|---|---:|---:|
| Full catalogue | 58 (45.3%) | 2.345 s |
| 8 learned slots | 46 (35.9%) | 2.028 s |
| 12 learned slots | 56 (43.8%) | 2.018 s |
| 16 learned slots | 51 (39.8%) | 2.076 s |

The 12-slot student and teacher each cleared 195 of 512 additional games
(38.1%) sampled with fresh evaluation seed 823414. Neither had cutoffs
or rejections. Equal counts do not establish identical play or long-run
learning performance.

### Width comparison

| Fresh pair with 12 slots | Total parameters | Median PPO time |
|---|---:|---:|
| Width 64, depth 2, four heads | 991,532 | 1.984 s |
| Width 96, depth 2, four heads | 2,015,660 | 2.563 s |

Both tables time PPO on the same frozen 4,324 decisions collected by
the full model from 32 separate games (first seed 7103545). The M5 Pro
ran parallel specialists on six CPU threads. Each trial restored its own
weights and created fresh Adam optimizers, with two epochs, shuffle seed
12346, minibatches of 256 and 36 updates. The six variants ran in shuffled
order for one warmup and three measured trials each. Replaying the same
traces across different policies is a timing diagnostic only. Those updates
were discarded. These figures exclude game collection, evaluation, rehearsal
and checkpoint writes. The width comparison measures cost only.

## Deck catalogue cost and decision sensitivity

Use `--deck-profile` on a training benchmark to inspect a checkpoint without
writing a training run. For example, from `python/` run

```sh
uv run --no-sync -m simulation.training_benchmark --checkpoint tmp/ante2/extension_28500.best.pt --ante4 --device cpu --parallel-ppo --threads 6 --episodes 32 --horizon 4096 --rollout-batch-size 16 --minibatch-size 256 --repeats 4 --deck-profile
```

After timing, the benchmark restores the initial weights and replays the
first shuffled epoch without optimizer steps. For each specialist it counts
padded rows and query-key pairs per head, including the shorter final
readout. The hypothetical count without deck rows keeps chunk boundaries
fixed. These counts describe attention dimensions, not time savings.

The second forward pass masks deck keys while keeping the same tensor
shapes. Compare `top_legal_kind_changed` with `multiple_legal_kinds` to
measure how often the top legal action kind changes when there is a choice.
This cannot detect picking different cards or buying a different item
within the same action kind. No masks or weights are saved.

### M5 Pro experiment

A frozen Red Deck, White Stake Ante 4 sample from checkpoint 27,700 used
32 games starting at seed 7103545, sampling seed 12345 and shuffle seed
12346. The example command above uses its own single seed for collection.

| Specialist | Deck rows / padded rows | Top legal kind changed / decisions with a choice |
|---|---:|---:|
| Shop | 86,808 / 159,466 | 36 / 1,535 (2.3%) |
| Blind | 157,896 / 272,222 | 380 / 2,751 (13.8%) |

Deck rows accounted for 56.7% of padded inputs. Removing them would cut
the per-head attention pair count from 53,565,640 to 12,674,600. Sharing
identical cards through the first query, key and value projections had
overlapping warm PPO timings with the baseline (2.34 vs 2.38 seconds
median). Once attention mixes in the game state, identical cards can
require different representations.

An isolated experiment averaged groups of four adjacent catalogue embeddings
and weighted each group's attention by its visible row count. On 4,324
frozen decisions, three warm CPU trials per version gave median PPO times
of 2.36 seconds with full decks and 2.02 seconds with grouping for both
specialists. The replay actions came from the full policy, so these timings
only measure computation. Restoring the original weights and playing the
same 128 deterministic games starting at evaluation seed 20260728 gave

| Catalogue representation | Ante 4 clears |
|---|---:|
| Full for both | 58/128 |
| Grouped for shop only | 52/128 |
| Grouped for both | 8/128 |

These results measure immediate transfer from the existing checkpoint.
They do not establish how a model trained with grouping would play. The
trainer retains full catalogue attention.

## Batch-first PPO attention

During replay the learner keeps the game dimension first. The existing
attention weights project all queries, keys and values together in earlier
layers. The final layer projects just the requested queries and still uses
all keys and values. Each head views the projection directly. One visibility
mask broadcasts over heads and queries, with True marking a visible key.
The residuals, pre-normalization, activation and zero dropout match the
policy's transformer layers. Gameplay still uses the full
encoder. The checkpoint layout and training settings are unchanged.

On an M5 Pro, six warm PPO runs per version used the same 32 frozen Ante 4
games from checkpoint 27,700, six CPU threads, concurrent specialists,
two epochs, 4,324 decisions and 36 optimizer steps. Each run restored
the weights, Adam state and shuffle seed. The versions ran in alternating
order within pairs after a warmup each.

| PPO replay | Median | Range |
|---|---:|---:|
| Previous | 2.517 s | 2.456–2.938 s |
| Batch-first | 2.363 s | 2.300–2.449 s |

The median fell 6.1%. Gradients and outputs match the full policy within
floating-point tolerance. Different rounding can affect later training.
A separate CPU profiler check on 32 mixed observations counted 6,708,960
destination elements in `aten::copy_` calls before the change and
2,420,896 after it across one policy forward and backward pass. That
count measures tensor elements, not bytes or elapsed time.

One isolated 1,024-game iteration from checkpoint 27,700 also reproduced
the earlier workload of 161,056 accepted actions, zero rejections and 1,260
optimizer steps. The table excludes startup and baseline evaluation. These
are individual runs at different times, so the savings are approximate.

| Stage | Previous | Batch-first |
|---|---:|---:|
| Gameplay | 18.70 s | 18.27 s |
| PPO and replay capture/export | 97.05 s | 90.64 s |
| Iteration | 115.75 s | 108.91 s |

A separate experiment identified 136 distinct deck inputs in 13,376 shop
catalogue rows. Grouping exact duplicates and restoring their positions
took enough time that the three warm trials overlapped the baseline
(2.48 versus 2.52 seconds median). The trainer keeps the original encoder.

## PPO prefetch

With `BALATRO_PREFETCH_PPO=true`, each active specialist has one CPU thread
preparing its next attention chunk. The trainer still finishes all rollouts
with one snapshot of the model before computing shared advantages. A chunk
is the part of a minibatch that fits the attention budget.

```mermaid
sequenceDiagram
    participant R as CPU game workers
    participant P as CPU preparation
    participant L as Learner
    R->>P: Completed games and saved decisions
    P->>L: First chunk
    par Next inputs
        P->>P: Prepare chunk 2
    and Current update
        L->>L: Transfer and train chunk 1
    end
    P->>L: Second chunk
    L->>L: Train through the last minibatch
    L->>R: Updated weights for the next iteration
```

The worker prepares observation tensors, replay indices and the list of
collections needed for attention. It can also gather from the optional PPO
input cache. The learner owns all device transfers, conditional decoding,
forward passes, gradient accumulation and optimizer steps. Only one future
can be pending per specialist. Each minibatch still gets one optimizer
step even when split. The trainer waits for preparation to finish before
checkpointing or starting another iteration, including after interruption.

For a GPU learner with CPU rollouts, use multiple rollout workers, leave
`BALATRO_CENTRALIZED_INFERENCE=false`, set `BALATRO_PARALLEL_PPO=false` and
choose `BALATRO_DEVICE=mps` or `cuda`. The local Mac profile keeps the
faster concurrent CPU learner. The trainer prints the learner device at
startup when prefetch is enabled.

To compare on a frozen CPU rollout without writing training checkpoints,
run this command from `python/` with and without `--prefetch-ppo`. Replace
`mps` with `cuda` for the RTX 4070. Use `--device cpu --parallel-ppo --threads 6`
for the local CPU comparison. Use the same rollout settings and compare
the reported warm medians. The benchmark creates fresh Adam optimizers.

```sh
uv run --no-sync -m simulation.training_benchmark --checkpoint tmp/ante2/extension_28500.best.pt --ante4 --device mps --threads 1 --episodes 32 --horizon 4096 --rollout-batch-size 16 --minibatch-size 256 --repeats 4 --prefetch-ppo
```

### M5 Pro comparison

An isolated experiment collected 32 full Ante 4 games once on CPU with
the paired checkpoint at 27,700. Each repeat restored the model, Adam state
and shuffle seed, replayed 4,324 decisions for two epochs and completed 36
optimizer steps with minibatches of 256. Device synchronization surrounded
each timed PPO call. These are PPO times only. They exclude gameplay,
replay export, evaluation and hand rehearsal.

| Learner | Sequential preparation | Prefetch |
|---|---:|---:|
| CPU, six threads and parallel specialists | 2.51 s | 2.52 s |
| Metal, one CPU thread and serial specialists | 8.14 s | 7.97 s |

Each cell is the median of three interleaved trials after one warmup per
device. The initial Metal pass took 47.52 seconds. Warm Metal times ranged
from 7.83 to 8.23 seconds without prefetch and 7.66 to 9.83 seconds with
prefetch. The ranges overlap. This sample shows no clear speedup, and CUDA
has not been measured.

A separate Metal trial kept prefetch enabled and compared ordinary input
transfers with nonblocking transfer requests. Warm medians were 7.68 and
7.50 seconds with overlapping ranges. The trainer retains ordinary transfers.

## Final attention layer during PPO

PPO replays saved actions. A minibatch that only needs the action kind and
critic value reads the run token. Replaying a hand choice also needs card
rows. A shop purchase can need the shop item rows. The learner takes the
union of collections referenced by the choices in each attention chunk.

```mermaid
flowchart TD
    A[All observation tokens] --> B[Earlier transformer layers]
    B --> K[All keys and values with the original padding mask]
    B --> Q[Run token and requested collection queries]
    T[Saved PPO choices] --> Q
    Q --> F[Final attention layer]
    K --> F
    F --> N[Residual and feed-forward calculations on requested rows]
    N --> V[Critic value and action logits]
    N --> R[Replay saved actions]
    V --> L[PPO loss]
    R --> L
```

The final layer can compute each query independently because keys and
values come from the inputs to that layer. Every earlier layer still updates
all tokens. The final feed-forward network and layer normalization operate
on individual rows. Gradients therefore reach contextual features such as
the deck catalogue through keys and values even if no action directly
selects them. The original collection order and local slot indices are
preserved. Gameplay and evaluation retain full outputs.

The optimization runs for both specialists, with or without the input cache.
Weights and optimizer checkpoints keep their existing layout. Floating-point
operation order can change, so subsequent training can diverge. The trainer
accumulates per-specialist loss reports in CPU float64 to reduce rounding
when summing positive and negative minibatch losses. This leaves model and
gradient precision unchanged.

### Mac measurements

The baseline and optimized trainer each ran one isolated Ante 4 iteration
from checkpoint 27,700 using the local profile of 1,024 games, two epochs,
minibatches of 256 and concurrent CPU specialists. Both recorded 161,056
accepted actions, zero rejections, 1,260 optimizer steps, identical boss
replays and 20.1% sampled wins. These wins came from the initial policy
before the optimizer steps, so they cannot measure learning quality.

| Stage | Previous | Selective final queries |
|---|---:|---:|
| Gameplay | 18.26 s | 18.70 s |
| PPO and replay capture/export | 113.70 s | 97.05 s |
| Total | 131.96 s | 115.75 s |
| Peak process RSS | 3.19 GB | 3.07 GB |

Neither run included scheduled evaluation or hand rehearsal. Some short
tests overlapped the baseline. Treat the 12.3% total reduction as an estimate.

A preliminary final-layer probe on 32 frozen games needed 103,807 of
430,877 padded output rows across one pass. Using six CPU threads and
three warm repeats, the median forward and backward times for that layer
fell from 142 and 287 ms to 57 and 128 ms. The probe used a squared-output
loss on the requested rows. The baseline gathered those outputs after full
attention. The prototype gathered queries before attention using slices,
while the trainer uses an index tensor.

The end-to-end PPO comparison reused the same 4,324 decisions, two epochs
and 36 optimizer steps per repeat. Four runs of each implementation were
interleaved, restoring initial weights, Adam state and shuffle seed each
time. Median PPO time fell from 2.878 to 2.487 seconds (13.6%). The
observed ranges were 2.864–2.933 and 2.472–2.607 seconds respectively.

## Sharing computation across candidate hands

The trained hand head's first layer is linear. For eight playable cards there
are up to 218 legal plays. The scorer computes one baseline vector with every
card held, then computes how each card would change that vector in each of
the five play positions. A layout matrix selects the baseline and the changes
for each legal play. The next layer still sees every candidate individually.

```mermaid
flowchart TD
    H[Encoded game and eight cards] --> A[One baseline with every card held]
    H --> B[Eight cards × five possible positions]
    A --> C[Combine the contributions for each legal play]
    B --> C
    C --> D[Up to 218 candidate vectors]
    D --> E[Nonlinear layers]
    E --> F[Action preference]
    E --> G[Predicted log score]
```

For each selected card the change subtracts its held-card weights, adds
the weights for its play position, updates visible rank and suit counts,
and adds one fifth of the selection-size weight. Layouts group questions
with identical legal choices. Results return in original game and candidate
order. The cache stores only the fixed selection matrix. Weights and card
representations are recomputed every forward pass. All parameter names and
shapes are unchanged.

The rearranged sums introduce small floating-point differences. On one
sample of 581 play decisions from 32 seeded Ante 4 games, all top policy
choices and top predicted scores matched the original implementation.
Across 130,202 candidates the maximum absolute changes were 0.000025 in
policy logits and 0.000021 in predicted log scores. Near ties and later
optimizer updates can still lead to different trajectories.

### Mac timings

A six-thread CPU microbenchmark reused detached transformer outputs for
the 581 play decisions across 11 batches. Median forward time fell from
87.2 to 48.0 ms and backward time from 115.1 to 60.0 ms. These medians
exclude one warmup and use four alternating repeats. The backward probe
used mean squared policy logits to exercise the hand head and its input
gradients. It excluded the transformer backward pass.

| Full 1,024-game Ante 4 trial | Previous | Shared projections |
|---|---:|---:|
| Gameplay | 18.77 s | 18.63 s |
| PPO and replay export | 118.07 s | 112.02 s |
| Total | 136.84 s | 130.66 s |
| Peak process RSS | 3.20 GB | 3.28 GB |

Both runs used the same iteration 27,700 checkpoint, 161,056 accepted
actions, zero rejections, 1,260 PPO steps and identical exported boss
replays. Both sampled win rates were 20.1%. Neither included evaluation
or scheduled rehearsal. These are single full runs, and some short tests
overlapped the earlier run. The observed 4.5% total reduction is an estimate.

An independent PPO comparison alternated the previous and optimized paths
on the same frozen 4,324 decisions, restoring weights, optimizer state and
shuffle seed for each repeat. Median time over four runs each fell from
3.039 to 2.915 seconds (4.1%). The ranges overlapped. This comparison
measures update speed and does not establish a learning-quality gain.

## PPO input preparation

With the cache enabled, each specialist uses flat CPU tables for the observations it owns. With two
or more epochs, it builds the tables once per update in blocks of 1,024
decisions. Blocks keep repeated field scans local. They do not determine
the order of training examples or the number of optimizer steps.

```mermaid
flowchart TD
    R[Completed games] --> G[Shared returns and advantages]
    G --> S[Shop observations]
    G --> B[Blind observations]
    S --> SC[Shop input cache]
    B --> BC[Blind input cache]
    SC --> M[Select shuffled rows for each specialist]
    BC --> M
    M --> P[Pad the current chunk and remap Joker slots]
    P --> F[Compute fresh embeddings, attention and action probabilities]
    F --> L[Compute losses and backpropagate]
    L --> U[One optimizer step per minibatch]
    U -->|More batches or epochs| M
    U -->|Both specialists finished| D[Release cached inputs]
```

Only fixed data is reusable. This includes visible values, category IDs,
rank and suit counts, collection lengths and local Joker links. The policy
recomputes all learned representations and predictions at the current weights.
Single-epoch updates prepare individual chunks directly. The cache is absent
from checkpoints and does not change the rollout seed schedule.

Set `BALATRO_CACHE_PPO_INPUTS=true` to enable caching for training. It is
off by default. To benchmark, run the same command with and without
`--cache-ppo-inputs`. The training benchmark times feature preparation inside
each repeat and restores the initial weights before each timed update.

```sh
python -m simulation.training_benchmark --checkpoint tmp/ante2/extension_28500.best.pt --ante4 --device cpu --parallel-ppo --episodes 32 --horizon 4096 --rollout-batch-size 16 --minibatch-size 256 --threads 6 --repeats 3 --cache-ppo-inputs
```

### Mac comparison at 1,024 games

Each trial started from iteration 27,700 with the same 18 workers, six CPU
threads and two epochs. All three produced 161,056 accepted actions, zero
rejections, identical exported boss replays and 1,260 optimizer steps.
The timed iterations excluded evaluation and scheduled hand rehearsal.

| Trial | PPO and replay export | Total | Peak main-process RSS |
|---|---:|---:|---:|
| Before this change | 114.03 s | 131.51 s | 3.25 GB |
| Prototype with one scan per field over the entire specialist | 125.34 s | 143.36 s | 5.54 GB |
| Cache built in blocks | 113.89 s | 131.76 s | 5.88 GB |

These single runs show no clear overall speedup. Short tests overlapped
part of the baseline. In separate preparation-only measurements the two
specialists took a combined 10.55–11.80 seconds scanning whole tables
and 5.46 seconds in blocks. Reuse trades additional memory and row gathering
for fewer conversions. Measure the full workload before enabling it.

## Mac training with 1,024 games

The local profile runs 18 CPU worker processes. Each collects 56 or 57 games
in one batch with a limit of 64. The learner uses six threads, concurrent
specialists, two epochs and minibatches of 256 decisions. The number of games
per iteration and the PPO minibatch size control separate parts of training.

During collection each worker keeps the original snapshots. Once the games
finish, it shares identical arrays by field name, dtype, shape and exact bytes
within that shard. This lets the process serializer send repeated columns once.
The learner marks shared fields read-only and releases the previous trajectories
before requesting another batch. Copy an array before editing a retained
snapshot. The cache lasts one shard and never crosses training iterations.

The following measurements used the iteration 27,700 Ante 4 baseline on the
M5 Pro. Both trials used the same seed range, batch size 16 per worker,
162,202 accepted actions, zero rejections and 1,268 PPO steps. Neither included
scheduled rehearsal or evaluation. Peak RSS is for the main process, excluding
the combined footprint of all workers.

| One 1,024-game iteration | Original transfer | Shared fields |
| --- | ---: | ---: |
| Rollout | 41.60 s | 21.72 s |
| PPO and replay capture/export | 118.39 s | 113.78 s |
| Total | 159.99 s | 135.50 s |
| Peak RSS | 13.24 GB | 3.38 GB |

These are single runs. Short profiling jobs overlapped part of the original
training stage, so the PPO timing difference is inconclusive. Both sampled
win rates were 21.1% and the exported boss replays matched byte for byte.
A separate seeded comparison of both worker implementations matched all
162,202 transitions, including observation bytes, action traces, rewards,
old probabilities and values. Returns, advantages, RNG state and both epochs'
shuffle orders also matched. The full training runs produced different final
weights. The source of this numerical difference remains unconfirmed.

Separate rollout-only measurements took 42.74 and 22.69 seconds at batch
size 16, and 36.39 and 16.48 seconds at batch size 64, respectively. Larger
batches change random sampling order. The batch-64 runs took 161,056 actions.

With the local batch size of 64, a full trial took 140.25 seconds for 1,024
games, including 17.34 seconds of gameplay and 122.91 seconds for training
and replay export. The trainer reported 1,260 optimizer steps, no rejected
commands and 20.1% sampled wins. Peak process RSS was 3.22 GB. A separate
validation job overlapped the tail of training. The fixed evaluation remained
416/1,024 and the fresh sample remained 98/256. The full trainer call took
170.97 seconds including baseline evaluation and saving. Treat batches of 64
as a rollout improvement. More trials are needed to resolve the difference
in full iteration time between worker batch sizes.

## Ante 4 measurements

The benchmark used the paired checkpoint at iteration 27,700 on the M5 Pro
with PyTorch 2.12, Red deck, White stake, and real boss rules. No optimizer
updates were applied to the saved training files.

| Workload | Earlier measurement | Updated measurement |
| --- | ---: | ---: |
| Baseline evaluation, 1,024 fixed + 256 fresh | 244.68 s | 24.83 s |
| Full 256-game iteration, before and after hand layout caching and vectorized totals | 43.14 s | 38.98 s |
| Training stage of that iteration, including replay export | 33.70 s | 28.95 s |
| Median isolated PPO time, 4,324 decisions, 36 steps, three repeats | 3.27 s | 2.92 s |

The evaluation comparison uses the prior serial log and a new run including
pool startup. Both scored 416/1,024 fixed and 98/256 fresh. The iteration
comparison is a single paired observation after compact decoding was introduced.
Both iterations used 40,788 accepted actions, 320 optimizer steps, no rejections
and the same 20.3% sampled win rate. Neither included scheduled rehearsal.
Earlier production iterations ranged from 38.6 to 41.5 seconds on different
trajectories, so the end-to-end change relative to production is uncertain.
The 10-second target remains open.

### Decision latency

Each row times one batched decision on the same live games. Entries are medians
in milliseconds after warmup, five repeats, seed 12345, six PyTorch CPU threads.
These timings include preparation, legal action decoding and copying PPO stats
to the host. They exclude game advancement, training, and the 18-worker CPU
pool. Commands matched between CPU and Metal for all six snapshots.

| Initial games | Completed steps | Active games | CPU | Metal |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 4 | 256 | 51.1 | 65.0 |
| 256 | 27 | 250 | 56.8 | 94.6 |
| 512 | 4 | 512 | 93.3 | 88.5 |
| 512 | 27 | 507 | 110.3 | 139.4 |
| 1,024 | 4 | 1,024 | 186.0 | 159.0 |
| 1,024 | 27 | 998 | 202.9 | 201.2 |

A separate stochastic Metal trial completed a six-step cutoff for 1,024 games
(6,144 actions, zero rejections). The subsequent full rollout with a 4,096-step
horizon was stopped after eight minutes without completing. Some tests ran
concurrently during the latter part. One process sample showed Metal graph
compilation. This does not establish how much of the runtime it accounted for.
Use CPU for this Mac until full games show a reproducible throughput gain.

Compact decoding changes the number of random draws used for inactive slots.
Existing checkpoints load, but sampled training trajectories can differ from
the previous branch even at the same seed.

## RTX 4070 benchmark

Run from the **repository root** on the PC. Install [uv](https://docs.astral.sh/uv/getting-started/installation/),
[stable Rust and Cargo](https://rustup.rs/) and a working NVIDIA driver.
On Windows, install the Visual Studio Build Tools C++ workload and Windows
SDK when prompted by rustup. Linux needs a C linker. Restart the terminal
after installation. Check that `nvidia-smi` lists the 4070.

```sh
uv run --locked --python 3.14 python/benchmark_4070.py --cuda-rollouts
```

The first invocation downloads the locked dependencies and compiles a release
build of the Rust extension. Allow several GB of free disk space. The script
uses an isolated environment with the [PyTorch 2.12 CUDA 12.6 wheel](https://pytorch.org/get-started/previous-versions/#v2120)
on Windows and Linux. It includes its own checkpoint at
`python/benchmarks/ante1-9200.pt` (82.7% fixed evaluation). No .env, manual
model transfer, or trainer process is needed. All updates are discarded.

The first progress line is the CPU gameplay warmup, even with
`--cuda-rollouts`. The CPU workers receive the checkpoint weights in one
shared block to limit open file descriptors. If worker startup fails, use
`--workers 1` to bypass multiprocessing for a diagnostic run. This changes
the CPU gameplay timing and the games used for PPO.

The report is saved in `python/tmp/4070-benchmark.json`. For a short check,
append `--episodes 16 --repeats 1`. For CPU-only hardware replace
`--cuda-rollouts` with `--cpu-only`, which writes `python/tmp/cpu-benchmark.json`.
If Windows runs low on memory during worker startup, try `--workers 2`.
Use the defaults for comparable results.

### How to read the numbers

- Four CPU rollout workers play 256 Red deck, White stake games through the
  Ante 1 boss. Both learners use exactly the same retained CPU trajectories
  and hand recognition labels. The CPU uses four threads and concurrent
  specialists. CUDA uses one GPU and sequential specialists. Both cache and
  prefetch inputs, with two PPO epochs, minibatches of 256 and KL stops.
- Every PPO trial restores both models, Adam history and shuffle seed. The
  first trial warms up each device. Medians use the next three trials with
  CUDA synchronization at the timing boundaries. Check the per-role update
  counts before comparing speed. A speedup above 1 means CUDA was faster.
- The target is a PPO time at most twice CPU gameplay time. Estimated
  iteration time combines CPU gameplay, label generation and PPO. Evaluation,
  checkpoint I/O and startup are excluded.
- The optional final GPU gameplay trial uses a single CUDA policy pair with
  native Rust workers. Its sampling and batch shapes can change game lengths.
  Compare decisions per second as well as seconds. These games never enter
  the CPU versus CUDA PPO comparison.

## Shared inference

Set these variables in the PC training profile after rebuilding the extension.
The checkpoint, reward profile, optimizer settings and Ante target remain
independent of the execution mode.

```dotenv
BALATRO_CENTRALIZED_INFERENCE=true
BALATRO_DEVICE=cuda
BALATRO_ROLLOUT_WORKERS=6
BALATRO_ROLLOUT_BATCH_SIZE=256
BALATRO_EPISODES_PER_UPDATE=256
BALATRO_PARALLEL_PPO=false
```

One trainer process owns both policies and all optimizer state. The Rust
batch owns a bounded Rayon thread pool for stepping independent games and
encoding observations. Each decision round waits for those workers, groups
active slots by specialist, runs inference on the selected device, then sends
commands back in original slot order. Conditional legal masks still come
from Rust between decisions. CPU simulation and GPU inference run in successive
stages. The attention budget can split a specialist's batch into smaller chunks.

When the game count exceeds the batch size and multiple native workers are
enabled, sampled games with the same deck and stake reuse finished slots.
Completed trajectories stay in input seed order. Mixed rules and deterministic
evaluations use fixed batches. Changing the batching schedule changes the
sampling RNG stream. PPO starts after all games finish.

Run a short test with a CUDA-enabled PyTorch installation before full games.
This command exercises cutoffs and the shared accelerator. The limited horizon
makes the win rate unsuitable for assessing play quality.

```sh
python -m simulation.training_benchmark --checkpoint tmp/ante2/extension_28500.best.pt --ante4 --device cuda --rollout-device cuda --engine-threads 6 --threads 6 --episodes 256 --rollout-batch-size 256 --horizon 8 --minibatch-size 256 --repeats 2
```

Use `--horizon 4096` for full games. Try 512 or 1,024 episodes with a 256-game
batch to test refilling. Increase the batch size separately to measure the
effect of larger forward passes. Watch host and GPU memory.

### Shared inference results on the Mac

A CPU-only comparison from iteration 27,700 used 256 games, six PyTorch
threads, identical seeds and 39,725 identical commands. After warmup, one
native thread took 14.13 and 14.07 seconds for rollout collection. Six took
13.59 and 13.59 seconds. A separate six-worker full training iteration took
44.36 seconds including 30.76 seconds in the training stage. The existing
18-process CPU path remains the faster local choice on the measured games.
A bounded Metal test with six native threads completed 2,048 decisions and
two PPO passes over a frozen batch with no rejected actions. CUDA remains
untested on this Mac.

- With `BALATRO_CENTRALIZED_INFERENCE=false`, multiple workers each run their
  own CPU copy during rollout and evaluation. PPO uses
  `BALATRO_DEVICE`. The local Mac uses 18 processes and concurrent CPU PPO.
- Use isolated output and log paths for experiments. Changing
  `BALATRO_EPISODES_PER_UPDATE` changes the training seed schedule. For 1,024
  games on this curriculum choose a disjoint seed range, for example
  `BALATRO_SEED=100000000`, to avoid the fixed evaluation range. The decision
  benchmark needs no training configuration changes.

## Earlier Ante 2 measurements

Measured on the local 18-core Apple Silicon Mac (6 performance cores,
12 efficiency cores, 64 GiB memory), using PyTorch 2.12 and a frozen paired
Ante 2 checkpoint. Reports and scripts are in ignored `tmp/speed_audit/`.

## Measurements

Recent training logs showed a median 47-second ordinary iteration: about
10 seconds for rollout collection and 37 seconds in the training stage.
The mean was 51 seconds including periodic rehearsal and evaluation work.
The training stage includes replay capture/export and rehearsal, not only PPO.

A separate one-update training run using the optimized scorer, six learner
threads and twelve rollout workers measured **21.95 seconds** for its ordinary
iteration (256 games, 17,938 decisions, 142 optimizer steps). Its startup,
baseline evaluation and final save brought the complete train call to 43.06
seconds. It wrote only benchmark checkpoints. This sampled batch is different
from the previous log batches, so use the frozen PPO comparison below for a
controlled speedup measurement. Periodic rehearsal/evaluation iterations are
not represented by the 21.95-second ordinary iteration.

The controlled PPO benchmark replays exactly the same 17,620 decisions from
256 games, with two PPO epochs, minibatches of 256, and 138 optimizer steps.
It restores identical starting weights and random seeds for each repeat.

| PPO configuration | Seconds |
| --- | ---: |
| Original scorer, 1 CPU thread | 33.32 |
| Batched scorer, 6 CPU threads | 15.91, 15.88 |

On a smaller fixed 4,354-decision batch, original PPO timings with 1, 2, 4,
and 6 CPU threads were approximately 8.0, 6.7, 5.7, and 5.5 seconds.
The batched scorer with 6 threads took 3.9 seconds. Metal GPU PPO took
29.0 seconds on its first run and 5.7 seconds warm on that same smaller batch.
GPU initialization must be separated from warmed throughput; CPU remains
faster for this measured workload.
Increasing the optimized learner to 12 and 18 threads took 3.87 and 4.24
seconds respectively on the smaller batch; using all CPU threads did not help.

The original scorer allocated a tensor and performed indexed assignments
for every candidate hand. Profiling a 64-game update counted about 318,000
`torch.tensor` calls. The scorer now builds candidate indices together and
executes one head call per question batch. Candidate order, selected/held-card
features, network weights and architecture, labels, losses, and legal actions
are preserved. CPU and GPU prediction/gradient tests compare against individual
candidate feature construction, including different hand lengths and slot order.
Batched scoring uses larger temporary tensors than scoring one question at a time.

Warmed rollout collection on 256 fixed game seeds:

| Workers | Batch size | Seconds | Decisions | Decisions/s |
| --- | --- | ---: | ---: | ---: |
| 4 | 16 | 7.67 | 17,620 | 2,297 |
| 6 | 16 | 6.52 | 17,695 | 2,715 |
| 8 | 16 | 5.68 | 18,154 | 3,198 |
| 12 | 16 | 5.00 | 17,155 | 3,429 |
| 18 | 16 | 4.21 | 17,055 | 4,050 |

Worker counts change the sharded sampling RNG streams, so decision counts and
sampled trajectories differ. These are throughput measurements, not evidence
that one configuration learns better. The first rollout for each process pool
also includes worker startup and is excluded from this table.

## Selected local settings

`.env` uses `OMP_NUM_THREADS=6`, `BALATRO_ROLLOUT_WORKERS=18`, CPU training,
and rollout batch size 16. Workers explicitly set their own torch thread count
to one. Collection and PPO run sequentially, so the eighteen workers and six
learner threads are not all doing active model work at once.

Resume the current run rather than restarting its original checkpoint:

```sh
uv run --no-sync --env-file .env -m simulation.trainer --resume-latest
```

Games per update, PPO epochs/minibatches, rewards, learning rate, and evaluation
frequency are unchanged. Existing paired checkpoints still load.

## Ante 8 target

The roughly 21-second sum of warmed rollout and PPO timings is not a complete
iteration measurement: it excludes replay export, rehearsal, evaluation,
checkpoint writes and startup. Nor does Ante 2 measure the cost of full Ante 8
runs. A policy that dies early does less work, so stopping an early-stage policy
at Ante 8 would produce misleading timing evidence.

Before promising 256 complete Ante 8 games plus learning in 40 seconds, collect
representative later-ante trajectories and measure decisions per update,
observation sizes, hand-candidate counts and end-to-end time. Likely next
profiling targets are attention/backpropagation, CPU feature construction,
hand-label generation and replay export, and process serialization. Consider
parallel specialist updates or larger GPU batches only after measuring those
costs and checking that the same learning work is retained.

## Concurrent CPU updates

`BALATRO_PARALLEL_PPO=true` enables concurrent shop/blind optimizer updates on
CPU. The portable default is false; GPU configurations reject this CPU-only
setting. Shared team returns and advantages are calculated before splitting
the work. Shuffle permutations are generated in role order on the main thread,
so thread scheduling cannot change minibatches or consume the shared RNG.
Both updates finish before new rollouts or checkpoint saving. An
exception also waits for both workers before propagating to the trainer.

With the same 17,620-decision batch, weights and 138 optimizer steps:

| PPO scheduling | Seconds |
| --- | ---: |
| Original sequential update | 15.84 |
| Sequential update with precomputed permutations | 15.79 |
| Concurrent update, six CPU threads | 14.01, 14.15 |

Using the production concurrent path on the smaller frozen batch, three,
four and six threads took about 3.67, 3.49 and 3.28 seconds respectively.
The local six-thread setting is retained.

Every parameter matched the sequential reference within numerical tolerance. Tests also compare two
successive Adam updates, optimizer state, metrics and RNG state, with and
without the hand-ranking head. The observed saving is about 11%, rather than
2x: the blind specialist dominates and shares CPU/memory resources with the
shop specialist. In the sequential reference, shop took 4.36 seconds and
blind 11.42 seconds; concurrently their durations increased to about 7 and
14 seconds.

A separate full iteration using concurrent updates and eighteen rollout
workers took 21.05 seconds for 256 sampled games. It is a different sampled
batch from the 21.95-second earlier end-to-end run; the frozen PPO comparison
above isolates the scheduling change.

The optimized sequential profile on the smaller batch attributed roughly 42%
of time to backward execution, 29% to encoder forward/preparation, and 24% to
action/hand evaluation. The latter includes candidate construction, validation
and features, not just neural layers. Further improvement needs work in these
paths; adding rollout cores alone cannot remove the learner's cost.

The existing CPU training benchmark accepts `--parallel-ppo` to exercise this
mode. Compare the same checkpoint, seeds, workload and thread count with and
without the flag. These experiments preserve games, PPO epochs/minibatches,
rewards and labels.
The cProfile option profiles its calling thread: use the sequential mode to
inspect the specialist computation, since concurrent worker internals do not
appear in the coordinator's profile.

Validation excludes the pre-existing legacy `test_best_hand.py` (missing
`best_hand` module) and `test_joker_scoring.py` (`Rank.NONE` incompatibility).
The remaining suite also emits an existing `mss.mss` deprecation warning.
