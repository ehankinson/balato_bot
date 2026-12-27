# Ante 1 training handoff to the RTX 4070

The Mac run stopped at **9,572**. Continue the same paired policy through
**19,200** on branch `perf/batched-inference`. There are 9,628 updates left.
The immediate goal is to measure live speed on the PC while keeping the
learning settings stable. The longer-term goal is 90% Ante 1 boss clears.

## Start on the Linux PC

Run from the repository root after pulling the branch. The PC already ran
the CUDA benchmark with uv, Python 3.14, Rust and a working NVIDIA driver.

```bash
tar -xkzf python/benchmarks/ante1-9572.tar.gz
bash python/tmp/ante1-4070-9572/resume.sh
```

Extract **once**. The `-k` flag protects existing files. For subsequent
starts use only the `bash` command. Press Ctrl-C once and wait for the save
and final summary before restarting. The launcher creates an isolated uv
environment, installs the locked training dependencies and runs
`simulation.trainer --resume-latest`. Use the same shell command after a reboot.

- Expect `Learner: cuda`, then a baseline at 9,572 before training 9,573.
  The interrupted checkpoint had no current evaluation. Startup includes
  1,024 fixed games and 256 fresh games. The next scheduled evaluation is 9,600.
- The archive contains both policies and both Adam states in `latest.pt`,
  the current run's best in `latest.best.pt`, the PC settings in `pc.env`,
  the launcher and the uv project and lockfile. Future saves go to
  `python/tmp/ante1-4070-9572/`. New event logs go to
  `python/runs/ante1-4070-9572/`. The original Mac files stay on the Mac.
- Keep `python/benchmarks/ante1-9200.pt` in the checkout. It matches the
  original start checkpoint byte for byte. The resume calculation uses
  9,200 + 10,000 as the stopping point and loads weights from `latest.pt`.
  Omitting `--resume-latest` would go back to 9,200.

## What the agent is learning

Red deck, White stake, normal bosses, full Ante 1. Success means clearing
the boss. The shop policy selects blinds and handles purchases. The blind
policy plays and discards cards and provides advice at blind selection.
They share game rewards and have separate optimizers. The blind policy
also learns hand recognition with weight 0.1. Branch simulations and the
winning-selection loss are off.

The `ante1_exploration` reward profile gives +15 for entering each optional
blind, −50 for skipping it, +15 for clearing Small or Big, +100 for the
boss and −100 for death. Use evaluation win rate to judge progress because
the reward also includes intermediate choices.

Keep 256 games per iteration, four CPU workers with batches of 64, two PPO
epochs, minibatches of 256, learning rate 0.00005, clip 0.1 and KL target
0.08. The GPU handles PPO with input caching and prefetch enabled.
Centralized inference and CPU-only parallel PPO are disabled. The KL
safeguard is intentional after previous runs had abrupt performance drops.

## Learning results

Fixed evaluation uses 1,024 games with seed 20260728. Fresh evaluation
uses 256 games with a changing sampler seed. Both run every 100 iterations.
Training samples actions, so single training batches are noisier.

| Checkpoint | Fixed | Fresh |
| --- | ---: | ---: |
| 9,200, original starting model | 82.7% | — |
| 9,400, best in this continuation | 82.1% | 79.7% |
| 9,500, last scheduled evaluation | 81.2% | 81.6% |
| 9,572, Mac transfer verification | 81.5% (835/1,024) | 81.2% (208/256) |

The continuation has yet to beat the original fixed result. A disposable
CPU copy resumed through 9,573. The archive retains 9,572. Expect small
numerical differences across devices.

## Performance findings and next checks

The PC benchmark used PyTorch 2.12.0+cu126, checkpoint 9,200 and three
timed trials after warmup. Both PPO paths replayed the same 9,579 decisions
and completed 76 updates, with closely matching losses and no KL stops.

| PC workload | CPU | RTX 4070 |
| --- | ---: | ---: |
| Gameplay | 2.803 s | 3.011 s |
| PPO | 10.902 s | 3.639 s |

CPU gameplay plus GPU PPO and 0.253 s of labeling gives an estimated
**6.70 s** per iteration. PPO took 1.30 times CPU gameplay time, within the
2× target. The Linux file descriptor issue was resolved in `12f1708` by
packing 515 weight tensors into one shared block for this model.

The Mac's earlier single benchmark estimated 8.31 s. Its **live** median
was 6.81 s with 78 PPO updates over 99 ordinary iterations from 9,473 to
9,572, excluding the evaluation at 9,500. Compare the first 100 PC
iterations on the same basis before claiming a speedup. Track total time,
training time, actions per game, PPO update count and KL stops. Check
evaluation overhead separately.

If gameplay is slow, profile Rust stepping, CPU model inference and
worker communication separately. The gameplay number includes all three.
Benchmark worker counts on the same checkpoint before changing live
settings. Keep the learning configuration fixed during timing experiments.
See [the benchmark instructions](../PERFORMANCE.md#rtx-4070-benchmark).
