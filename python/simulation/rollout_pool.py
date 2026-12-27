"""Roll out on CPU policy shards or a shared learner with native engine workers."""

import itertools
import math
import signal
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import torch

import balatro_engine as engine
from simulation.agent import PairedPolicy
from simulation.rollout import collect_runs

_worker_policy = None


def _initialize_worker(model_config, limits):
    global _worker_policy
    # The parent owns interruption and shuts workers down through the pool.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)
    _worker_policy = PairedPolicy(model_config, limits).eval()


def _pack_weights(model):
    # Linux PyTorch can hold one file descriptor per shared storage. Send
    # one storage per device/dtype instead of hundreds per worker task.
    groups = {}
    for name, tensor in model.state_dict().items():
        groups.setdefault((tensor.device, tensor.dtype), {})[name] = tensor
    packed = []
    for group in groups.values():
        shapes = {name: tensor.shape for name, tensor in group.items()}
        flat = torch.cat([tensor.reshape(-1) for tensor in group.values()])
        packed.append((shapes, flat.cpu()))
    return packed


def _load_worker_weights(packed):
    state = {}
    for shapes, flat in packed:
        chunks = flat.split([math.prod(shape) for shape in shapes.values()])
        for (name, shape), chunk in zip(shapes.items(), chunks, strict=True):
            state[name] = chunk.view(shape)
    _worker_policy.load_state_dict(state, strict=True)


def _collect(
    model,
    seed,
    seeds,
    decks,
    stakes,
    horizon,
    batch_size,
    max_consecutive_rejections,
    rewards,
    stop_after_ante,
    small_blind_only,
    boss_dataset,
    boss_abilities,
    engine_threads=1,
):
    torch.manual_seed(seed)
    return collect_runs(
        model,
        seeds,
        [getattr(engine.Deck, name) for name in decks],
        [getattr(engine.Stake, name) for name in stakes],
        horizon,
        batch_size,
        max_consecutive_rejections,
        rewards,
        engine_threads=engine_threads,
        stop_after_ante=stop_after_ante,
        small_blind_only=small_blind_only,
        boss_dataset=boss_dataset,
        boss_abilities=boss_abilities,
    )


def _collect_shard(
    state,
    seed,
    seeds,
    decks,
    stakes,
    horizon,
    batch_size,
    max_consecutive_rejections,
    rewards,
    stop_after_ante,
    small_blind_only,
    boss_dataset,
    boss_abilities,
):
    _load_worker_weights(state)
    episodes = _collect(
        _worker_policy,
        seed,
        seeds,
        decks,
        stakes,
        horizon,
        batch_size,
        max_consecutive_rejections,
        rewards,
        stop_after_ante,
        small_blind_only,
        boss_dataset,
        boss_abilities,
    )

    # Pickle memoizes objects by identity. Most observation columns (deck,
    # empty shops, flags, etc.) repeat thousands of times within a shard.
    # Intern only after collection, when the worker no longer needs to mutate
    # any snapshots. Include shapes even for fields with zero byte length.
    fields = {}
    for episode in episodes:
        for observation in itertools.chain(
            (step.observation for step in episode.transitions),
            (episode.final_observation,),
        ):
            for key, array in observation.items():
                signature = (key, array.dtype, array.shape, array.tobytes())
                observation[key] = fields.setdefault(signature, array)
    return episodes, list(fields.values())


def _evaluate_batch(state, seeds, decks, stake, horizon, options):
    from simulation.training_evaluation import evaluate_batch

    _load_worker_weights(state)
    return evaluate_batch(
        _worker_policy, seeds, decks, stake, horizon, options
    )


def _compare_position(state, position, config, seed):
    from simulation.branches import compare_position

    _load_worker_weights(state)
    return compare_position(_worker_policy, position, config, seed)


class RolloutPool:
    """Collect games across workers while returning episodes in game order.

    Deck and stake names are resolved inside each process because engine enums
    cannot be pickled. In centralized mode, the caller owns one policy pair and
    the Rust batch owns the worker threads. No subprocesses are created.
    Process workers share identical observation fields within a shard. Treat
    returned arrays as read-only and copy a field before modifying it.
    """

    def __init__(self, workers, model_config, limits, *, centralized=False):
        if workers <= 0:
            raise ValueError("rollout workers must be positive")
        # Parallelize one layer only. Central inference owns the only model
        # and directly reads the results of all native workers, without IPC.
        self.engine_threads = workers if centralized else 1
        self.workers = 1 if centralized else workers
        self._executor = (
            ProcessPoolExecutor(
                max_workers=workers,
                mp_context=get_context("spawn"),
                initializer=_initialize_worker,
                initargs=(model_config, limits),
            )
            if self.workers > 1
            else None
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    def close(self):
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None

    def compare_positions(self, model, jobs, config):
        from simulation.branches import compare_position

        if self._executor is None:
            with torch.random.fork_rng(devices=[]):
                return [compare_position(model, pos, config, seed) for pos, seed in jobs]
        state = _pack_weights(model)
        futures = [
            self._executor.submit(_compare_position, state, pos, config, seed)
            for pos, seed in jobs
        ]
        try:
            return [future.result() for future in futures]
        finally:
            for future in futures:
                future.cancel()

    def evaluation_batches(
        self, model, seeds, decks, stake, horizon, batch_size, options
    ):
        """Keep serial batch boundaries and seed order, returning compact outcomes."""
        if self._executor is None:
            raise RuntimeError("parallel evaluation requires an open worker pool")
        state = _pack_weights(model)
        futures = [
            self._executor.submit(
                _evaluate_batch,
                state,
                seeds[start : start + batch_size],
                decks[start : start + batch_size],
                stake,
                horizon,
                options,
            )
            for start in range(0, len(seeds), batch_size)
        ]
        try:
            return [outcome for f in futures for outcome in f.result()]
        finally:
            for future in futures:
                future.cancel()

    def collect(
        self,
        model,
        seeds,
        decks,
        stakes,
        horizon,
        batch_size,
        max_consecutive_rejections,
        rewards,
        seed,
        *,
        stop_after_ante=1,
        small_blind_only=False,
        boss_dataset=None,
        boss_abilities=False,
    ):
        """Shard contiguous games; shard i samples with torch seed ``seed + i``."""
        if self.workers == 1:
            return _collect(
                model,
                seed,
                seeds,
                decks,
                stakes,
                horizon,
                batch_size,
                max_consecutive_rejections,
                rewards,
                stop_after_ante,
                small_blind_only,
                boss_dataset,
                boss_abilities,
                engine_threads=self.engine_threads,
            )
        if self._executor is None:
            raise RuntimeError("rollout pool is closed")
        count = min(self.workers, len(seeds))
        if count == 0:
            return []
        state = _pack_weights(model)
        bounds = [len(seeds) * index // count for index in range(count + 1)]
        futures = [
            self._executor.submit(
                _collect_shard,
                state,
                seed + shard,
                seeds[start:stop],
                decks[start:stop],
                stakes[start:stop],
                horizon,
                batch_size,
                max_consecutive_rejections,
                rewards,
                stop_after_ante,
                small_blind_only,
                boss_dataset,
                boss_abilities,
            )
            for shard, (start, stop) in enumerate(itertools.pairwise(bounds))
        ]
        episodes = []
        for future in futures:
            shard, fields = future.result()
            # NumPy pickling resets the writable flag. Protect shared columns
            # from accidental mutation in the learner.
            for array in fields:
                array.setflags(write=False)
            episodes.extend(shard)
        return episodes
