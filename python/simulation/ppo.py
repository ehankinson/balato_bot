from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass

import torch

from simulation.agent import ROLES, decision_owner
from simulation.decoder import ActionTrace, evaluate_actions
from simulation.policy import PreparedBatch


@dataclass(frozen=True)
class PPOUpdateMetrics:
    policy_loss: float
    value_loss: float
    entropy: float
    update_count: int
    shop_update_count: int = 0
    blind_update_count: int = 0


def compute_gae(episodes, gamma, gae_lambda):
    """Bootstrap external cutoffs, zero-bootstrap wins/losses, never cross episodes."""
    transitions, returns, advantages = [], [], []
    for episode in episodes:
        next_value, gae = episode.bootstrap_value, 0.0
        episode_advantages = []
        for transition in reversed(episode.transitions):
            continuation = 0.0 if transition.terminated else 1.0
            delta = (
                transition.reward
                + gamma * next_value * continuation
                - transition.old_value
            )
            gae = delta + gamma * gae_lambda * continuation * gae
            episode_advantages.append(gae)
            next_value = transition.old_value
        episode_advantages.reverse()
        transitions.extend(episode.transitions)
        advantages.extend(episode_advantages)
        returns.extend(
            advantage + transition.old_value
            for advantage, transition in zip(episode_advantages, episode.transitions)
        )
    advantages = torch.tensor(advantages, dtype=torch.float32)
    if not len(advantages):
        raise ValueError("PPO requires transitions")
    advantages = (advantages - advantages.mean()) / (
        advantages.std(unbiased=False) + 1e-8
    )
    return transitions, torch.tensor(returns, dtype=torch.float32), advantages


def update_policy(model, optimizer, episodes, config):
    # Returns cross policy boundaries: purchases receive later blind rewards.
    transitions, returns, advantages = compute_gae(
        episodes, config.gamma, config.gae_lambda
    )
    jobs = []
    for role in ROLES:
        slots = [
            i for i, transition in enumerate(transitions)
            if decision_owner(transition.observation) == role
        ]
        if not slots:
            continue
        # Generate all permutations in role order on the main thread. Worker
        # scheduling must not alter minibatches or consume the shared RNG.
        orders = [torch.randperm(len(slots)) for _ in range(config.ppo_epochs)]
        jobs.append((role, slots, orders))

    def update(role, slots, orders):
        return update_specialist(
            model.policies[role], optimizer[role],
            [transitions[i] for i in slots], returns[slots], advantages[slots], config,
            orders,
        )

    if config.parallel_ppo and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures = [pool.submit(update, *job) for job in jobs]
            metrics_by_role = [future.result() for future in futures]
    else:
        metrics_by_role = [update(*job) for job in jobs]
    totals = torch.zeros(3)
    counts = dict.fromkeys(ROLES, 0)
    for (role, _, _), metrics in zip(jobs, metrics_by_role):
        counts[role] = metrics.update_count
        totals += torch.tensor([
            metrics.policy_loss, metrics.value_loss, metrics.entropy
        ]) * metrics.update_count
    updates = sum(counts.values())
    return PPOUpdateMetrics(
        *(totals / updates).tolist(), updates, counts["shop"], counts["blind"]
    )


@dataclass
class ReplayChunk:
    batch: PreparedBatch
    traces: list[ActionTrace]
    tables: set[str]
    indices: torch.Tensor
    weight: float
    first: bool
    last: bool


def prepare_replay_chunks(model, transitions, config, epoch_orders):
    """CPU-only preparation. Never read trainable weights or consume the RNG."""
    # Cache only within this update. A single epoch has no reuse.
    inputs = (
        model.prepare_inputs([step.observation for step in transitions])
        if config.cache_ppo_inputs and len(epoch_orders) > 1
        else None
    )
    for permutation in epoch_orders:
        for indices in permutation.split(config.minibatch_size):
            slots = indices.tolist()
            selected = [transitions[index] for index in slots]
            if inputs is None:
                observations = [transition.observation for transition in selected]
                bounds = model.chunk_bounds(observations)
            else:
                bounds = model.chunk_lengths([inputs.lengths[i] for i in slots])
            for start, stop in bounds:
                if inputs is None:
                    batch = model.prepare(observations[start:stop])
                else:
                    batch = inputs.batch(model.limits, indices[start:stop])
                traces = [step.trace for step in selected[start:stop]]
                # PPO already knows which conditional choices will be replayed.
                tables = {
                    choice.collection
                    for trace in traces
                    for choice in trace.choices
                    if choice.collection
                }
                yield ReplayChunk(
                    batch,
                    traces,
                    tables,
                    indices[start:stop],
                    (stop - start) / len(selected),
                    start == 0,
                    stop == len(selected),
                )


def _ordered_chunks(chunks, pool):
    if pool is None:
        yield from chunks
        return
    # Advance the generator on a single worker. At most one future can be
    # ahead of the learner, even for a large minibatch split by attention limits.
    pending = pool.submit(next, chunks, None)
    while (chunk := pending.result()) is not None:
        pending = pool.submit(next, chunks, None)
        yield chunk


def update_specialist(
    model, optimizer, transitions, returns, advantages, config, epoch_orders
):
    """Optimize one policy against its part of the already-computed team targets."""
    device = next(model.parameters()).device
    returns, advantages = returns.to(device), advantages.to(device)
    old_logs = torch.tensor(
        [transition.old_log_prob for transition in transitions], device=device
    )
    # Reduce cancellation when accumulating signed policy losses across epochs.
    totals = torch.zeros(3, dtype=torch.float64)
    updates = 0
    model.train()
    chunks = prepare_replay_chunks(model, transitions, config, epoch_orders)
    # Join the producer before checkpoints or new rollouts, including on failure.
    worker = ThreadPoolExecutor(max_workers=1) if config.prefetch_ppo else nullcontext()
    with worker as pool:
        for chunk in _ordered_chunks(chunks, pool):
            # Accumulate all attention chunks before one minibatch update.
            if chunk.first:
                optimizer.zero_grad(set_to_none=True)
                minibatch = torch.zeros(3)
            chunk_idx = chunk.indices.to(device)
            weight = chunk.weight
            output = model.forward_batch(
                chunk.batch.to(device), output_tables=chunk.tables
            )
            logs, entropy = evaluate_actions(model, output, chunk.traces)
            ratio = (logs - old_logs[chunk_idx]).exp()
            policy_loss = -torch.minimum(
                ratio * advantages[chunk_idx],
                ratio.clamp(1 - config.clip_ratio, 1 + config.clip_ratio)
                * advantages[chunk_idx],
            ).mean()
            value_loss = (output.value - returns[chunk_idx]).square().mean()
            loss = (
                policy_loss
                + config.value_loss_coefficient * value_loss
                - config.entropy_coefficient * entropy.mean()
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite PPO loss")
            (weight * loss).backward()
            minibatch += weight * torch.tensor(
                [
                    float(policy_loss.detach()),
                    float(value_loss.detach()),
                    float(entropy.mean().detach()),
                ]
            )
            if not chunk.last:
                continue
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.max_gradient_norm, error_if_nonfinite=True
            )
            optimizer.step()
            totals += minibatch
            updates += 1
    return PPOUpdateMetrics(*(totals / updates).tolist(), updates)
