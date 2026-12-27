from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass

import torch

from simulation.agent import ROLES, decision_owner
from simulation.blind_advice import apply_advice, train_advice
from simulation.decoder import ActionTrace, evaluate_actions
from simulation.hand_recognition import recognition_loss, winning_selection_loss
from simulation.policy import PreparedBatch


@dataclass(frozen=True)
class PPOUpdateMetrics:
    policy_loss: float
    value_loss: float
    entropy: float
    update_count: int
    shop_update_count: int = 0
    blind_update_count: int = 0
    shop_peak_kl: float = 0.0
    blind_peak_kl: float = 0.0
    shop_kl_stopped: bool = False
    blind_kl_stopped: bool = False


@dataclass(frozen=True)
class _SpecialistMetrics:
    policy_loss: float
    value_loss: float
    entropy: float
    update_count: int
    peak_kl: float
    kl_stopped: bool


def compute_gae(episodes, gamma, gae_lambda, *, separate_entry=False):
    """Bootstrap external cutoffs, zero-bootstrap wins/losses, never cross episodes."""
    transitions, returns, advantages = [], [], []
    for episode in episodes:
        next_value, gae = episode.bootstrap_value, 0.0
        episode_advantages = []
        for transition in reversed(episode.transitions):
            # In Small Blind practice, the shop is graded only on selecting.
            entry = separate_entry and transition.accepted and transition.trace.command.kind == 0
            continuation = 0.0 if transition.terminated or entry else 1.0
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


def update_policy(model, optimizer, episodes, config, examples=None):
    # Returns cross policy boundaries: purchases receive later blind rewards.
    transitions, returns, advantages = compute_gae(
        episodes, config.gamma, config.gae_lambda,
        separate_entry=config.small_blind_only and config.rewards.small_blind_entry is not None,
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
            {i: examples[slot] for i, slot in enumerate(slots) if slot in examples}
            if role == "blind" and examples else None,
        )

    if config.parallel_ppo and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures = [pool.submit(update, *job) for job in jobs]
            metrics_by_role = [future.result() for future in futures]
    else:
        metrics_by_role = [update(*job) for job in jobs]
    if model.config.use_blind_advice:
        train_advice(model.policies["blind"], optimizer["blind"], episodes, config)
    totals = torch.zeros(3)
    stats = {}
    for (role, _, _), metrics in zip(jobs, metrics_by_role):
        stats[f"{role}_update_count"] = metrics.update_count
        stats[f"{role}_peak_kl"] = metrics.peak_kl
        stats[f"{role}_kl_stopped"] = metrics.kl_stopped
        totals += torch.tensor([
            metrics.policy_loss, metrics.value_loss, metrics.entropy
        ]) * metrics.update_count
    updates = sum(m.update_count for m in metrics_by_role)
    return PPOUpdateMetrics(*(totals / max(1, updates)).tolist(), updates, **stats)


@dataclass
class ReplayChunk:
    batch: PreparedBatch
    traces: list[ActionTrace]
    tables: set[str]
    indices: torch.Tensor
    weight: float
    first: bool
    last: bool

    def forward(self, model, batch):
        output = model.forward_batch(batch, output_tables=self.tables)
        if not model.config.use_blind_advice:
            return output
        # Replay the exact message seen before either specialist updated.
        messages = {
            i: trace.blind_advice for i, trace in enumerate(self.traces)
            if trace.blind_advice is not None
        }
        return apply_advice(model, output, messages)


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


def _hand_loss(model, output, chunk, examples, score_weight, selection_weight):
    selected = [
        (slot, examples[index])
        for slot, index in enumerate(chunk.indices.tolist())
        if index in examples
    ]
    if not selected:
        return 0.0
    slots, labels = zip(*selected)
    predictions = model.hand_head(
        output, [item.question.targets for item in labels], slots=slots
    )
    samples = []
    selections = []
    for slot, pred, item in zip(slots, predictions, labels, strict=True):
        if item.train_score:
            samples.append((pred, item))
        if selection_weight and item.has_winner:
            # Use the recorded legal mask, including restrictions after reordering.
            logits = output.action_logits[slot]
            mask = torch.tensor(chunk.traces[slot].choices[0].mask, device=logits.device)
            selections.append(
                winning_selection_loss(
                    logits, mask, pred.logits, item.question.scores, item.remaining
                )
            )
    loss = 0.0
    if samples:
        sampled_predictions, questions = zip(*samples)
        loss = score_weight * recognition_loss(sampled_predictions, questions).sum()
    if selections:
        loss = loss + selection_weight * torch.stack(selections).sum()
    return loss


def update_specialist(
    model, optimizer, transitions, returns, advantages, config, epoch_orders, examples=None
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
    peak_kl = 0.0
    kl_stopped = False
    model.train()
    if examples:
        score_count = sum(item.train_score for item in examples.values())
        winner_count = sum(item.has_winner for item in examples.values())
        score_weight = config.hand_recognition_weight / max(1, score_count)
        selection_weight = config.winning_selection_weight / max(1, winner_count)
    chunks = prepare_replay_chunks(model, transitions, config, epoch_orders)
    # Join the producer before checkpoints or new rollouts, including on failure.
    worker = ThreadPoolExecutor(max_workers=1) if config.prefetch_ppo else nullcontext()
    with worker as pool:
        for chunk in _ordered_chunks(chunks, pool):
            # Accumulate all attention chunks before one minibatch update.
            if chunk.first:
                optimizer.zero_grad(set_to_none=True)
                minibatch = torch.zeros(3)
                minibatch_kl = 0.0
            chunk_idx = chunk.indices.to(device)
            weight = chunk.weight
            if examples:
                chunk.tables.add("hand")
            output = chunk.forward(model, chunk.batch.to(device))
            logs, entropy = evaluate_actions(model, output, chunk.traces)
            log_ratio = logs - old_logs[chunk_idx]
            if config.target_kl:
                # Estimate KL(old || current) on the sampled full action traces.
                # Each chunk contributes in proportion to its minibatch size.
                delta = log_ratio.detach()
                minibatch_kl += weight * float((delta.expm1() - delta).mean())
            ratio = log_ratio.exp()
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
            if examples:
                # Match the rollout-wide mean of each objective across attention chunks.
                scale = len(transitions) / len(chunk.traces)
                loss = loss + scale * _hand_loss(
                    model, output, chunk, examples, score_weight, selection_weight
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
            peak_kl = max(peak_kl, minibatch_kl)
            if config.target_kl and minibatch_kl > config.target_kl:
                optimizer.zero_grad(set_to_none=True)
                kl_stopped = True
                break
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.max_gradient_norm, error_if_nonfinite=True
            )
            optimizer.step()
            totals += minibatch
            updates += 1
    return _SpecialistMetrics(
        *(totals / max(1, updates)).tolist(), updates, peak_kl, kl_stopped
    )
