from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from mate.algorithms.actions import discrete_camera_actions
from mate.algorithms.model import CentralizedCritic, CommunicationPolicy

__all__ = ['PPOTrainer', 'ReturnScaler', 'ValueNorm', 'RolloutBuffer', 'compute_gae']


def _per_agent(flags: torch.Tensor, reference: torch.Tensor, name: str) -> torch.Tensor:
    """Broadcast a per-environment quantity to the per-agent shape of ``reference``.

    Episode boundaries are properties of an environment, not of a single agent, so the
    env hands out ``(steps, envs)`` flags while rewards are ``(steps, envs, agents)``.
    """

    if flags.shape == reference.shape:
        return flags
    if flags.dim() == reference.dim() - 1 and flags.shape == reference.shape[:-1]:
        return flags.unsqueeze(-1).expand_as(reference)
    raise ValueError(
        f'{name} must have shape {tuple(reference.shape)} or {tuple(reference.shape[:-1])}; '
        f'got {tuple(flags.shape)}.'
    )


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    terminations: torch.Tensor,
    last_values: torch.Tensor,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    truncations: Optional[torch.Tensor] = None,
    bootstrap_values: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-environment, per-agent GAE advantages and returns.

    ``terminations`` are true episodic terminations (no bootstrap). Time-limit
    ``truncations`` must keep bootstrapping with the value of the final observation,
    supplied through ``bootstrap_values``; otherwise the critic is systematically
    biased low on every episode that merely ran out of time.
    """

    if rewards.shape != values.shape:
        raise ValueError('rewards and values must have the same shape.')
    terminations = _per_agent(terminations, rewards, 'terminations')
    if truncations is not None:
        truncations = _per_agent(truncations, rewards, 'truncations')
    if bootstrap_values is not None:
        bootstrap_values = _per_agent(bootstrap_values, rewards, 'bootstrap_values')

    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(last_values)
    for timestep in reversed(range(rewards.size(0))):
        next_value = last_values if timestep == rewards.size(0) - 1 else values[timestep + 1]
        if truncations is not None and bootstrap_values is not None:
            next_value = torch.where(
                truncations[timestep].bool(), bootstrap_values[timestep], next_value
            )
        not_terminated = (~terminations[timestep].bool()).to(rewards.dtype)
        delta = rewards[timestep] + gamma * next_value * not_terminated - values[timestep]
        gae = delta + gamma * gae_lambda * not_terminated * gae
        advantages[timestep] = gae
    return advantages, advantages + values


class ReturnScaler:
    """Running scale for raw episodic returns, estimated with Welford's algorithm.

    PPO is scale sensitive: with raw episode returns around 1e3 the value loss (and hence
    the critic gradient that also flows through the shared encoder) dwarfs the policy
    loss. Dividing every reward by the running standard deviation of *completed* episode
    returns keeps value targets O(1) without touching the reward ordering.

    Only finished episodes feed the estimate, so partial episodes (truncations, resets)
    cannot bias it. ``scale`` is read once per rollout, which keeps the transform
    constant inside a batch and therefore keeps the GAE targets self-consistent.
    """

    def __init__(self, min_std: float = 1.0, max_std: float = 1.0e4) -> None:
        if not 0.0 < min_std <= max_std:
            raise ValueError('ReturnScaler needs 0 < min_std <= max_std.')
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    @property
    def std(self) -> float:
        return math.sqrt(self.m2 / self.count) if self.count > 0 else 0.0

    def scale(self) -> float:
        return 1.0 / min(max(self.std, self.min_std), self.max_std)

    def update(self, returns: torch.Tensor) -> None:
        """Fold a batch of completed-episode raw returns into the running estimate."""

        values = returns.detach().reshape(-1).to(torch.float64)
        batch = values.numel()
        if batch == 0:
            return
        batch_mean = float(values.mean())
        batch_m2 = float(values.var(unbiased=False)) * batch if batch > 1 else 0.0
        if self.count == 0:
            self.count, self.mean, self.m2 = batch, batch_mean, batch_m2
            return
        total = self.count + batch
        delta = batch_mean - self.mean
        self.mean += delta * batch / total
        self.m2 += batch_m2 + delta * delta * self.count * batch / total
        self.count = total

    def state_dict(self) -> Dict[str, float]:
        return {
            'count': float(self.count),
            'mean': float(self.mean),
            'm2': float(self.m2),
            'min_std': float(self.min_std),
            'max_std': float(self.max_std),
        }

    def load_state_dict(self, state: Dict[str, float]) -> None:
        self.count = int(state.get('count', 0))
        self.mean = float(state.get('mean', 0.0))
        self.m2 = float(state.get('m2', 0.0))
        self.min_std = float(state.get('min_std', self.min_std))
        self.max_std = float(state.get('max_std', self.max_std))


class ValueNorm:
    """Running mean/std of value targets, used only on the critic's regression target.

    ``ReturnScaler`` rescales the *reward*, which forces one scale for the whole batch;
    ``ValueNorm`` rescales the *target* instead, so GAE still runs in raw physical units and
    the task / cost advantages stay commensurable (``beta_cost`` is only meaningful if both
    sides share a unit). The critic sees normalised targets, everything else sees raw ones.

    MAPPO-style unbiased EMA over first and second raw moments (``E[x]`` and ``E[x^2]``)
    with ``decay`` as the retention factor, so between-batch shifts contribute to the
    variance and early updates are not inflated by premature debiasing. A ``min_std`` floor
    prevents near-zero cost returns from blowing up floating-point residue to O(1).
    """

    def __init__(self, decay: float = 0.99, min_std: float = 1e-2) -> None:
        if not 0.0 <= decay < 1.0:
            raise ValueError('ValueNorm decay must be in [0, 1).')
        if min_std <= 0.0:
            raise ValueError('ValueNorm min_std must be positive.')
        self.decay = float(decay)
        self.min_std = float(min_std)
        self.count = 0
        self.running_mean = 0.0
        self.running_mean_sq = 0.0
        self.debiasing_term = 0.0

    def update(self, values: torch.Tensor) -> None:
        values = values.detach().reshape(-1).to(torch.float64)
        if values.numel() == 0:
            return
        batch_mean = float(values.mean())
        batch_mean_sq = float(values.pow(2).mean())
        self.running_mean = self.decay * self.running_mean + (1.0 - self.decay) * batch_mean
        self.running_mean_sq = (
            self.decay * self.running_mean_sq + (1.0 - self.decay) * batch_mean_sq
        )
        self.debiasing_term = self.decay * self.debiasing_term + (1.0 - self.decay)
        self.count += 1

    @property
    def mean(self) -> float:
        if self.debiasing_term <= 0.0:
            return 0.0
        return self.running_mean / self.debiasing_term

    @property
    def std(self) -> float:
        if self.debiasing_term <= 0.0:
            return 1.0
        mean = self.running_mean / self.debiasing_term
        mean_sq = self.running_mean_sq / self.debiasing_term
        var = max(mean_sq - mean * mean, 0.0)
        return max(math.sqrt(var), self.min_std)

    def normalize(self, values: torch.Tensor) -> torch.Tensor:
        return (values - self.mean) / self.std

    def denormalize(self, values: torch.Tensor) -> torch.Tensor:
        return values * self.std + self.mean

    def state_dict(self) -> Dict[str, float]:
        return {
            'decay': float(self.decay),
            'min_std': float(self.min_std),
            'count': float(self.count),
            'running_mean': float(self.running_mean),
            'running_mean_sq': float(self.running_mean_sq),
            'debiasing_term': float(self.debiasing_term),
        }

    def load_state_dict(self, state: Dict[str, float]) -> None:
        self.decay = float(state.get('decay', self.decay))
        self.min_std = float(state.get('min_std', self.min_std))
        self.count = int(state.get('count', 0))
        self.running_mean = float(state.get('running_mean', 0.0))
        self.running_mean_sq = float(state.get('running_mean_sq', 0.0))
        self.debiasing_term = float(state.get('debiasing_term', 0.0))


@dataclass
class RolloutBatch:
    observations: torch.Tensor
    actions: torch.Tensor
    # ``rewards`` is the net (task - safety cost) signal, already divided by ``reward_scale``.
    rewards: torch.Tensor
    # The two components, scaled by the same factor. Keeping them apart is what allows each
    # critic and each policy head to be corrected by its own advantage.
    task_rewards: torch.Tensor
    safety_costs: torch.Tensor
    # Raw-scale breakdown of the safety cost, for diagnostics only.
    hit_costs: torch.Tensor
    clearance_costs: torch.Tensor
    boundary_costs: torch.Tensor
    dones: torch.Tensor
    terminations: torch.Tensor
    truncations: torch.Tensor
    bootstrap_values: torch.Tensor
    old_log_probs: torch.Tensor
    old_log_probs_pan_zoom: torch.Tensor
    old_log_probs_movement: torch.Tensor
    old_values: torch.Tensor
    gumbel_noise: torch.Tensor
    initial_hidden: torch.Tensor
    next_observation: torch.Tensor
    last_values: torch.Tensor
    graph_density: torch.Tensor
    collisions: torch.Tensor
    obstacle_collisions: torch.Tensor
    inter_uav_collisions: torch.Tensor
    boundary_crossings: torch.Tensor
    collision_counts: torch.Tensor
    collision_steps: torch.Tensor
    tracking_progress: torch.Tensor
    instant_coverage_rates: torch.Tensor
    success_rates: torch.Tensor
    # Expected off-diagonal graph density under the sampling distribution, shape [steps, envs].
    edge_prob_mean: torch.Tensor
    completed_episode_returns: torch.Tensor
    completed_episode_lengths: torch.Tensor
    completed_episode_coverage_rates: torch.Tensor
    completed_episode_tracking_progress: torch.Tensor
    completed_episode_success_rates: torch.Tensor
    completed_episode_task_returns: torch.Tensor
    completed_episode_safety_costs: torch.Tensor
    task_advantages: Optional[torch.Tensor] = None
    task_returns: Optional[torch.Tensor] = None
    cost_advantages: Optional[torch.Tensor] = None
    cost_returns: Optional[torch.Tensor] = None
    advantages: Optional[torch.Tensor] = None
    returns: Optional[torch.Tensor] = None
    # Rewards stored in ``rewards`` are already divided by this factor; every reported
    # metric is converted back to raw reward units with it.
    reward_scale: float = 1.0
    # Global states for the centralised critic: [steps, batch, state_dim] plus s_T.
    states: Optional[torch.Tensor] = None
    next_state: Optional[torch.Tensor] = None


@dataclass
class RolloutBuffer:
    initial_hidden: torch.Tensor
    _observations: List[torch.Tensor] = field(default_factory=list)
    _actions: List[torch.Tensor] = field(default_factory=list)
    _task_rewards: List[torch.Tensor] = field(default_factory=list)
    _safety_costs: List[torch.Tensor] = field(default_factory=list)
    _hit_costs: List[torch.Tensor] = field(default_factory=list)
    _clearance_costs: List[torch.Tensor] = field(default_factory=list)
    _boundary_costs: List[torch.Tensor] = field(default_factory=list)
    _dones: List[torch.Tensor] = field(default_factory=list)
    _terminations: List[torch.Tensor] = field(default_factory=list)
    _truncations: List[torch.Tensor] = field(default_factory=list)
    _bootstrap_values: List[torch.Tensor] = field(default_factory=list)
    _old_log_probs: List[torch.Tensor] = field(default_factory=list)
    _old_log_probs_pan_zoom: List[torch.Tensor] = field(default_factory=list)
    _old_log_probs_movement: List[torch.Tensor] = field(default_factory=list)
    _old_values: List[torch.Tensor] = field(default_factory=list)
    _gumbel_noise: List[torch.Tensor] = field(default_factory=list)
    _graph_density: List[torch.Tensor] = field(default_factory=list)
    _collisions: List[torch.Tensor] = field(default_factory=list)
    _obstacle_collisions: List[torch.Tensor] = field(default_factory=list)
    _inter_uav_collisions: List[torch.Tensor] = field(default_factory=list)
    _boundary_crossings: List[torch.Tensor] = field(default_factory=list)
    _collision_counts: List[torch.Tensor] = field(default_factory=list)
    _collision_steps: List[torch.Tensor] = field(default_factory=list)
    _tracking_progress: List[torch.Tensor] = field(default_factory=list)
    _instant_coverage_rates: List[torch.Tensor] = field(default_factory=list)
    _success_rates: List[torch.Tensor] = field(default_factory=list)
    _edge_prob_mean: List[torch.Tensor] = field(default_factory=list)
    _mean_coverage_rates: List[torch.Tensor] = field(default_factory=list)
    _states: List[torch.Tensor] = field(default_factory=list)
    _next_observation: Optional[torch.Tensor] = None
    _next_state: Optional[torch.Tensor] = None
    _last_values: Optional[torch.Tensor] = None

    def add(
        self,
        observation: torch.Tensor,
        action: torch.Tensor,
        task_reward: torch.Tensor,
        safety_cost: torch.Tensor,
        hit_cost: torch.Tensor,
        clearance_cost: torch.Tensor,
        boundary_cost: torch.Tensor,
        done: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        bootstrap_value: torch.Tensor,
        old_log_prob: torch.Tensor,
        old_log_prob_pan_zoom: torch.Tensor,
        old_log_prob_movement: torch.Tensor,
        old_value: torch.Tensor,
        gumbel_noise: torch.Tensor,
        graph_density: torch.Tensor,
        collision: torch.Tensor,
        obstacle_collision: torch.Tensor,
        inter_uav_collision: torch.Tensor,
        boundary_crossing: torch.Tensor,
        collision_count: torch.Tensor,
        collision_step: torch.Tensor,
        tracking_progress: torch.Tensor,
        instant_coverage_rate: torch.Tensor,
        success_rate: torch.Tensor,
        mean_coverage_rate: torch.Tensor,
        edge_prob_mean: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> None:
        self._observations.append(observation.detach().clone())
        self._actions.append(action.detach().clone())
        self._task_rewards.append(task_reward.detach().clone())
        self._safety_costs.append(safety_cost.detach().clone())
        self._hit_costs.append(hit_cost.detach().clone())
        self._clearance_costs.append(clearance_cost.detach().clone())
        self._boundary_costs.append(boundary_cost.detach().clone())
        self._dones.append(done.detach().clone().bool())
        self._terminations.append(terminated.detach().clone().bool())
        self._truncations.append(truncated.detach().clone().bool())
        self._bootstrap_values.append(bootstrap_value.detach().clone())
        self._old_log_probs.append(old_log_prob.detach().clone())
        self._old_log_probs_pan_zoom.append(old_log_prob_pan_zoom.detach().clone())
        self._old_log_probs_movement.append(old_log_prob_movement.detach().clone())
        self._old_values.append(old_value.detach().clone())
        self._gumbel_noise.append(gumbel_noise.detach().clone())
        self._graph_density.append(graph_density.detach().clone())
        self._collisions.append(collision.detach().clone().bool())
        self._obstacle_collisions.append(obstacle_collision.detach().clone().bool())
        self._inter_uav_collisions.append(inter_uav_collision.detach().clone().bool())
        self._boundary_crossings.append(boundary_crossing.detach().clone().bool())
        self._collision_counts.append(collision_count.detach().clone().to(torch.int64))
        self._collision_steps.append(collision_step.detach().clone().to(torch.int64))
        self._tracking_progress.append(tracking_progress.detach().clone())
        self._instant_coverage_rates.append(instant_coverage_rate.detach().clone())
        self._success_rates.append(success_rate.detach().clone())
        self._mean_coverage_rates.append(mean_coverage_rate.detach().clone())
        self._edge_prob_mean.append(edge_prob_mean.detach().clone())
        if state is not None:
            self._states.append(state.detach().clone())

    def finish(
        self,
        next_observation: torch.Tensor,
        last_values: torch.Tensor,
        next_state: Optional[torch.Tensor] = None,
    ) -> None:
        self._next_observation = next_observation.detach().clone()
        self._last_values = last_values.detach().clone()
        if next_state is not None:
            self._next_state = next_state.detach().clone()

    def as_batch(
        self,
        gamma: float,
        gae_lambda: float,
        reward_scale: float = 1.0,
        *,
        task_norm: Optional['ValueNorm'] = None,
        cost_norm: Optional['ValueNorm'] = None,
    ) -> RolloutBatch:
        if not self._observations or self._next_observation is None or self._last_values is None:
            raise RuntimeError('The rollout must contain transitions and be finished first.')
        observations = torch.stack(self._observations)
        actions = torch.stack(self._actions)
        raw_task_rewards = torch.stack(self._task_rewards)
        raw_safety_costs = torch.stack(self._safety_costs)
        hit_costs = torch.stack(self._hit_costs)
        clearance_costs = torch.stack(self._clearance_costs)
        boundary_costs = torch.stack(self._boundary_costs)
        reward_scale = float(reward_scale)
        task_rewards = raw_task_rewards * reward_scale
        safety_costs = raw_safety_costs * reward_scale
        rewards = task_rewards - safety_costs
        dones = torch.stack(self._dones)
        terminations = torch.stack(self._terminations)
        truncations = torch.stack(self._truncations)
        bootstrap_values = torch.stack(self._bootstrap_values)
        old_log_probs = torch.stack(self._old_log_probs)
        old_log_probs_pan_zoom = torch.stack(self._old_log_probs_pan_zoom)
        old_log_probs_movement = torch.stack(self._old_log_probs_movement)
        old_values = torch.stack(self._old_values)
        gumbel_noise = torch.stack(self._gumbel_noise)
        graph_density = torch.stack(self._graph_density)
        collisions = torch.stack(self._collisions)
        obstacle_collisions = torch.stack(self._obstacle_collisions)
        inter_uav_collisions = torch.stack(self._inter_uav_collisions)
        boundary_crossings = torch.stack(self._boundary_crossings)
        collision_counts = torch.stack(self._collision_counts)
        collision_steps = torch.stack(self._collision_steps)
        tracking_progress = torch.stack(self._tracking_progress)
        instant_coverage_rates = torch.stack(self._instant_coverage_rates)
        success_rates = torch.stack(self._success_rates)
        mean_coverage_rates = torch.stack(self._mean_coverage_rates)
        edge_prob_mean = torch.stack(self._edge_prob_mean)

        # Episode statistics are logged in raw reward units, independent of the scaler. They are
        # averaged over the team: with per-agent safety costs, agent 0 no longer stands for the
        # team, so reading ``raw_rewards[timestep, :, 0]`` would be an arbitrary sample.
        completed_returns: List[torch.Tensor] = []
        completed_task_returns: List[torch.Tensor] = []
        completed_safety_costs: List[torch.Tensor] = []
        completed_lengths: List[torch.Tensor] = []
        running_returns = torch.zeros_like(raw_task_rewards[0, :, 0])
        running_task = torch.zeros_like(running_returns)
        running_cost = torch.zeros_like(running_returns)
        running_lengths = torch.zeros_like(running_returns, dtype=torch.int64)
        for timestep in range(raw_task_rewards.size(0)):
            step_task = raw_task_rewards[timestep].mean(dim=-1)
            step_cost = raw_safety_costs[timestep].mean(dim=-1)
            running_task = running_task + step_task
            running_cost = running_cost + step_cost
            running_returns = running_returns + step_task - step_cost
            running_lengths = running_lengths + 1
            finished = dones[timestep, :, 0]
            if bool(finished.any()):
                completed_returns.append(running_returns[finished])
                completed_task_returns.append(running_task[finished])
                completed_safety_costs.append(running_cost[finished])
                completed_lengths.append(running_lengths[finished])
                running_returns = torch.where(finished, torch.zeros_like(running_returns), running_returns)
                running_task = torch.where(finished, torch.zeros_like(running_task), running_task)
                running_cost = torch.where(finished, torch.zeros_like(running_cost), running_cost)
                running_lengths = torch.where(finished, torch.zeros_like(running_lengths), running_lengths)

        def concat(chunks: List[torch.Tensor]) -> torch.Tensor:
            return torch.cat(chunks) if chunks else raw_task_rewards.new_empty((0,))

        def concat_int(chunks: List[torch.Tensor]) -> torch.Tensor:
            return (
                torch.cat(chunks)
                if chunks
                else torch.empty(0, device=rewards.device, dtype=torch.int64)
            )

        completed_mask = dones[..., 0]
        completed_episode_coverage_rates = mean_coverage_rates[completed_mask]
        completed_episode_tracking_progress = tracking_progress[completed_mask]
        completed_episode_success_rates = success_rates[completed_mask]
        # The two signals use *different* critics over the *same* scale, so the two advantages
        # stay commensurable: subtracting two independently normalised advantages would make a
        # residual 1e-3 safety cost look like a full-size penalty.
        #
        # GAE always runs in raw physical units. The critic outputs live in normalised space,
        # so they are mapped back with the *current* (pre-update) statistics; the normalised
        # targets used by the value loss are rebuilt later with the post-update statistics.
        if task_norm is not None:
            values_task = task_norm.denormalize(old_values[..., 0])
            last_task = task_norm.denormalize(self._last_values[..., 0])
            boot_task = task_norm.denormalize(bootstrap_values[..., 0])
        else:
            values_task = old_values[..., 0]
            last_task = self._last_values[..., 0]
            boot_task = bootstrap_values[..., 0]
        if cost_norm is not None:
            values_cost = cost_norm.denormalize(old_values[..., 1])
            last_cost = cost_norm.denormalize(self._last_values[..., 1])
            boot_cost = cost_norm.denormalize(bootstrap_values[..., 1])
        else:
            values_cost = old_values[..., 1]
            last_cost = self._last_values[..., 1]
            boot_cost = bootstrap_values[..., 1]
        task_advantages, task_returns = compute_gae(
            task_rewards,
            values_task,
            terminations,
            last_task,
            gamma=gamma,
            gae_lambda=gae_lambda,
            truncations=truncations,
            bootstrap_values=boot_task,
        )
        cost_advantages, cost_returns = compute_gae(
            safety_costs,
            values_cost,
            terminations,
            last_cost,
            gamma=gamma,
            gae_lambda=gae_lambda,
            truncations=truncations,
            bootstrap_values=boot_cost,
        )
        return RolloutBatch(
            observations=observations,
            actions=actions,
            rewards=rewards,
            task_rewards=task_rewards,
            safety_costs=safety_costs,
            hit_costs=hit_costs,
            clearance_costs=clearance_costs,
            boundary_costs=boundary_costs,
            dones=dones,
            terminations=terminations,
            truncations=truncations,
            bootstrap_values=bootstrap_values,
            old_log_probs=old_log_probs,
            old_log_probs_pan_zoom=old_log_probs_pan_zoom,
            old_log_probs_movement=old_log_probs_movement,
            old_values=old_values,
            gumbel_noise=gumbel_noise,
            initial_hidden=self.initial_hidden.detach().clone(),
            next_observation=self._next_observation,
            last_values=self._last_values,
            graph_density=graph_density,
            collisions=collisions,
            obstacle_collisions=obstacle_collisions,
            inter_uav_collisions=inter_uav_collisions,
            boundary_crossings=boundary_crossings,
            collision_counts=collision_counts,
            collision_steps=collision_steps,
            tracking_progress=tracking_progress,
            instant_coverage_rates=instant_coverage_rates,
            success_rates=success_rates,
            edge_prob_mean=edge_prob_mean,
            completed_episode_returns=concat(completed_returns),
            completed_episode_lengths=concat_int(completed_lengths),
            completed_episode_coverage_rates=completed_episode_coverage_rates,
            completed_episode_tracking_progress=completed_episode_tracking_progress,
            completed_episode_success_rates=completed_episode_success_rates,
            completed_episode_task_returns=concat(completed_task_returns),
            completed_episode_safety_costs=concat(completed_safety_costs),
            task_advantages=task_advantages.detach(),
            task_returns=task_returns.detach(),
            cost_advantages=cost_advantages.detach(),
            cost_returns=cost_returns.detach(),
            advantages=(task_advantages - cost_advantages).detach(),
            returns=(task_returns - cost_returns).detach(),
            reward_scale=reward_scale,
            states=torch.stack(self._states) if self._states else None,
            next_state=self._next_state,
        )


class PPOTrainer:
    """On-policy PPO trainer for the batched TorchMultiCamera interface."""

    def __init__(
        self,
        policy: CommunicationPolicy,
        env,
        *,
        rotation_step: Optional[float] = None,
        zooming_step: Optional[float] = None,
        camera_step_size: Optional[float] = None,
        learning_rate: float = 5e-3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.0,
        ppo_epochs: int = 5,
        max_grad_norm: float = 0.5,
        normalize_returns: bool = True,
        cost_advantage_weight: float = 1.0,
        target_kl: Optional[float] = None,
        comm_budget: Optional[float] = None,
        comm_lambda_lr: float = 0.02,
        comm_lambda_max: float = 5.0,
        comm_warmup_iterations: int = 0,
        scheduler_lr: Optional[float] = 2e-4,
        critic: Optional[CentralizedCritic] = None,
        critic_lr: Optional[float] = None,
        value_normalization: bool = True,
    ):
        self.policy = policy
        self.env = env
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_range = float(clip_range)
        self.value_coef = float(value_coef)
        self.entropy_coef = float(entropy_coef)
        self.ppo_epochs = int(ppo_epochs)
        self.max_grad_norm = float(max_grad_norm)
        if self.ppo_epochs <= 0:
            raise ValueError('ppo_epochs must be positive.')
        # beta_cost in front of the safety advantage: only the movement head sees it, because
        # only a movement command can change the distance to an obstacle. The pan/zoom head is
        # driven by the task advantage alone.
        if cost_advantage_weight < 0.0:
            raise ValueError('cost_advantage_weight must be nonnegative.')
        self.cost_advantage_weight = float(cost_advantage_weight)
        if target_kl is not None and target_kl <= 0.0:
            raise ValueError('target_kl must be positive when set.')
        self.target_kl = None if target_kl is None else float(target_kl)
        if rotation_step is None:
            rotation_step = float(env.env.config.camera_rotation_step)
        if zooming_step is None:
            zooming_step = float(env.env.config.camera_zooming_step)
        if camera_step_size is None:
            camera_step_size = float(env.env.config.camera_step_size)
        self.rotation_step = rotation_step
        self.zooming_step = zooming_step
        self.camera_step_size = camera_step_size
        self.normalize_returns = bool(normalize_returns)
        # Communication budget, handled as a CMDP with dual ascent:
        #     minimise  L_PPO + lambda * (p_bar - rho)
        #     lambda <- clip(lambda + eta * (p_bar - rho), 0, lambda_max)
        # ``lambda`` is a constant for the primal step (it is a Python float, so it carries no
        # gradient) and is updated once per rollout from the density the behaviour policy
        # actually produced. ``p_bar`` itself is an exact, noise-free quantity, so this term
        # never routes through the straight-through estimator.
        if comm_budget is not None and not 0.0 <= float(comm_budget) <= 1.0:
            raise ValueError('comm_budget must be a density in [0, 1].')
        if comm_lambda_lr < 0 or comm_lambda_max < 0:
            raise ValueError('comm_lambda_lr and comm_lambda_max must be nonnegative.')
        self.comm_budget = None if comm_budget is None else float(comm_budget)
        self.comm_lambda_lr = float(comm_lambda_lr)
        self.comm_lambda_max = float(comm_lambda_max)
        self.comm_warmup_iterations = int(comm_warmup_iterations)
        self.comm_lambda = 0.0
        self.update_count = 0
        self.return_scaler = ReturnScaler()
        if scheduler_lr is not None and float(scheduler_lr) < 0.0:
            raise ValueError('scheduler_lr must be nonnegative when set.')
        self.scheduler_lr = None if scheduler_lr is None else float(scheduler_lr)
        scheduler = getattr(policy, 'scheduler', None)
        if scheduler is not None and self.scheduler_lr is not None:
            scheduler_params = list(scheduler.parameters())
            scheduler_param_ids = {id(param) for param in scheduler_params}
            trunk_params = [param for param in policy.parameters() if id(param) not in scheduler_param_ids]
            param_groups = []
            if trunk_params:
                param_groups.append({'params': trunk_params, 'lr': learning_rate})
            if scheduler_params:
                param_groups.append({'params': scheduler_params, 'lr': self.scheduler_lr})
            self.optimizer = torch.optim.Adam(param_groups)
        else:
            self.optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)

        # --- CTDE critic -------------------------------------------------------------
        # The critic is a separate module with its own optimiser. Two consequences that
        # matter in practice: a critic gradient spike can no longer shrink the actor's step
        # through a shared clip, and the actor's parameters contain no value head at all, so
        # the deployed policy is genuinely decentralised.
        if critic is None:
            state_dim = getattr(env, 'state_dim', None)
            observation_dim = getattr(env, 'observation_dim', None)
            if state_dim is not None and observation_dim is not None:
                critic = CentralizedCritic(int(state_dim), int(observation_dim))
        if critic is not None:
            critic = critic.to(next(policy.parameters()).device)
        self.critic = critic
        self.value_normalization = bool(value_normalization)
        self.task_value_norm = ValueNorm(decay=0.99, min_std=1e-2)
        self.cost_value_norm = ValueNorm(decay=0.99, min_std=0.1)
        self.critic_optimizer = None
        if self.critic is not None:
            critic_optimizer_lr = learning_rate if critic_lr is None else float(critic_lr)
            self.critic_optimizer = torch.optim.Adam(
                self.critic.parameters(), lr=critic_optimizer_lr
            )

    def _current_state(self, observation: torch.Tensor) -> Optional[torch.Tensor]:
        """Normalised global state, or ``None`` for environments without one."""

        if not hasattr(self.env, 'state'):
            return None
        state = self.env.state()
        return torch.as_tensor(state, device=observation.device, dtype=observation.dtype)

    @staticmethod
    def _select_hidden(hidden, rows: torch.Tensor):
        if hidden is None:
            return None
        return type(hidden)(
            task=hidden.task.index_select(0, rows),
            cost=hidden.cost.index_select(0, rows),
        )

    def collect_rollout(self, steps: int) -> RolloutBatch:
        if steps <= 0:
            raise ValueError('steps must be positive.')
        self.policy.eval()
        if self.critic is not None:
            self.critic.eval()
        observation = self.env.reset()
        batch, agents = observation.shape[:2]
        hidden = self.policy.initial_hidden(batch, agents, device=observation.device, dtype=observation.dtype)
        previous_done = torch.zeros(batch, device=observation.device, dtype=torch.bool)
        state = self._current_state(observation)
        critic_hidden = (
            self.critic.initial_hidden(
                batch, agents, device=observation.device, dtype=observation.dtype
            )
            if self.critic is not None
            else None
        )
        buffer = RolloutBuffer(initial_hidden=hidden)
        # Raw (unscaled) return of the episode currently running in each environment. Only
        # finished episodes are folded into the scaler, so partial ones cannot bias it.
        raw_episode_return = torch.zeros(batch, device=observation.device, dtype=observation.dtype)
        with torch.no_grad():
            for _ in range(steps):
                output = self.policy(
                    observation,
                    hidden,
                    reset_mask=previous_done,
                    deterministic=False,
                )
                camera_action = discrete_camera_actions(
                    output.action[..., 0],
                    self.rotation_step,
                    self.zooming_step,
                    movement_actions=output.action[..., 1],
                    camera_step_size=self.camera_step_size,
                    dtype=observation.dtype,
                )
                next_observation, reward, done, info = self.env.step(camera_action)
                # Critic forward runs on (s_t, o_t) with the *previous* done mask, mirroring
                # the actor: both recurrent states reset on the same boundary.
                if self.critic is not None and state is not None:
                    critic_output = self.critic(
                        state, observation, critic_hidden, reset_mask=previous_done
                    )
                    value = critic_output.value.to(observation.dtype)
                    critic_hidden = critic_output.next_hidden
                else:
                    critic_output = None
                    value = output.value
                    if value is None:
                        # Degraded path: without a critic the rollout still has to carry a
                        # value tensor of the right shape, otherwise GAE cannot run.
                        value = torch.zeros(
                            batch, agents, 2, device=observation.device, dtype=observation.dtype
                        )
                done_batch = done.bool()
                finished = done_batch.any(dim=-1)
                # The reward is per agent now (shared task reward minus that agent's own safety
                # cost), so the episode return is the team mean rather than agent 0's slice.
                task_reward = torch.as_tensor(
                    info['task_rewards'] if 'task_rewards' in info else reward,
                    device=observation.device,
                    dtype=observation.dtype,
                )
                safety_cost = torch.as_tensor(
                    info.get('agent_safety_cost', torch.zeros_like(reward)),
                    device=observation.device,
                    dtype=observation.dtype,
                )
                hit_cost = torch.as_tensor(
                    info.get('agent_hit_cost', torch.zeros_like(reward)),
                    device=observation.device,
                    dtype=observation.dtype,
                )
                clearance_cost = torch.as_tensor(
                    info.get('agent_clearance_cost', torch.zeros_like(reward)),
                    device=observation.device,
                    dtype=observation.dtype,
                )
                boundary_cost = torch.as_tensor(
                    info.get('agent_boundary_cost', torch.zeros_like(reward)),
                    device=observation.device,
                    dtype=observation.dtype,
                )
                net_reward = task_reward - safety_cost
                raw_episode_return = raw_episode_return + net_reward.mean(dim=-1)
                if bool(finished.any()):
                    self.return_scaler.update(raw_episode_return[finished])
                    raw_episode_return = torch.where(
                        finished,
                        torch.zeros_like(raw_episode_return),
                        raw_episode_return,
                    )
                collision = torch.as_tensor(
                    info.get('collision', torch.zeros(batch, device=observation.device)),
                    device=observation.device,
                    dtype=torch.bool,
                )
                obstacle_collision = torch.as_tensor(
                    info.get('collision_obstacle', torch.zeros_like(collision)),
                    device=observation.device,
                    dtype=torch.bool,
                )
                inter_uav_collision = torch.as_tensor(
                    info.get('collision_inter_uav', torch.zeros_like(collision)),
                    device=observation.device,
                    dtype=torch.bool,
                )
                boundary_crossing = torch.as_tensor(
                    info.get('boundary_crossing', torch.zeros_like(collision)),
                    device=observation.device,
                    dtype=torch.bool,
                )
                collision_count = torch.as_tensor(
                    info.get('collision_count', torch.zeros(batch, device=observation.device)),
                    device=observation.device,
                    dtype=torch.int64,
                )
                collision_step = torch.as_tensor(
                    info.get('collision_step', torch.full((batch,), -1, device=observation.device)),
                    device=observation.device,
                    dtype=torch.int64,
                )
                tracking_progress = torch.as_tensor(
                    info.get('tracking_progress', torch.zeros(batch, device=observation.device)),
                    device=observation.device,
                    dtype=observation.dtype,
                )
                instant_coverage_rate = torch.as_tensor(
                    info.get('instant_coverage_rate', torch.zeros(batch, device=observation.device)),
                    device=observation.device,
                    dtype=observation.dtype,
                )
                success_rate = torch.as_tensor(
                    info.get('success_rate', torch.zeros(batch, device=observation.device)),
                    device=observation.device,
                    dtype=observation.dtype,
                )
                mean_coverage_rate = torch.as_tensor(
                    info.get('mean_coverage_rate', torch.zeros(batch, device=observation.device)),
                    device=observation.device,
                    dtype=observation.dtype,
                )
                terminated = torch.as_tensor(
                    info.get('terminated', torch.zeros_like(done_batch)),
                    device=observation.device,
                    dtype=torch.bool,
                )
                truncated = torch.as_tensor(
                    info.get('truncated', torch.zeros_like(done_batch)),
                    device=observation.device,
                    dtype=torch.bool,
                )
                # Value of the last real observation, used only to bootstrap time-limit
                # truncations (the observation stored in ``next_observation`` is already reset).
                # Two values per agent, so the bootstrap is two values per agent as well.
                bootstrap_value = torch.zeros(
                    batch, agents, 2, device=observation.device, dtype=observation.dtype
                )
                if 'final_observation' in info and bool(truncated.any()) and self.critic is not None:
                    done_rows = info['done_indices']
                    truncated_rows = done_rows[truncated[done_rows]]
                    if truncated_rows.numel():
                        final_observation = info['final_observation']
                        if isinstance(final_observation, tuple):
                            final_observation = final_observation[0]
                        final_state = info.get('final_state')
                        if final_state is not None:
                            final_values = self.critic(
                                final_state.index_select(0, truncated_rows),
                                final_observation.index_select(0, truncated_rows),
                                self._select_hidden(critic_hidden, truncated_rows),
                            ).value
                            bootstrap_value = bootstrap_value.index_copy(
                                0, truncated_rows, final_values.to(observation.dtype)
                            )
                buffer.add(
                    observation,
                    output.action,
                    task_reward,
                    safety_cost,
                    hit_cost,
                    clearance_cost,
                    boundary_cost,
                    done_batch,
                    terminated,
                    truncated,
                    bootstrap_value,
                    output.log_prob,
                    output.log_prob_pan_zoom,
                    output.log_prob_movement,
                    value,
                    output.gumbel_noise,
                    output.graph_density,
                    collision,
                    obstacle_collision,
                    inter_uav_collision,
                    boundary_crossing,
                    collision_count,
                    collision_step,
                    tracking_progress,
                    instant_coverage_rate,
                    success_rate,
                    mean_coverage_rate,
                    output.edge_prob_mean,
                    state,
                )
                observation = next_observation
                hidden = output.next_hidden
                previous_done = done_batch.any(dim=-1)
                next_state = info.get('state')
                if next_state is not None:
                    state = torch.as_tensor(
                        next_state, device=observation.device, dtype=observation.dtype
                    )

            if self.critic is not None and state is not None:
                last_values = self.critic(
                    state, observation, critic_hidden, reset_mask=previous_done
                ).value.to(observation.dtype)
            else:
                last_values = self.policy(
                    observation,
                    hidden,
                    reset_mask=previous_done,
                    deterministic=False,
                ).value
                if last_values is None:
                    last_values = torch.zeros(
                        batch, agents, 2, device=observation.device, dtype=observation.dtype
                    )
            buffer.finish(observation, last_values, next_state=state)
        # Raw physical units throughout: GAE, returns and every logged metric. The critic's
        # own loss is the only place where targets get normalised (see update()).
        return buffer.as_batch(
            self.gamma,
            self.gae_lambda,
            1.0,
            task_norm=self.task_value_norm if self.value_normalization else None,
            cost_norm=self.cost_value_norm if self.value_normalization else None,
        )

    def _critic_values(self, rollout: RolloutBatch) -> Optional[torch.Tensor]:
        """Re-run the critic over the stored states: normalised values, [T, B, A, 2]."""

        if self.critic is None or rollout.states is None:
            return None
        if hasattr(self.critic, 'evaluate_sequence'):
            # One batched pass instead of ``steps`` per-timestep calls: the encoders are
            # time-invariant, only the GRUs need the loop.
            return self.critic.evaluate_sequence(
                rollout.states,
                rollout.observations,
                dones=rollout.dones,
            ).value
        steps, batch, agents = rollout.observations.shape[:3]
        critic_hidden = self.critic.initial_hidden(
            batch, agents,
            device=rollout.observations.device,
            dtype=rollout.observations.dtype,
        )
        previous_done = torch.zeros(
            batch, device=rollout.observations.device, dtype=torch.bool
        )
        values = []
        for timestep in range(steps):
            output = self.critic(
                rollout.states[timestep],
                rollout.observations[timestep],
                critic_hidden,
                reset_mask=previous_done,
            )
            values.append(output.value)
            critic_hidden = output.next_hidden
            previous_done = rollout.dones[timestep].any(dim=-1)
        return torch.stack(values)

    def _evaluate_rollout(self, rollout: RolloutBatch):
        critic_values = self._critic_values(rollout)
        if hasattr(self.policy, 'evaluate_actions_sequence'):
            output = self.policy.evaluate_actions_sequence(
                rollout.observations,
                rollout.actions,
                rollout.initial_hidden,
                dones=rollout.dones,
                gumbel_noise=rollout.gumbel_noise,
            )
            return (
                output.log_prob_pan_zoom,
                output.log_prob_movement,
                critic_values,
                output.entropy_pan_zoom,
                output.entropy_movement,
                output.graph_density,
                output.edge_prob_mean,
            )
        hidden = rollout.initial_hidden
        previous_done = torch.zeros(
            rollout.observations.size(1), device=rollout.observations.device, dtype=torch.bool
        )
        log_probs_pan_zoom, log_probs_movement = [], []
        entropies_pan_zoom, entropies_movement, densities = [], [], []
        edge_probs = []
        for timestep in range(rollout.observations.size(0)):
            output = self.policy.evaluate_actions(
                rollout.observations[timestep],
                rollout.actions[timestep],
                hidden,
                reset_mask=previous_done,
                gumbel_noise=rollout.gumbel_noise[timestep],
            )
            log_probs_pan_zoom.append(output.log_prob_pan_zoom)
            log_probs_movement.append(output.log_prob_movement)
            entropies_pan_zoom.append(output.entropy_pan_zoom)
            entropies_movement.append(output.entropy_movement)
            densities.append(output.graph_density)
            edge_probs.append(output.edge_prob_mean)
            hidden = output.next_hidden
            previous_done = rollout.dones[timestep].any(dim=-1)
        return (
            torch.stack(log_probs_pan_zoom),
            torch.stack(log_probs_movement),
            critic_values,
            torch.stack(entropies_pan_zoom),
            torch.stack(entropies_movement),
            torch.stack(densities),
            torch.stack(edge_probs),
        )

    @staticmethod
    def _normalize_advantage(advantage: torch.Tensor) -> torch.Tensor:
        valid = torch.isfinite(advantage)
        mean = advantage[valid].mean()
        std = advantage[valid].std(unbiased=False).clamp_min(1e-8)
        return ((advantage - mean) / std).detach()

    def _clipped_surrogate(
        self, new_log_prob: torch.Tensor, old_log_prob: torch.Tensor, advantage: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        log_ratio = new_log_prob - old_log_prob
        ratio = torch.exp(log_ratio)
        unclipped = ratio * advantage
        clipped = ratio.clamp(1.0 - self.clip_range, 1.0 + self.clip_range) * advantage
        loss = -torch.minimum(unclipped, clipped).mean()
        # Schulman's k3 estimator: non-negative, far lower variance than mean(old - new), and
        # therefore usable as an early-stopping signal.
        approx_kl = ((ratio - 1.0) - log_ratio).mean()
        clip_fraction = (torch.abs(ratio - 1.0) > self.clip_range).float().mean()
        return loss, approx_kl, clip_fraction

    def _clipped_value_loss(
        self, new_value: torch.Tensor, old_value: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        clipped = old_value + (new_value - old_value).clamp(-self.clip_range, self.clip_range)
        return 0.5 * torch.maximum(
            (new_value - target).pow(2), (clipped - target).pow(2)
        ).mean()

    def update(self, rollout: RolloutBatch) -> Dict[str, float]:
        if rollout.task_advantages is None or rollout.cost_advantages is None:
            raise RuntimeError('Rollout advantages and returns have not been computed.')
        self.policy.train()
        if self.critic is not None:
            self.critic.train()
        self.update_count += 1
        # Fold this batch's raw returns into both running statistics *before* building the
        # targets, so the very first update already has a usable scale (cold start), and the
        # targets below use the same statistics the critic is about to be compared against.
        # The old critic outputs are NOT re-normalised with the new statistics: at epoch 0
        # new_value == old_value must still hold, otherwise the clipped value loss fires
        # spuriously on the first pass.
        # Explained variance of the *pre-update* critic, measured with the statistics the
        # rollout was collected under (before this batch is folded in). Logged so a long run
        # can be diagnosed from metrics.jsonl without reloading checkpoints.
        with torch.no_grad():
            if self.value_normalization:
                old_task_values = self.task_value_norm.denormalize(rollout.old_values[..., 0])
                old_cost_values = self.cost_value_norm.denormalize(rollout.old_values[..., 1])
            else:
                old_task_values = rollout.old_values[..., 0]
                old_cost_values = rollout.old_values[..., 1]
            task_variance = rollout.task_returns.var(unbiased=False).clamp_min(1e-8)
            cost_variance = rollout.cost_returns.var(unbiased=False).clamp_min(1e-8)
            explained_variance_task = 1.0 - float(
                (rollout.task_returns - old_task_values).var(unbiased=False) / task_variance
            )
            explained_variance_cost = 1.0 - float(
                (rollout.cost_returns - old_cost_values).var(unbiased=False) / cost_variance
            )
        if self.value_normalization:
            self.task_value_norm.update(rollout.task_returns)
            self.cost_value_norm.update(rollout.cost_returns)
            task_targets = self.task_value_norm.normalize(rollout.task_returns)
            cost_targets = self.cost_value_norm.normalize(rollout.cost_returns)
        else:
            task_targets = rollout.task_returns
            cost_targets = rollout.cost_returns
        # The pan/zoom head is corrected by the task advantage alone: rotating or zooming cannot
        # change the distance to an obstacle, so charging it for contacts would only add noise.
        adv_cam = self._normalize_advantage(rollout.task_advantages)
        # Subtract first, normalise second. Normalising the cost advantage on its own would,
        # once avoidance matures and the residual cost is ~O(1e-3), blow that numerical jitter
        # up into an O(1) penalty.
        adv_mov = self._normalize_advantage(
            rollout.task_advantages - self.cost_advantage_weight * rollout.cost_advantages
        )
        last_stats: Dict[str, float] = {}
        for _ in range(self.ppo_epochs):
            (
                new_log_probs_cam,
                new_log_probs_mov,
                new_values,
                entropy_pan_zoom,
                entropy_movement,
                densities,
                edge_probs,
            ) = self._evaluate_rollout(rollout)

            policy_loss_cam, approx_kl_cam, clip_fraction_cam = self._clipped_surrogate(
                new_log_probs_cam, rollout.old_log_probs_pan_zoom, adv_cam
            )
            policy_loss_mov, approx_kl_mov, clip_fraction_mov = self._clipped_surrogate(
                new_log_probs_mov, rollout.old_log_probs_movement, adv_mov
            )
            policy_loss = policy_loss_cam + policy_loss_mov

            if self.critic is not None and new_values is not None:
                value_loss_task = self._clipped_value_loss(
                    new_values[..., 0], rollout.old_values[..., 0], task_targets
                )
                value_loss_cost = self._clipped_value_loss(
                    new_values[..., 1], rollout.old_values[..., 1], cost_targets
                )
                value_loss = value_loss_task + value_loss_cost
            else:
                value_loss_task = torch.zeros((), device=policy_loss.device, dtype=policy_loss.dtype)
                value_loss_cost = torch.zeros((), device=policy_loss.device, dtype=policy_loss.dtype)
                value_loss = torch.zeros((), device=policy_loss.device, dtype=policy_loss.dtype)

            entropy_pan_zoom_mean = entropy_pan_zoom.mean()
            entropy_movement_mean = entropy_movement.mean()
            entropy_mean = entropy_pan_zoom_mean + entropy_movement_mean
            # value_coef no longer balances two competing gradients inside one optimiser:
            # the critic has its own optimiser now, so this only scales the reported loss.
            loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_mean

            expected_density = edge_probs.mean()
            comm_loss_value = 0.0
            comm_loss = None
            if self.comm_budget is not None and not getattr(
                getattr(self.policy, 'scheduler', None), 'freeze_full_graph', False
            ):
                # lambda is a float, so this adds lambda * d relu(p_bar - rho) / d theta to the
                # scheduler weights and nothing else (the probability path is detached from
                # the shared encoder inside GraphScheduler). One-sided ReLU brakes immediately
                # once p_bar <= comm_budget, preventing multi-epoch overshooting toward zero.
                comm_loss = self.comm_lambda * F.relu(expected_density - self.comm_budget)
                comm_loss_value = float(comm_loss.detach())

            # Actor and critic backprop separately. With one shared optimiser a critic
            # gradient spike used to be clipped by the same global norm as the actor,
            # silently shrinking the policy step; now neither can touch the other.
            actor_loss = policy_loss - self.entropy_coef * entropy_mean
            if comm_loss is not None:
                actor_loss = actor_loss + comm_loss
            self.optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

            critic_grad_norm = torch.zeros((), device=grad_norm.device)
            if self.critic is not None and new_values is not None:
                self.critic_optimizer.zero_grad(set_to_none=True)
                value_loss.backward()
                critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(), self.max_grad_norm
                )
                self.critic_optimizer.step()
            approx_kl = approx_kl_cam + approx_kl_mov
            scale = float(rollout.reward_scale) if rollout.reward_scale else 1.0
            last_stats = {
                'loss': float(loss.detach()),
                'policy_loss': float(policy_loss.detach()),
                'policy_loss_cam': float(policy_loss_cam.detach()),
                'policy_loss_mov': float(policy_loss_mov.detach()),
                'value_loss': float(value_loss.detach()),
                'value_loss_task': float(value_loss_task.detach()),
                'value_loss_cost': float(value_loss_cost.detach()),
                'entropy': float(entropy_mean.detach()),
                'entropy_pan_zoom': float(entropy_pan_zoom_mean.detach()),
                'entropy_movement': float(entropy_movement_mean.detach()),
                'graph_density': float(densities.detach().mean()),
                'approx_kl': float(approx_kl.detach()),
                'approx_kl_cam': float(approx_kl_cam.detach()),
                'approx_kl_mov': float(approx_kl_mov.detach()),
                'clip_fraction': float(((clip_fraction_cam + clip_fraction_mov) / 2.0).detach()),
                'clip_fraction_cam': float(clip_fraction_cam.detach()),
                'clip_fraction_mov': float(clip_fraction_mov.detach()),
                'grad_norm': float(grad_norm.detach()),
                'critic_grad_norm': float(critic_grad_norm.detach()),
                'task_value_std': float(self.task_value_norm.std),
                'cost_value_std': float(self.cost_value_norm.std),
                'explained_variance_task': explained_variance_task,
                'explained_variance_cost': explained_variance_cost,
                'value_coef': float(self.value_coef),
                'comm_lambda': float(self.comm_lambda),
                'comm_loss': comm_loss_value,
                'expected_density': float(expected_density.detach()),
                # Raw reward units, so the numbers stay comparable to the previous runs.
                'mean_task_reward': float(rollout.task_rewards.mean()) / scale,
                'mean_safety_cost': float(rollout.safety_costs.mean()) / scale,
                # Breakdown tensors are stored unscaled (raw units) in RolloutBatch.
                'mean_hit_cost': float(rollout.hit_costs.mean()),
                'mean_clearance_cost': float(rollout.clearance_costs.mean()),
                'mean_boundary_cost': float(rollout.boundary_costs.mean()),
            }
            if self.target_kl is not None and float(approx_kl.detach()) > self.target_kl:
                # Skip the remaining epochs: the policy has already moved further from the
                # behaviour policy than the importance-sampling correction can absorb.
                last_stats['early_stopped'] = 1.0
                break
        if self.comm_budget is not None and not getattr(
            getattr(self.policy, 'scheduler', None), 'freeze_full_graph', False
        ):
            # Dual ascent uses the density the behaviour policy actually produced, i.e. the
            # rollout, not the last epoch of the update, so the multiplier tracks the policy
            # that generated the data.
            violation = float(rollout.edge_prob_mean.mean()) - self.comm_budget
            if self.update_count > self.comm_warmup_iterations:
                self.comm_lambda = min(
                    max(self.comm_lambda + self.comm_lambda_lr * violation, 0.0),
                    self.comm_lambda_max,
                )
            last_stats['comm_violation'] = violation
            last_stats['comm_lambda'] = float(self.comm_lambda)
            last_stats['comm_budget'] = float(self.comm_budget)
            last_stats['rollout_expected_density'] = float(rollout.edge_prob_mean.mean())
        completed_mask = rollout.dones[..., 0]
        completed_episodes = int(completed_mask.sum().item())
        collision_steps = rollout.collision_steps[rollout.collisions]
        completed_coverage = rollout.completed_episode_coverage_rates
        completed_progress = rollout.completed_episode_tracking_progress
        completed_success = rollout.completed_episode_success_rates
        last_stats.update(
            {
                'completed_episodes': float(completed_episodes),
                'terminated_episodes': float(rollout.terminations.sum()),
                'truncated_episodes': float(rollout.truncations.sum()),
                # Contacts no longer end episodes, so these are per-batch step rates.
                'collision_step_rate': float(rollout.collisions.to(rollout.rewards.dtype).mean()),
                'obstacle_collision_step_rate': float(
                    rollout.obstacle_collisions.to(rollout.rewards.dtype).mean()
                ),
                'inter_uav_collision_step_rate': float(
                    rollout.inter_uav_collisions.to(rollout.rewards.dtype).mean()
                ),
                'boundary_crossing_step_rate': float(
                    rollout.boundary_crossings.to(rollout.rewards.dtype).mean()
                ),
                'collision_count': float(rollout.collision_counts.sum()),
                'collision_count_per_episode': (
                    float(rollout.collision_counts.sum()) / completed_episodes
                    if completed_episodes else 0.0
                ),
                'mean_first_collision_step': (
                    float(collision_steps.float().mean()) if collision_steps.numel() else -1.0
                ),
                'mean_coverage_rate': (
                    float(completed_coverage.mean()) if completed_coverage.numel() else 0.0
                ),
                'mean_tracking_progress': float(rollout.tracking_progress.mean()),
                'mean_instant_coverage_rate': float(rollout.instant_coverage_rates.mean()),
                'mean_success_rate': float(rollout.success_rates.mean()),
                'completed_episode_coverage_rate': (
                    float(completed_coverage.mean()) if completed_coverage.numel() else 0.0
                ),
                'completed_episode_tracking_progress': (
                    float(completed_progress.mean()) if completed_progress.numel() else 0.0
                ),
                'completed_episode_success_rate': (
                    float(completed_success.mean()) if completed_success.numel() else 0.0
                ),
                'completed_episode_return': (
                    float(rollout.completed_episode_returns.mean())
                    if rollout.completed_episode_returns.numel() else 0.0
                ),
                'completed_episode_task_return': (
                    float(rollout.completed_episode_task_returns.mean())
                    if rollout.completed_episode_task_returns.numel() else 0.0
                ),
                'completed_episode_safety_cost': (
                    float(rollout.completed_episode_safety_costs.mean())
                    if rollout.completed_episode_safety_costs.numel() else 0.0
                ),
                'completed_episode_length': (
                    float(rollout.completed_episode_lengths.float().mean())
                    if rollout.completed_episode_lengths.numel() else 0.0
                ),
            }
        )
        # Reported in raw reward units: ``rewards``/``returns`` are already divided by the
        # scaler, and every consumer (logs, swanlab, early stopping) expects the raw scale.
        scale = float(rollout.reward_scale) if rollout.reward_scale else 1.0
        last_stats['reward_scale'] = scale
        last_stats['return_std'] = self.return_scaler.std
        last_stats['mean_reward'] = float(rollout.rewards.mean()) / scale
        last_stats['mean_return'] = float(rollout.returns.mean()) / scale
        return last_stats

    def train_iteration(self, steps: int) -> Dict[str, float]:
        return self.update(self.collect_rollout(steps))
