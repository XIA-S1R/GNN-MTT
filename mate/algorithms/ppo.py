from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from mate.algorithms.actions import discrete_camera_actions
from mate.algorithms.model import CentralizedCritic, CommunicationPolicy

__all__ = ['PPOTrainer', 'PIDLagrangian', 'ReturnScaler', 'ValueNorm', 'RolloutBuffer', 'compute_gae']


def _make_adam(params_or_groups, **kwargs) -> torch.optim.AdamW:
    # Use decoupled weight decay (AdamW) with explicit 0.0 default so trunk/critic stay
    # unregularized while the scheduler's 1e-4 decay cannot annihilate small-grad ReLU layers.
    kwargs.setdefault('weight_decay', 0.0)
    items = list(params_or_groups)
    tensors = []
    for item in items:
        if isinstance(item, dict):
            tensors.extend(item.get('params', ()))
        else:
            tensors.append(item)
    if tensors and all(
        isinstance(t, torch.Tensor) and t.is_cuda and t.is_floating_point() for t in tensors
    ):
        try:
            return torch.optim.AdamW(items, fused=True, **kwargs)
        except (RuntimeError, TypeError):
            pass
    return torch.optim.AdamW(items, **kwargs)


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


class PIDLagrangian:
    """Stooke et al. (ICML 2020) PID-Lagrangian multiplier for safety constraints.

    Applies EMA cost smoothing, one-sided proportional/derivative damping (reacting only
    when violation worsens), anti-windup integral clipping, and a warm start so early
    trajectories are not completely unconstrained.
    """

    def __init__(
        self,
        budget: float,
        *,
        kp: float = 2.0,
        ki: float = 0.2,
        kd: float = 2.0,
        ema_alpha: float = 0.8,
        init_lambda: float = 1.0,
        lambda_min: float = 0.0,
        lambda_max: float = 10.0,
        warmup_iterations: int = 0,
    ) -> None:
        if budget < 0.0:
            raise ValueError('PIDLagrangian budget must be nonnegative.')
        if kp < 0.0 or ki < 0.0 or kd < 0.0:
            raise ValueError('PID gains must be nonnegative.')
        if not 0.0 <= ema_alpha < 1.0:
            raise ValueError('ema_alpha must be in [0, 1).')
        if lambda_min > lambda_max:
            raise ValueError('lambda_min must be <= lambda_max.')
        if warmup_iterations < 0:
            raise ValueError('warmup_iterations must be nonnegative.')
        self.budget = float(budget)
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.ema_alpha = float(ema_alpha)
        self.init_lambda = float(init_lambda)
        self.lambda_min = float(lambda_min)
        self.lambda_max = float(lambda_max)
        self.warmup_iterations = int(warmup_iterations)

        self.step_count = 0
        self.integral = min(max(self.init_lambda, self.lambda_min), self.lambda_max)
        self.value = self.integral
        self.ema_cost: Optional[float] = None
        self.prev_ema: Optional[float] = None

    def update(self, observed_cost: float) -> float:
        cost = float(observed_cost)
        self.step_count += 1
        if self.ema_cost is None:
            self.ema_cost = cost
            self.prev_ema = cost
        else:
            self.ema_cost = self.ema_alpha * self.ema_cost + (1.0 - self.ema_alpha) * cost

        if self.step_count <= self.warmup_iterations:
            self.value = min(max(self.init_lambda, self.lambda_min), self.lambda_max)
            self.integral = self.value
            self.prev_ema = self.ema_cost
            return self.value

        delta = self.ema_cost - self.budget
        p_term = self.kp * max(0.0, delta)
        self.integral = min(
            max(self.integral + self.ki * delta, self.lambda_min),
            self.lambda_max,
        )
        d_term = self.kd * max(0.0, self.ema_cost - self.prev_ema)
        self.value = min(
            max(self.integral + p_term + d_term, self.lambda_min),
            self.lambda_max,
        )
        self.prev_ema = self.ema_cost
        return self.value

    def state_dict(self) -> Dict[str, object]:
        return {
            'budget': float(self.budget),
            'kp': float(self.kp),
            'ki': float(self.ki),
            'kd': float(self.kd),
            'ema_alpha': float(self.ema_alpha),
            'init_lambda': float(self.init_lambda),
            'lambda_min': float(self.lambda_min),
            'lambda_max': float(self.lambda_max),
            'warmup_iterations': int(self.warmup_iterations),
            'step_count': int(self.step_count),
            'integral': float(self.integral),
            'value': float(self.value),
            'ema_cost': self.ema_cost,
            'prev_ema': self.prev_ema,
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.budget = float(state.get('budget', self.budget))
        self.kp = float(state.get('kp', self.kp))
        self.ki = float(state.get('ki', self.ki))
        self.kd = float(state.get('kd', self.kd))
        self.ema_alpha = float(state.get('ema_alpha', self.ema_alpha))
        self.init_lambda = float(state.get('init_lambda', self.init_lambda))
        self.lambda_min = float(state.get('lambda_min', self.lambda_min))
        self.lambda_max = float(state.get('lambda_max', self.lambda_max))
        self.warmup_iterations = int(state.get('warmup_iterations', self.warmup_iterations))
        self.step_count = int(state.get('step_count', 0))
        self.integral = float(state.get('integral', self.integral))
        self.value = float(state.get('value', self.value))
        ema_cost = state.get('ema_cost')
        prev_ema = state.get('prev_ema')
        self.ema_cost = None if ema_cost is None else float(ema_cost)
        self.prev_ema = None if prev_ema is None else float(prev_ema)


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
    # Raw-scale breakdown of the safety cost, for strict CMDP split and diagnostics.
    hit_costs: torch.Tensor
    clearance_costs: torch.Tensor
    boundary_costs: torch.Tensor
    hard_costs: torch.Tensor
    soft_costs: torch.Tensor
    agent_obstacle_collisions: torch.Tensor
    agent_inter_uav_collisions: torch.Tensor
    agent_collisions: torch.Tensor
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
    soft_cost_advantages: Optional[torch.Tensor] = None
    advantages: Optional[torch.Tensor] = None
    returns: Optional[torch.Tensor] = None
    # Rewards stored in ``rewards`` are already divided by this factor; every reported
    # metric is converted back to raw reward units with it.
    reward_scale: float = 1.0
    # Global states for the centralised critic: [steps, batch, state_dim] plus s_T.
    states: Optional[torch.Tensor] = None
    next_state: Optional[torch.Tensor] = None
    # Hard directed communication graphs & log q_phi(g | tau) from rollout collection.
    graphs: Optional[torch.Tensor] = None
    old_log_probs_graph: Optional[torch.Tensor] = None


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
    _hard_costs: List[torch.Tensor] = field(default_factory=list)
    _soft_costs: List[torch.Tensor] = field(default_factory=list)
    _agent_obstacle_collisions: List[torch.Tensor] = field(default_factory=list)
    _agent_inter_uav_collisions: List[torch.Tensor] = field(default_factory=list)
    _agent_collisions: List[torch.Tensor] = field(default_factory=list)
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
    _graphs: List[torch.Tensor] = field(default_factory=list)
    _old_log_probs_graph: List[torch.Tensor] = field(default_factory=list)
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
        *,
        hard_cost: Optional[torch.Tensor] = None,
        soft_cost: Optional[torch.Tensor] = None,
        agent_obstacle_collision: Optional[torch.Tensor] = None,
        agent_inter_uav_collision: Optional[torch.Tensor] = None,
        agent_collision: Optional[torch.Tensor] = None,
        graph: Optional[torch.Tensor] = None,
        old_log_prob_graph: Optional[torch.Tensor] = None,
    ) -> None:
        self._observations.append(observation.detach().clone())
        self._actions.append(action.detach().clone())
        self._task_rewards.append(task_reward.detach().clone())
        self._safety_costs.append(safety_cost.detach().clone())
        self._hit_costs.append(hit_cost.detach().clone())
        self._clearance_costs.append(clearance_cost.detach().clone())
        self._boundary_costs.append(boundary_cost.detach().clone())
        self._hard_costs.append(
            (safety_cost if hard_cost is None else hard_cost).detach().clone()
        )
        self._soft_costs.append(
            (torch.zeros_like(safety_cost) if soft_cost is None else soft_cost).detach().clone()
        )
        obs_col = (
            torch.zeros_like(safety_cost, dtype=torch.bool)
            if agent_obstacle_collision is None
            else agent_obstacle_collision
        ).detach().clone().bool()
        uav_col = (
            torch.zeros_like(safety_cost, dtype=torch.bool)
            if agent_inter_uav_collision is None
            else agent_inter_uav_collision
        ).detach().clone().bool()
        all_col = (
            (obs_col | uav_col)
            if agent_collision is None
            else agent_collision.detach().clone().bool()
        )
        self._agent_obstacle_collisions.append(obs_col)
        self._agent_inter_uav_collisions.append(uav_col)
        self._agent_collisions.append(all_col)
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
        if graph is not None:
            self._graphs.append(graph.detach().clone())
        if old_log_prob_graph is not None:
            self._old_log_probs_graph.append(old_log_prob_graph.detach().clone())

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
        use_hard_cost_critic: bool = False,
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
        raw_hard_costs = torch.stack(self._hard_costs)
        raw_soft_costs = torch.stack(self._soft_costs)
        agent_obstacle_collisions = torch.stack(self._agent_obstacle_collisions)
        agent_inter_uav_collisions = torch.stack(self._agent_inter_uav_collisions)
        agent_collisions = torch.stack(self._agent_collisions)
        reward_scale = float(reward_scale)
        task_rewards = raw_task_rewards * reward_scale
        safety_costs = raw_safety_costs * reward_scale
        hard_costs = raw_hard_costs * reward_scale
        soft_costs = raw_soft_costs * reward_scale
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
        step_tasks = raw_task_rewards.mean(dim=-1)
        step_costs = raw_safety_costs.mean(dim=-1)
        done_steps = dones[..., 0].any(dim=-1).nonzero(as_tuple=False).flatten().tolist()
        prev = 0
        for timestep in done_steps:
            chunk_task = step_tasks[prev:timestep + 1].sum(dim=0)
            chunk_cost = step_costs[prev:timestep + 1].sum(dim=0)
            running_task = running_task + chunk_task
            running_cost = running_cost + chunk_cost
            running_returns = running_returns + chunk_task - chunk_cost
            running_lengths = running_lengths + (timestep - prev + 1)
            finished = dones[timestep, :, 0]
            completed_returns.append(running_returns[finished])
            completed_task_returns.append(running_task[finished])
            completed_safety_costs.append(running_cost[finished])
            completed_lengths.append(running_lengths[finished])
            running_returns = torch.where(finished, torch.zeros_like(running_returns), running_returns)
            running_task = torch.where(finished, torch.zeros_like(running_task), running_task)
            running_cost = torch.where(finished, torch.zeros_like(running_cost), running_cost)
            running_lengths = torch.where(finished, torch.zeros_like(running_lengths), running_lengths)
            prev = timestep + 1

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
        cost_target_signal = hard_costs if use_hard_cost_critic else safety_costs
        cost_advantages, cost_returns = compute_gae(
            cost_target_signal,
            values_cost,
            terminations,
            last_cost,
            gamma=gamma,
            gae_lambda=gae_lambda,
            truncations=truncations,
            bootstrap_values=boot_cost,
        )
        if use_hard_cost_critic:
            # Soft clearance/boundary guidance uses an unscaled discounted return minus batch
            # mean so it never gets multiplied by PID lambda_safe or biased at rollout ends.
            tail_scale = 1.0 / max(1.0 - gamma, 1e-4)
            _, soft_returns = compute_gae(
                soft_costs,
                torch.zeros_like(soft_costs),
                terminations,
                soft_costs[-1] * tail_scale,
                gamma=gamma,
                gae_lambda=1.0,
                truncations=truncations,
                bootstrap_values=soft_costs * tail_scale,
            )
            soft_cost_advantages = soft_returns - soft_returns.mean()
        else:
            soft_cost_advantages = torch.zeros_like(cost_advantages)
        return RolloutBatch(
            observations=observations,
            actions=actions,
            rewards=rewards,
            task_rewards=task_rewards,
            safety_costs=safety_costs,
            hit_costs=hit_costs,
            clearance_costs=clearance_costs,
            boundary_costs=boundary_costs,
            hard_costs=hard_costs,
            soft_costs=soft_costs,
            agent_obstacle_collisions=agent_obstacle_collisions,
            agent_inter_uav_collisions=agent_inter_uav_collisions,
            agent_collisions=agent_collisions,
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
            soft_cost_advantages=soft_cost_advantages.detach(),
            advantages=(task_advantages - cost_advantages).detach(),
            returns=(task_returns - cost_returns).detach(),
            reward_scale=reward_scale,
            states=torch.stack(self._states) if self._states else None,
            next_state=self._next_state,
            graphs=torch.stack(self._graphs) if self._graphs else None,
            old_log_probs_graph=(
                torch.stack(self._old_log_probs_graph) if self._old_log_probs_graph else None
            ),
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
        scheduler_weight_decay: float = 1e-4,
        graph_grad_mode: str = 'st',
        num_minibatches: int = 1,
        critic: Optional[CentralizedCritic] = None,
        critic_lr: Optional[float] = None,
        critic_task_hidden_dim: int = 256,
        critic_cost_hidden_dim: int = 128,
        critic_task_mlp_layers: int = 2,
        critic_mode: str = 'centralized',
        value_normalization: bool = True,
        safety_budget: Optional[float] = None,
        safety_pid_kp: float = 2.0,
        safety_pid_ki: float = 0.2,
        safety_pid_kd: float = 2.0,
        safety_pid_ema: float = 0.8,
        safety_lambda_init: float = 1.0,
        safety_lambda_min: float = 0.0,
        safety_lambda_max: float = 10.0,
        safety_warmup_iterations: int = 0,
        soft_cost_weight: float = 1.0,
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
        if scheduler_weight_decay < 0.0:
            raise ValueError('scheduler_weight_decay must be nonnegative.')
        if graph_grad_mode not in ('st', 'st_epoch0', 'ppo'):
            raise ValueError(
                f"graph_grad_mode must be 'st', 'st_epoch0', or 'ppo'; got {graph_grad_mode!r}."
            )
        if int(num_minibatches) <= 0:
            raise ValueError('num_minibatches must be positive.')
        self.scheduler_lr = None if scheduler_lr is None else float(scheduler_lr)
        self.scheduler_weight_decay = float(scheduler_weight_decay)
        self.graph_grad_mode = graph_grad_mode
        self.num_minibatches = int(num_minibatches)
        scheduler = getattr(policy, 'scheduler', None)
        if scheduler is not None and self.scheduler_lr is not None:
            scheduler_params = list(scheduler.parameters())
            scheduler_param_ids = {id(param) for param in scheduler_params}
            trunk_params = [param for param in policy.parameters() if id(param) not in scheduler_param_ids]
            param_groups = []
            if trunk_params:
                param_groups.append({'params': trunk_params, 'lr': learning_rate})
            if scheduler_params:
                param_groups.append(
                    {
                        'params': scheduler_params,
                        'lr': self.scheduler_lr,
                        'weight_decay': self.scheduler_weight_decay,
                    }
                )
            self.optimizer = _make_adam(param_groups)
        else:
            self.optimizer = _make_adam(policy.parameters(), lr=learning_rate)

        # --- CTDE critic -------------------------------------------------------------
        # The critic is a separate module with its own optimiser. Two consequences that
        # matter in practice: a critic gradient spike can no longer shrink the actor's step
        # through a shared clip, and the actor's parameters contain no value head at all, so
        # the deployed policy is genuinely decentralised.
        if critic_mode not in ('centralized', 'local'):
            raise ValueError(f"critic_mode must be 'centralized' or 'local'; got {critic_mode!r}.")
        self.critic_mode = critic_mode
        if critic is None:
            state_dim = getattr(env, 'state_dim', None)
            observation_dim = getattr(env, 'observation_dim', None)
            if state_dim is not None and observation_dim is not None:
                critic = CentralizedCritic(
                    int(state_dim),
                    int(observation_dim),
                    hidden_dim=critic_cost_hidden_dim,
                    task_hidden_dim=critic_task_hidden_dim,
                    task_mlp_layers=critic_task_mlp_layers,
                    local_task_critic=(self.critic_mode == 'local'),
                )
        if critic is not None:
            critic = critic.to(next(policy.parameters()).device)
        self.critic = critic
        self.value_normalization = bool(value_normalization)
        self.task_value_norm = ValueNorm(decay=0.99, min_std=1e-2)
        self.cost_value_norm = ValueNorm(decay=0.99, min_std=0.1)
        self.critic_optimizer = None
        if self.critic is not None:
            critic_optimizer_lr = learning_rate if critic_lr is None else float(critic_lr)
            self.critic_optimizer = _make_adam(
                self.critic.parameters(), lr=critic_optimizer_lr
            )
        if soft_cost_weight < 0.0:
            raise ValueError('soft_cost_weight must be nonnegative.')
        self.soft_cost_weight = float(soft_cost_weight)
        if float(safety_lambda_min) < 0.0:
            raise ValueError('safety_lambda_min must be nonnegative.')
        self.safety_pid: Optional[PIDLagrangian] = (
            PIDLagrangian(
                float(safety_budget),
                kp=safety_pid_kp,
                ki=safety_pid_ki,
                kd=safety_pid_kd,
                ema_alpha=safety_pid_ema,
                init_lambda=safety_lambda_init,
                lambda_min=safety_lambda_min,
                lambda_max=safety_lambda_max,
                warmup_iterations=safety_warmup_iterations,
            )
            if safety_budget is not None
            else None
        )
        seq_fn = getattr(self.policy, 'evaluate_actions_sequence', None)
        seq_params = inspect.signature(seq_fn).parameters if seq_fn is not None else {}
        self._actor_seq_accepts_expected_grad = 'need_expected_grad' in seq_params
        self._actor_seq_accepts_graph_opts = 'fixed_graph' in seq_params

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
        env_auto_reset = bool(getattr(getattr(self.env, 'env', None), 'auto_reset', False))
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
                    validate=False,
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
                hard_cost = torch.as_tensor(
                    info.get('agent_hard_cost', safety_cost),
                    device=observation.device,
                    dtype=observation.dtype,
                )
                soft_cost = torch.as_tensor(
                    info.get('agent_soft_cost', torch.zeros_like(reward)),
                    device=observation.device,
                    dtype=observation.dtype,
                )
                agent_obstacle_collision = torch.as_tensor(
                    info.get('agent_collision_obstacle', torch.zeros_like(reward, dtype=torch.bool)),
                    device=observation.device,
                    dtype=torch.bool,
                )
                agent_inter_uav_collision = torch.as_tensor(
                    info.get('agent_collision_inter_uav', torch.zeros_like(reward, dtype=torch.bool)),
                    device=observation.device,
                    dtype=torch.bool,
                )
                agent_collision = torch.as_tensor(
                    info.get('agent_collision', agent_obstacle_collision | agent_inter_uav_collision),
                    device=observation.device,
                    dtype=torch.bool,
                )
                net_reward = task_reward - safety_cost
                raw_episode_return = raw_episode_return + net_reward.mean(dim=-1)
                any_finished = ('done_indices' in info) if env_auto_reset else bool(finished.any())
                if any_finished:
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
                    hard_cost=hard_cost,
                    soft_cost=soft_cost,
                    agent_obstacle_collision=agent_obstacle_collision,
                    agent_inter_uav_collision=agent_inter_uav_collision,
                    agent_collision=agent_collision,
                    graph=getattr(output, 'graph', None),
                    old_log_prob_graph=getattr(output, 'log_prob_graph', None),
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
            use_hard_cost_critic=self.safety_pid is not None,
        )

    @staticmethod
    def _slice_envs(tensor: torch.Tensor, env_indices: Optional[torch.Tensor], dim: int) -> torch.Tensor:
        return tensor if env_indices is None else tensor.index_select(dim, env_indices)

    def _critic_values(
        self, rollout: RolloutBatch, env_indices: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        """Re-run the critic over the stored states: normalised values, [T, B, A, 2]."""

        if self.critic is None or rollout.states is None:
            return None
        states = self._slice_envs(rollout.states, env_indices, 1)
        observations = self._slice_envs(rollout.observations, env_indices, 1)
        dones = self._slice_envs(rollout.dones, env_indices, 1)
        if hasattr(self.critic, 'evaluate_sequence'):
            # One batched pass instead of ``steps`` per-timestep calls: the encoders are
            # time-invariant, only the GRUs need the loop.
            return self.critic.evaluate_sequence(
                states,
                observations,
                dones=dones,
            ).value
        steps, batch, agents = observations.shape[:3]
        critic_hidden = self.critic.initial_hidden(
            batch, agents,
            device=observations.device,
            dtype=observations.dtype,
        )
        previous_done = torch.zeros(
            batch, device=observations.device, dtype=torch.bool
        )
        values = []
        for timestep in range(steps):
            output = self.critic(
                states[timestep],
                observations[timestep],
                critic_hidden,
                reset_mask=previous_done,
            )
            values.append(output.value)
            critic_hidden = output.next_hidden
            previous_done = dones[timestep].any(dim=-1)
        return torch.stack(values)

    def _evaluate_actor(
        self,
        rollout: RolloutBatch,
        env_indices: Optional[torch.Tensor] = None,
        *,
        need_expected_grad: bool = True,
        fixed_graph: Optional[torch.Tensor] = None,
        graph_st_grad: bool = True,
        detach_graph_input: bool = False,
    ):
        observations = self._slice_envs(rollout.observations, env_indices, 1)
        actions = self._slice_envs(rollout.actions, env_indices, 1)
        initial_hidden = self._slice_envs(rollout.initial_hidden, env_indices, 0)
        dones = self._slice_envs(rollout.dones, env_indices, 1)
        gumbel_noise = self._slice_envs(rollout.gumbel_noise, env_indices, 1)
        mb_fixed_graph = (
            self._slice_envs(fixed_graph, env_indices, 1) if fixed_graph is not None else None
        )
        if hasattr(self.policy, 'evaluate_actions_sequence'):
            seq_kwargs = {'dones': dones, 'gumbel_noise': gumbel_noise}
            if self._actor_seq_accepts_expected_grad:
                seq_kwargs['need_expected_grad'] = need_expected_grad
            if self._actor_seq_accepts_graph_opts:
                seq_kwargs['fixed_graph'] = mb_fixed_graph
                seq_kwargs['graph_st_grad'] = graph_st_grad
                seq_kwargs['detach_graph_input'] = detach_graph_input
            output = self.policy.evaluate_actions_sequence(
                observations,
                actions,
                initial_hidden,
                **seq_kwargs,
            )
            return (
                output.log_prob_pan_zoom,
                output.log_prob_movement,
                output.entropy_pan_zoom,
                output.entropy_movement,
                output.graph_density,
                output.edge_prob_mean,
                getattr(output, 'log_prob_graph', None),
                getattr(output, 'entropy_graph', None),
            )
        hidden = initial_hidden
        previous_done = torch.zeros(
            observations.size(1), device=observations.device, dtype=torch.bool
        )
        log_probs_pan_zoom, log_probs_movement = [], []
        entropies_pan_zoom, entropies_movement, densities = [], [], []
        edge_probs, log_probs_graph, entropies_graph = [], [], []
        has_graph_lp = True
        for timestep in range(observations.size(0)):
            step_kwargs = {
                'reset_mask': previous_done,
                'gumbel_noise': gumbel_noise[timestep],
            }
            if mb_fixed_graph is not None:
                step_kwargs['fixed_graph'] = mb_fixed_graph[timestep]
                step_kwargs['graph_st_grad'] = graph_st_grad
                step_kwargs['detach_graph_input'] = detach_graph_input
            output = self.policy.evaluate_actions(
                observations[timestep],
                actions[timestep],
                hidden,
                **step_kwargs,
            )
            log_probs_pan_zoom.append(output.log_prob_pan_zoom)
            log_probs_movement.append(output.log_prob_movement)
            entropies_pan_zoom.append(output.entropy_pan_zoom)
            entropies_movement.append(output.entropy_movement)
            densities.append(output.graph_density)
            edge_probs.append(output.edge_prob_mean)
            lpg = getattr(output, 'log_prob_graph', None)
            eg = getattr(output, 'entropy_graph', None)
            if lpg is None or eg is None:
                has_graph_lp = False
            else:
                log_probs_graph.append(lpg)
                entropies_graph.append(eg)
            hidden = output.next_hidden
            previous_done = dones[timestep].any(dim=-1)
        return (
            torch.stack(log_probs_pan_zoom),
            torch.stack(log_probs_movement),
            torch.stack(entropies_pan_zoom),
            torch.stack(entropies_movement),
            torch.stack(densities),
            torch.stack(edge_probs),
            torch.stack(log_probs_graph) if has_graph_lp and log_probs_graph else None,
            torch.stack(entropies_graph) if has_graph_lp and entropies_graph else None,
        )

    def _evaluate_rollout(self, rollout: RolloutBatch):
        critic_values = self._critic_values(rollout)
        (
            log_probs_pan_zoom,
            log_probs_movement,
            entropies_pan_zoom,
            entropies_movement,
            densities,
            edge_probs,
            _log_probs_graph,
            _entropies_graph,
        ) = self._evaluate_actor(rollout)
        return (
            log_probs_pan_zoom,
            log_probs_movement,
            critic_values,
            entropies_pan_zoom,
            entropies_movement,
            densities,
            edge_probs,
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
        active_beta_cost = (
            self.safety_pid.value if self.safety_pid is not None else self.cost_advantage_weight
        )
        soft_cost_term = (
            self.soft_cost_weight * rollout.soft_cost_advantages
            if self.safety_pid is not None and rollout.soft_cost_advantages is not None
            else 0.0
        )
        adv_mov = self._normalize_advantage(
            rollout.task_advantages - active_beta_cost * rollout.cost_advantages - soft_cost_term
        )
        batch = rollout.observations.size(1)
        effective_minibatches = min(self.num_minibatches, batch)
        actor_stopped = False
        early_stopped = False
        last_actor_tensors: Dict[str, torch.Tensor] = {}
        last_comm_loss_tensor: Optional[torch.Tensor] = None
        last_critic_tensors: Dict[str, torch.Tensor] = {}
        scheduler = getattr(self.policy, 'scheduler', None)
        scheduler_disabled = bool(
            getattr(scheduler, 'freeze_full_graph', False)
            or getattr(scheduler, 'force_zero_graph', False)
        )
        need_expected_grad = self.comm_budget is not None and not scheduler_disabled
        agents = rollout.observations.size(2)
        active_graph_ppo = (
            self.graph_grad_mode == 'ppo'
            and not scheduler_disabled
            and rollout.graphs is not None
            and rollout.old_log_probs_graph is not None
            and agents > 1
        )
        graph_row_idx = None
        if active_graph_ppo and scheduler is not None:
            graph_row_idx, _, _, _ = scheduler._off_diagonal_indices(
                agents, rollout.observations.device
            )
        graph_stopped = False
        last_graph_tensors: Dict[str, torch.Tensor] = {}
        for ppo_epoch in range(self.ppo_epochs):
            if self.graph_grad_mode == 'st':
                eval_fixed_graph = None
                eval_graph_st_grad = True
                eval_detach_graph_input = False
            elif self.graph_grad_mode == 'st_epoch0':
                eval_fixed_graph = rollout.graphs
                eval_graph_st_grad = ppo_epoch == 0
                eval_detach_graph_input = False
            else:
                eval_fixed_graph = rollout.graphs
                eval_graph_st_grad = False
                eval_detach_graph_input = True
            if effective_minibatches == 1:
                chunks = (None,)
            else:
                perm = torch.randperm(batch, device=rollout.observations.device)
                chunks = torch.tensor_split(perm, effective_minibatches)
            epoch_kls: List[torch.Tensor] = []
            epoch_kls_cam: List[torch.Tensor] = []
            epoch_kls_mov: List[torch.Tensor] = []
            epoch_kls_graph: List[torch.Tensor] = []
            for env_idx in chunks:
                if not actor_stopped:
                    (
                        new_log_probs_cam,
                        new_log_probs_mov,
                        entropy_pan_zoom,
                        entropy_movement,
                        densities,
                        edge_probs,
                        new_log_probs_graph,
                        entropy_graph,
                    ) = self._evaluate_actor(
                        rollout,
                        env_idx,
                        need_expected_grad=need_expected_grad,
                        fixed_graph=eval_fixed_graph,
                        graph_st_grad=eval_graph_st_grad,
                        detach_graph_input=eval_detach_graph_input,
                    )

                    old_cam = self._slice_envs(rollout.old_log_probs_pan_zoom, env_idx, 1)
                    old_mov = self._slice_envs(rollout.old_log_probs_movement, env_idx, 1)
                    mb_adv_cam = self._slice_envs(adv_cam, env_idx, 1)
                    mb_adv_mov = self._slice_envs(adv_mov, env_idx, 1)

                    policy_loss_cam, approx_kl_cam, clip_fraction_cam = self._clipped_surrogate(
                        new_log_probs_cam, old_cam, mb_adv_cam
                    )
                    policy_loss_mov, approx_kl_mov, clip_fraction_mov = self._clipped_surrogate(
                        new_log_probs_mov, old_mov, mb_adv_mov
                    )
                    policy_loss = policy_loss_cam + policy_loss_mov
                    entropy_pan_zoom_mean = entropy_pan_zoom.mean()
                    entropy_movement_mean = entropy_movement.mean()
                    entropy_mean = entropy_pan_zoom_mean + entropy_movement_mean

                    expected_density = edge_probs.mean()
                    comm_loss = None
                    if need_expected_grad:
                        # lambda is a float, so this adds lambda * d relu(p_bar - rho) / d theta to
                        # the scheduler weights and nothing else (the probability path is detached
                        # from the shared encoder inside GraphScheduler). One-sided ReLU brakes
                        # immediately once p_bar <= comm_budget, preventing overshooting toward zero.
                        comm_loss = self.comm_lambda * F.relu(expected_density - self.comm_budget)

                    actor_loss = policy_loss - self.entropy_coef * entropy_mean
                    if comm_loss is not None:
                        actor_loss = actor_loss + comm_loss
                    if (
                        active_graph_ppo
                        and not graph_stopped
                        and new_log_probs_graph is not None
                        and graph_row_idx is not None
                    ):
                        old_graph = self._slice_envs(rollout.old_log_probs_graph, env_idx, 1)
                        mb_adv_graph = mb_adv_mov[:, :, graph_row_idx]
                        policy_loss_graph, approx_kl_graph, clip_fraction_graph = (
                            self._clipped_surrogate(new_log_probs_graph, old_graph, mb_adv_graph)
                        )
                        actor_loss = actor_loss + policy_loss_graph
                        epoch_kls_graph.append(approx_kl_graph.detach())
                        last_graph_tensors = {
                            'policy_loss_graph': policy_loss_graph.detach(),
                            'approx_kl_graph': approx_kl_graph.detach(),
                            'clip_fraction_graph': clip_fraction_graph.detach(),
                            'entropy_graph': (
                                entropy_graph.detach().mean()
                                if entropy_graph is not None
                                else policy_loss_graph.detach().new_zeros(())
                            ),
                        }
                    self.optimizer.zero_grad(set_to_none=True)
                    if actor_loss.requires_grad:
                        actor_loss.backward()
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            self.policy.parameters(), self.max_grad_norm
                        )
                        self.optimizer.step()
                    else:
                        grad_norm = actor_loss.new_zeros(())

                    approx_kl = approx_kl_cam + approx_kl_mov
                    epoch_kls.append(approx_kl.detach())
                    epoch_kls_cam.append(approx_kl_cam.detach())
                    epoch_kls_mov.append(approx_kl_mov.detach())
                    last_comm_loss_tensor = comm_loss.detach() if comm_loss is not None else None
                    last_actor_tensors = {
                        'policy_loss': policy_loss.detach(),
                        'policy_loss_cam': policy_loss_cam.detach(),
                        'policy_loss_mov': policy_loss_mov.detach(),
                        'entropy': entropy_mean.detach(),
                        'entropy_pan_zoom': entropy_pan_zoom_mean.detach(),
                        'entropy_movement': entropy_movement_mean.detach(),
                        'graph_density': densities.detach().mean(),
                        'approx_kl': approx_kl.detach(),
                        'approx_kl_cam': approx_kl_cam.detach(),
                        'approx_kl_mov': approx_kl_mov.detach(),
                        'clip_fraction': ((clip_fraction_cam + clip_fraction_mov) / 2.0).detach(),
                        'clip_fraction_cam': clip_fraction_cam.detach(),
                        'clip_fraction_mov': clip_fraction_mov.detach(),
                        'grad_norm': grad_norm.detach(),
                        'expected_density': expected_density.detach(),
                    }

                # Actor and critic backprop separately. With one shared optimiser a critic
                # gradient spike used to be clipped by the same global norm as the actor,
                # silently shrinking the policy step; now neither can touch the other.
                new_values = self._critic_values(rollout, env_idx)
                if self.critic is not None and new_values is not None:
                    old_vals = self._slice_envs(rollout.old_values, env_idx, 1)
                    mb_task_targets = self._slice_envs(task_targets, env_idx, 1)
                    mb_cost_targets = self._slice_envs(cost_targets, env_idx, 1)
                    value_loss_task = self._clipped_value_loss(
                        new_values[..., 0], old_vals[..., 0], mb_task_targets
                    )
                    value_loss_cost = self._clipped_value_loss(
                        new_values[..., 1], old_vals[..., 1], mb_cost_targets
                    )
                    value_loss = value_loss_task + value_loss_cost
                    self.critic_optimizer.zero_grad(set_to_none=True)
                    value_loss.backward()
                    critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.critic.parameters(), self.max_grad_norm
                    )
                    self.critic_optimizer.step()
                    last_critic_tensors = {
                        'value_loss': value_loss.detach(),
                        'value_loss_task': value_loss_task.detach(),
                        'value_loss_cost': value_loss_cost.detach(),
                        'critic_grad_norm': critic_grad_norm.detach(),
                    }

            if active_graph_ppo and not graph_stopped and epoch_kls_graph:
                epoch_kl_graph = torch.stack(epoch_kls_graph).mean()
                last_graph_tensors['approx_kl_graph'] = epoch_kl_graph
                if self.target_kl is not None and float(epoch_kl_graph) > self.target_kl:
                    graph_stopped = True
            if not actor_stopped and epoch_kls:
                epoch_kl = torch.stack(epoch_kls).mean()
                last_actor_tensors['approx_kl'] = epoch_kl
                last_actor_tensors['approx_kl_cam'] = torch.stack(epoch_kls_cam).mean()
                last_actor_tensors['approx_kl_mov'] = torch.stack(epoch_kls_mov).mean()
                if self.target_kl is not None and float(epoch_kl) > self.target_kl:
                    # Check KL once per full epoch (aligned with CleanRL) against the rollout's
                    # initial old_log_probs so every env contributes equally before stopping; only
                    # the actor halts, while the critic keeps fitting the remaining epochs.
                    actor_stopped = True
                    early_stopped = True

        last_actor_stats = {key: float(val) for key, val in last_actor_tensors.items()}
        last_actor_stats['comm_loss'] = (
            float(last_comm_loss_tensor) if last_comm_loss_tensor is not None else 0.0
        )
        if last_graph_tensors:
            for key, val in last_graph_tensors.items():
                last_actor_stats[key] = float(val)
        else:
            last_actor_stats['policy_loss_graph'] = 0.0
            last_actor_stats['approx_kl_graph'] = 0.0
            last_actor_stats['clip_fraction_graph'] = 0.0
            last_actor_stats['entropy_graph'] = 0.0
        if last_critic_tensors:
            last_critic_stats = {key: float(val) for key, val in last_critic_tensors.items()}
        else:
            last_critic_stats = {
                'value_loss': 0.0,
                'value_loss_task': 0.0,
                'value_loss_cost': 0.0,
                'critic_grad_norm': 0.0,
            }

        scale = float(rollout.reward_scale) if rollout.reward_scale else 1.0
        # value_coef no longer balances two competing gradients inside one optimiser:
        # the critic has its own optimiser now, so this only scales the reported loss.
        loss_scalar = (
            last_actor_stats['policy_loss']
            + self.value_coef * last_critic_stats['value_loss']
            - self.entropy_coef * last_actor_stats['entropy']
        )
        last_stats: Dict[str, float] = {
            'loss': loss_scalar,
            **last_actor_stats,
            **last_critic_stats,
            'task_value_std': float(self.task_value_norm.std),
            'cost_value_std': float(self.cost_value_norm.std),
            'explained_variance_task': explained_variance_task,
            'explained_variance_cost': explained_variance_cost,
            'value_coef': float(self.value_coef),
            'comm_lambda': float(self.comm_lambda),
            # Raw reward units, so the numbers stay comparable to the previous runs.
            'mean_task_reward': float(rollout.task_rewards.mean()) / scale,
            'mean_safety_cost': float(rollout.safety_costs.mean()) / scale,
            # Breakdown tensors are stored unscaled (raw units) in RolloutBatch.
            'mean_hit_cost': float(rollout.hit_costs.mean()),
            'mean_clearance_cost': float(rollout.clearance_costs.mean()),
            'mean_boundary_cost': float(rollout.boundary_costs.mean()),
            'mean_hard_cost': float(rollout.hard_costs.mean()) / scale,
            'mean_soft_cost': float(rollout.soft_costs.mean()) / scale,
            'agent_obstacle_step_rate': float(rollout.agent_obstacle_collisions.float().mean()),
            'agent_inter_uav_step_rate': float(rollout.agent_inter_uav_collisions.float().mean()),
            'agent_collision_step_rate': float(rollout.agent_collisions.float().mean()),
            'safety_lambda': float(active_beta_cost),
        }
        comm_alpha = getattr(self.policy, 'comm_alpha', None)
        if comm_alpha is not None:
            alpha_d = comm_alpha.detach()
            last_stats['comm_alpha_abs_mean'] = float(alpha_d.abs().mean().item())
            last_stats['comm_alpha_mean'] = float(alpha_d.mean().item())
        comm_mem_decay = getattr(self.policy, 'comm_mem_decay', None)
        if comm_mem_decay is not None:
            gamma_d = torch.sigmoid(comm_mem_decay.detach())
            last_stats['comm_mem_gamma_mean'] = float(gamma_d.mean().item())
        if self.safety_pid is not None:
            observed_collision_rate = last_stats['agent_collision_step_rate']
            safety_violation = observed_collision_rate - self.safety_pid.budget
            self.safety_pid.update(observed_collision_rate)
            last_stats['safety_budget'] = float(self.safety_pid.budget)
            last_stats['safety_violation'] = float(safety_violation)
            last_stats['safety_lambda'] = float(self.safety_pid.value)
            last_stats['safety_ema_cost'] = float(
                observed_obs_rate if self.safety_pid.ema_cost is None else self.safety_pid.ema_cost
            )
        if early_stopped:
            last_stats['early_stopped'] = 1.0
        if self.comm_budget is not None and not scheduler_disabled:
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
