from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn

from mate.algorithms.actions import discrete_camera_actions
from mate.algorithms.model import CommunicationPolicy

__all__ = ['PPOTrainer', 'RolloutBuffer', 'compute_gae']


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_values: torch.Tensor,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-environment, per-agent GAE advantages and returns."""

    if rewards.shape != values.shape or rewards.shape != dones.shape:
        raise ValueError('rewards, values, and dones must have the same shape.')
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(last_values)
    for timestep in reversed(range(rewards.size(0))):
        next_value = last_values if timestep == rewards.size(0) - 1 else values[timestep + 1]
        not_done = (~dones[timestep].bool()).to(rewards.dtype)
        delta = rewards[timestep] + gamma * next_value * not_done - values[timestep]
        gae = delta + gamma * gae_lambda * not_done * gae
        advantages[timestep] = gae
    return advantages, advantages + values


@dataclass
class RolloutBatch:
    observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    old_log_probs: torch.Tensor
    old_values: torch.Tensor
    gumbel_noise: torch.Tensor
    initial_hidden: torch.Tensor
    next_observation: torch.Tensor
    last_values: torch.Tensor
    graph_density: torch.Tensor
    collisions: torch.Tensor
    obstacle_collisions: torch.Tensor
    inter_uav_collisions: torch.Tensor
    boundary_collisions: torch.Tensor
    collision_counts: torch.Tensor
    collision_steps: torch.Tensor
    coverage_rates: torch.Tensor
    success_rates: torch.Tensor
    tracking_tasks_attempted: torch.Tensor
    tracking_tasks_succeeded: torch.Tensor
    uav_visible_target_counts: torch.Tensor
    uav_visible_pending_task_target_counts: torch.Tensor
    uav_unique_visible_target_counts: torch.Tensor
    uav_newly_visible_target_counts: torch.Tensor
    team_newly_visible_target_counts: torch.Tensor
    completed_episode_returns: torch.Tensor
    completed_episode_lengths: torch.Tensor
    advantages: Optional[torch.Tensor] = None
    returns: Optional[torch.Tensor] = None


@dataclass
class RolloutBuffer:
    initial_hidden: torch.Tensor
    _observations: List[torch.Tensor] = field(default_factory=list)
    _actions: List[torch.Tensor] = field(default_factory=list)
    _rewards: List[torch.Tensor] = field(default_factory=list)
    _dones: List[torch.Tensor] = field(default_factory=list)
    _old_log_probs: List[torch.Tensor] = field(default_factory=list)
    _old_values: List[torch.Tensor] = field(default_factory=list)
    _gumbel_noise: List[torch.Tensor] = field(default_factory=list)
    _graph_density: List[torch.Tensor] = field(default_factory=list)
    _collisions: List[torch.Tensor] = field(default_factory=list)
    _obstacle_collisions: List[torch.Tensor] = field(default_factory=list)
    _inter_uav_collisions: List[torch.Tensor] = field(default_factory=list)
    _boundary_collisions: List[torch.Tensor] = field(default_factory=list)
    _collision_counts: List[torch.Tensor] = field(default_factory=list)
    _collision_steps: List[torch.Tensor] = field(default_factory=list)
    _coverage_rates: List[torch.Tensor] = field(default_factory=list)
    _success_rates: List[torch.Tensor] = field(default_factory=list)
    _tracking_tasks_attempted: List[torch.Tensor] = field(default_factory=list)
    _tracking_tasks_succeeded: List[torch.Tensor] = field(default_factory=list)
    _uav_visible_target_counts: List[torch.Tensor] = field(default_factory=list)
    _uav_visible_pending_task_target_counts: List[torch.Tensor] = field(default_factory=list)
    _uav_unique_visible_target_counts: List[torch.Tensor] = field(default_factory=list)
    _uav_newly_visible_target_counts: List[torch.Tensor] = field(default_factory=list)
    _team_newly_visible_target_counts: List[torch.Tensor] = field(default_factory=list)
    _next_observation: Optional[torch.Tensor] = None
    _last_values: Optional[torch.Tensor] = None

    def add(
        self,
        observation: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        old_log_prob: torch.Tensor,
        old_value: torch.Tensor,
        gumbel_noise: torch.Tensor,
        graph_density: torch.Tensor,
        collision: torch.Tensor,
        obstacle_collision: torch.Tensor,
        inter_uav_collision: torch.Tensor,
        boundary_collision: torch.Tensor,
        collision_count: torch.Tensor,
        collision_step: torch.Tensor,
        coverage_rate: torch.Tensor,
        success_rate: torch.Tensor,
        tracking_tasks_attempted: torch.Tensor,
        tracking_tasks_succeeded: torch.Tensor,
        uav_visible_target_count: torch.Tensor,
        uav_visible_pending_task_target_count: torch.Tensor,
        uav_unique_visible_target_count: torch.Tensor,
        uav_newly_visible_target_count: torch.Tensor,
        team_newly_visible_target_count: torch.Tensor,
    ) -> None:
        self._observations.append(observation.detach().clone())
        self._actions.append(action.detach().clone())
        self._rewards.append(reward.detach().clone())
        self._dones.append(done.detach().clone().bool())
        self._old_log_probs.append(old_log_prob.detach().clone())
        self._old_values.append(old_value.detach().clone())
        self._gumbel_noise.append(gumbel_noise.detach().clone())
        self._graph_density.append(graph_density.detach().clone())
        self._collisions.append(collision.detach().clone().bool())
        self._obstacle_collisions.append(obstacle_collision.detach().clone().bool())
        self._inter_uav_collisions.append(inter_uav_collision.detach().clone().bool())
        self._boundary_collisions.append(boundary_collision.detach().clone().bool())
        self._collision_counts.append(collision_count.detach().clone().to(torch.int64))
        self._collision_steps.append(collision_step.detach().clone().to(torch.int64))
        self._coverage_rates.append(coverage_rate.detach().clone())
        self._success_rates.append(success_rate.detach().clone())
        self._tracking_tasks_attempted.append(tracking_tasks_attempted.detach().clone().to(torch.int64))
        self._tracking_tasks_succeeded.append(tracking_tasks_succeeded.detach().clone().to(torch.int64))
        self._uav_visible_target_counts.append(uav_visible_target_count.detach().clone())
        self._uav_visible_pending_task_target_counts.append(
            uav_visible_pending_task_target_count.detach().clone()
        )
        self._uav_unique_visible_target_counts.append(
            uav_unique_visible_target_count.detach().clone()
        )
        self._uav_newly_visible_target_counts.append(
            uav_newly_visible_target_count.detach().clone()
        )
        self._team_newly_visible_target_counts.append(
            team_newly_visible_target_count.detach().clone()
        )

    def finish(self, next_observation: torch.Tensor, last_values: torch.Tensor) -> None:
        self._next_observation = next_observation.detach().clone()
        self._last_values = last_values.detach().clone()

    def as_batch(self, gamma: float, gae_lambda: float) -> RolloutBatch:
        if not self._observations or self._next_observation is None or self._last_values is None:
            raise RuntimeError('The rollout must contain transitions and be finished first.')
        observations = torch.stack(self._observations)
        actions = torch.stack(self._actions)
        rewards = torch.stack(self._rewards)
        dones = torch.stack(self._dones)
        old_log_probs = torch.stack(self._old_log_probs)
        old_values = torch.stack(self._old_values)
        gumbel_noise = torch.stack(self._gumbel_noise)
        graph_density = torch.stack(self._graph_density)
        collisions = torch.stack(self._collisions)
        obstacle_collisions = torch.stack(self._obstacle_collisions)
        inter_uav_collisions = torch.stack(self._inter_uav_collisions)
        boundary_collisions = torch.stack(self._boundary_collisions)
        collision_counts = torch.stack(self._collision_counts)
        collision_steps = torch.stack(self._collision_steps)
        coverage_rates = torch.stack(self._coverage_rates)
        success_rates = torch.stack(self._success_rates)
        tracking_tasks_attempted = torch.stack(self._tracking_tasks_attempted)
        tracking_tasks_succeeded = torch.stack(self._tracking_tasks_succeeded)
        uav_visible_target_counts = torch.stack(self._uav_visible_target_counts)
        uav_visible_pending_task_target_counts = torch.stack(
            self._uav_visible_pending_task_target_counts
        )
        uav_unique_visible_target_counts = torch.stack(
            self._uav_unique_visible_target_counts
        )
        uav_newly_visible_target_counts = torch.stack(
            self._uav_newly_visible_target_counts
        )
        team_newly_visible_target_counts = torch.stack(
            self._team_newly_visible_target_counts
        )

        completed_returns: List[torch.Tensor] = []
        completed_lengths: List[torch.Tensor] = []
        running_returns = torch.zeros_like(rewards[0, :, 0])
        running_lengths = torch.zeros_like(running_returns, dtype=torch.int64)
        for timestep in range(rewards.size(0)):
            running_returns = running_returns + rewards[timestep, :, 0]
            running_lengths = running_lengths + 1
            finished = dones[timestep, :, 0]
            if bool(finished.any()):
                completed_returns.append(running_returns[finished])
                completed_lengths.append(running_lengths[finished])
                running_returns = torch.where(finished, torch.zeros_like(running_returns), running_returns)
                running_lengths = torch.where(finished, torch.zeros_like(running_lengths), running_lengths)
        completed_episode_returns = (
            torch.cat(completed_returns) if completed_returns else rewards.new_empty((0,))
        )
        completed_episode_lengths = (
            torch.cat(completed_lengths) if completed_lengths else torch.empty(
                0, device=rewards.device, dtype=torch.int64
            )
        )
        advantages, returns = compute_gae(
            rewards,
            old_values,
            dones,
            self._last_values,
            gamma=gamma,
            gae_lambda=gae_lambda,
        )
        return RolloutBatch(
            observations=observations,
            actions=actions,
            rewards=rewards,
            dones=dones,
            old_log_probs=old_log_probs,
            old_values=old_values,
            gumbel_noise=gumbel_noise,
            initial_hidden=self.initial_hidden.detach().clone(),
            next_observation=self._next_observation,
            last_values=self._last_values,
            graph_density=graph_density,
            collisions=collisions,
            obstacle_collisions=obstacle_collisions,
            inter_uav_collisions=inter_uav_collisions,
            boundary_collisions=boundary_collisions,
            collision_counts=collision_counts,
            collision_steps=collision_steps,
            coverage_rates=coverage_rates,
            success_rates=success_rates,
            tracking_tasks_attempted=tracking_tasks_attempted,
            tracking_tasks_succeeded=tracking_tasks_succeeded,
            uav_visible_target_counts=uav_visible_target_counts,
            uav_visible_pending_task_target_counts=uav_visible_pending_task_target_counts,
            uav_unique_visible_target_counts=uav_unique_visible_target_counts,
            uav_newly_visible_target_counts=uav_newly_visible_target_counts,
            team_newly_visible_target_counts=team_newly_visible_target_counts,
            completed_episode_returns=completed_episode_returns,
            completed_episode_lengths=completed_episode_lengths,
            advantages=advantages.detach(),
            returns=returns.detach(),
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
        detach_gap: Optional[int] = None,
        zero_movement_penalty: float = 0.0,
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
        self.detach_gap = None if detach_gap is None else int(detach_gap)
        self.zero_movement_penalty = float(zero_movement_penalty)
        if self.zero_movement_penalty < 0.0:
            raise ValueError('zero_movement_penalty must be non-negative.')
        if self.ppo_epochs <= 0:
            raise ValueError('ppo_epochs must be positive.')
        if self.detach_gap is not None and self.detach_gap <= 0:
            raise ValueError('detach_gap must be positive or None.')
        if rotation_step is None:
            rotation_step = float(env.env.config.camera_rotation_step)
        if zooming_step is None:
            zooming_step = float(env.env.config.camera_zooming_step)
        if camera_step_size is None:
            camera_step_size = float(env.env.config.camera_step_size)
        self.rotation_step = rotation_step
        self.zooming_step = zooming_step
        self.camera_step_size = camera_step_size
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)

    def collect_rollout(self, steps: int) -> RolloutBatch:
        if steps <= 0:
            raise ValueError('steps must be positive.')
        self.policy.eval()
        observation = self.env.reset()
        batch, agents = observation.shape[:2]
        hidden = self.policy.initial_hidden(batch, agents, device=observation.device, dtype=observation.dtype)
        previous_done = torch.zeros(batch, device=observation.device, dtype=torch.bool)
        buffer = RolloutBuffer(initial_hidden=hidden)
        env_reward_sum = torch.zeros((), device=observation.device, dtype=observation.dtype)
        movement_penalty_sum = torch.zeros_like(env_reward_sum)
        stationary_action_count = torch.zeros_like(env_reward_sum)
        commanded_translation_norm_sum = torch.zeros_like(env_reward_sum)
        action_sample_count = 0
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
                env_reward_sum += reward.sum()
                stationary = output.action[..., 1] == 12
                stationary_action_count += stationary.sum().to(observation.dtype)
                commanded_translation_norm_sum += torch.linalg.vector_norm(
                    camera_action[..., 2:4], dim=-1
                ).sum()
                action_sample_count += stationary.numel()
                penalty = torch.zeros_like(reward)
                if self.zero_movement_penalty:
                    penalty = self.zero_movement_penalty * stationary.to(reward.dtype)
                    reward = reward - penalty
                    movement_penalty_sum += penalty.sum()
                done_batch = done.bool()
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
                boundary_collision = torch.as_tensor(
                    info.get('collision_boundary', torch.zeros_like(collision)),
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
                coverage_rate = torch.as_tensor(
                    info.get('coverage_rate', torch.zeros(batch, device=observation.device)),
                    device=observation.device,
                    dtype=observation.dtype,
                )
                success_rate = torch.as_tensor(
                    info.get('success_rate', torch.zeros(batch, device=observation.device)),
                    device=observation.device,
                    dtype=observation.dtype,
                )
                tracking_tasks_attempted = torch.as_tensor(
                    info.get('tracking_tasks_attempted', torch.zeros(batch, device=observation.device)),
                    device=observation.device,
                    dtype=torch.int64,
                )
                tracking_tasks_succeeded = torch.as_tensor(
                    info.get('tracking_tasks_succeeded', torch.zeros(batch, device=observation.device)),
                    device=observation.device,
                    dtype=torch.int64,
                )
                uav_visible_target_count = torch.as_tensor(
                    info['uav_visible_target_count'],
                    device=observation.device,
                    dtype=observation.dtype,
                )
                uav_visible_pending_task_target_count = torch.as_tensor(
                    info['uav_visible_pending_task_target_count'],
                    device=observation.device,
                    dtype=observation.dtype,
                )
                uav_unique_visible_target_count = torch.as_tensor(
                    info['uav_unique_visible_target_count'],
                    device=observation.device,
                    dtype=observation.dtype,
                )
                uav_newly_visible_target_count = torch.as_tensor(
                    info['uav_newly_visible_target_count'],
                    device=observation.device,
                    dtype=observation.dtype,
                )
                team_newly_visible_target_count = torch.as_tensor(
                    info['team_newly_visible_target_count'],
                    device=observation.device,
                    dtype=observation.dtype,
                )
                buffer.add(
                    observation,
                    output.action,
                    reward,
                    done_batch,
                    output.log_prob,
                    output.value.squeeze(-1),
                    output.gumbel_noise,
                    output.graph_density,
                    collision,
                    obstacle_collision,
                    inter_uav_collision,
                    boundary_collision,
                    collision_count,
                    collision_step,
                    coverage_rate,
                    success_rate,
                    tracking_tasks_attempted,
                    tracking_tasks_succeeded,
                    uav_visible_target_count,
                    uav_visible_pending_task_target_count,
                    uav_unique_visible_target_count,
                    uav_newly_visible_target_count,
                    team_newly_visible_target_count,
                )
                observation = next_observation
                hidden = output.next_hidden
                previous_done = done_batch.any(dim=-1)

            bootstrap = self.policy(
                observation,
                hidden,
                reset_mask=previous_done,
                deterministic=False,
            )
            buffer.finish(observation, bootstrap.value.squeeze(-1))
        self.last_rollout_diagnostics = {
            'raw_env_reward_mean': float(env_reward_sum / max(action_sample_count, 1)),
            'movement_penalty_mean': float(movement_penalty_sum / max(action_sample_count, 1)),
            'stationary_action_rate': float(stationary_action_count / max(action_sample_count, 1)),
            'commanded_translation_norm_mean': float(
                commanded_translation_norm_sum / max(action_sample_count, 1)
            ),
        }
        return buffer.as_batch(self.gamma, self.gae_lambda)

    def _evaluate_rollout(self, rollout: RolloutBatch):
        hidden = rollout.initial_hidden
        previous_done = torch.zeros(
            rollout.observations.size(1), device=rollout.observations.device, dtype=torch.bool
        )
        log_probs, values = [], []
        entropies_pan_zoom, entropies_movement, densities = [], [], []
        for timestep in range(rollout.observations.size(0)):
            output = self.policy.evaluate_actions(
                rollout.observations[timestep],
                rollout.actions[timestep],
                hidden,
                reset_mask=previous_done,
                gumbel_noise=rollout.gumbel_noise[timestep],
            )
            log_probs.append(output.log_prob)
            values.append(output.value.squeeze(-1))
            entropies_pan_zoom.append(output.entropy_pan_zoom)
            entropies_movement.append(output.entropy_movement)
            densities.append(output.graph_density)
            hidden = output.next_hidden
            if self.detach_gap is not None and (timestep + 1) % self.detach_gap == 0:
                hidden = hidden.detach()
            previous_done = rollout.dones[timestep].any(dim=-1)
        return (
            torch.stack(log_probs),
            torch.stack(values),
            torch.stack(entropies_pan_zoom),
            torch.stack(entropies_movement),
            torch.stack(densities),
        )

    def update(self, rollout: RolloutBatch) -> Dict[str, float]:
        if rollout.advantages is None or rollout.returns is None:
            raise RuntimeError('Rollout advantages and returns have not been computed.')
        self.policy.train()
        advantages = rollout.advantages
        valid = torch.isfinite(advantages)
        mean = advantages[valid].mean()
        std = advantages[valid].std(unbiased=False).clamp_min(1e-8)
        advantages = ((advantages - mean) / std).detach()
        last_stats: Dict[str, float] = {}
        for _ in range(self.ppo_epochs):
            (
                new_log_probs,
                new_values,
                entropy_pan_zoom,
                entropy_movement,
                densities,
            ) = self._evaluate_rollout(rollout)
            ratio = torch.exp(new_log_probs - rollout.old_log_probs)
            unclipped = ratio * advantages
            clipped = ratio.clamp(1.0 - self.clip_range, 1.0 + self.clip_range) * advantages
            policy_loss = -torch.minimum(unclipped, clipped).mean()

            old_values = rollout.old_values
            clipped_values = old_values + (new_values - old_values).clamp(
                -self.clip_range, self.clip_range
            )
            value_loss = 0.5 * torch.maximum(
                (new_values - rollout.returns).pow(2),
                (clipped_values - rollout.returns).pow(2),
            ).mean()
            entropy_pan_zoom_mean = entropy_pan_zoom.mean()
            entropy_movement_mean = entropy_movement.mean()
            entropy_mean = entropy_pan_zoom_mean + entropy_movement_mean
            loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_mean

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            module_grad_norms = {
                name: self._module_grad_norm(module)
                for name, module in (
                    ('observation_encoder', self.policy.observation_encoder),
                    ('gru', self.policy.gru),
                    ('gat', self.policy.gat),
                    ('scheduler', self.policy.scheduler),
                    ('message_aggregator', self.policy.message_aggregator),
                    ('pan_zoom_head', self.policy.policy_head),
                    ('movement_head', self.policy.movement_head),
                    ('value_head', self.policy.value_head),
                )
            }
            grad_norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
            last_stats = {
                'loss': float(loss.detach()),
                'policy_loss': float(policy_loss.detach()),
                'value_loss': float(value_loss.detach()),
                'entropy': float(entropy_mean.detach()),
                'entropy_pan_zoom': float(entropy_pan_zoom_mean.detach()),
                'entropy_movement': float(entropy_movement_mean.detach()),
                'graph_density': float(densities.detach().mean()),
                'approx_kl': float((rollout.old_log_probs - new_log_probs).mean().detach()),
                'clip_fraction': float((torch.abs(ratio - 1.0) > self.clip_range).float().mean().detach()),
                'grad_norm': float(grad_norm.detach()),
                **{
                    f'grad_norm_{name}': float(value.detach())
                    for name, value in module_grad_norms.items()
                },
            }
        completed_mask = rollout.dones[..., 0]
        completed_episodes = int(completed_mask.sum().item())
        collision_episodes = rollout.collisions.sum()
        collision_steps = rollout.collision_steps[rollout.collisions]
        completed_coverage = rollout.coverage_rates[completed_mask]
        completed_success = rollout.success_rates[completed_mask]
        completed_tasks_attempted = rollout.tracking_tasks_attempted[completed_mask]
        completed_tasks_succeeded = rollout.tracking_tasks_succeeded[completed_mask]
        last_stats.update(
            {
                'value_explained_variance': float(
                    1.0
                    - (rollout.returns - rollout.old_values).var(unbiased=False)
                    / rollout.returns.var(unbiased=False).clamp_min(1e-8)
                ),
                'value_prediction_rmse': float(
                    torch.sqrt((rollout.returns - rollout.old_values).pow(2).mean())
                ),
                'value_prediction_mean': float(rollout.old_values.mean()),
                'value_target_mean': float(rollout.returns.mean()),
                'return_std': float(rollout.returns.std(unbiased=False)),
                'advantage_mean': float(rollout.advantages.mean()),
                'advantage_std': float(rollout.advantages.std(unbiased=False)),
                'completed_episodes': float(completed_episodes),
                'collision_episode_rate': (
                    float(collision_episodes) / completed_episodes if completed_episodes else 0.0
                ),
                'collision_count': float(rollout.collision_counts.sum()),
                'obstacle_collision_episodes': float(rollout.obstacle_collisions.sum()),
                'inter_uav_collision_episodes': float(rollout.inter_uav_collisions.sum()),
                'boundary_collision_episodes': float(rollout.boundary_collisions.sum()),
                'mean_first_collision_step': (
                    float(collision_steps.float().mean()) if collision_steps.numel() else -1.0
                ),
                'completed_episode_coverage_rate': (
                    float(completed_coverage.mean()) if completed_coverage.numel() else 0.0
                ),
                'completed_episode_success_rate': (
                    float(completed_success.mean()) if completed_success.numel() else 0.0
                ),
                'completed_episode_tracking_tasks_attempted': (
                    float(completed_tasks_attempted.float().mean())
                    if completed_tasks_attempted.numel() else 0.0
                ),
                'completed_episode_tracking_tasks_succeeded': (
                    float(completed_tasks_succeeded.float().mean())
                    if completed_tasks_succeeded.numel() else 0.0
                ),
                'completed_episode_return': (
                    float(rollout.completed_episode_returns.mean())
                    if rollout.completed_episode_returns.numel() else 0.0
                ),
                'completed_episode_length': (
                    float(rollout.completed_episode_lengths.float().mean())
                    if rollout.completed_episode_lengths.numel() else 0.0
                ),
            }
        )
        last_stats['mean_reward'] = float(rollout.rewards.mean())
        last_stats['mean_return'] = float(rollout.returns.mean())
        movement_actions = rollout.actions[..., 1].reshape(-1)
        pan_zoom_actions = rollout.actions[..., 0].reshape(-1)
        movement_counts = torch.bincount(movement_actions, minlength=25)
        pan_zoom_counts = torch.bincount(pan_zoom_actions, minlength=25)
        action_count = max(movement_actions.numel(), 1)
        last_stats['rollout_zero_movement_action_rate'] = float(movement_counts[12] / action_count)
        last_stats['rollout_movement_active_rate'] = float(1.0 - movement_counts[12] / action_count)
        last_stats['rollout_movement_mode_share'] = float(movement_counts.max() / action_count)
        last_stats['rollout_pan_zoom_mode_share'] = float(pan_zoom_counts.max() / action_count)
        for action_index in range(25):
            last_stats[f'rollout_movement_action_{action_index:02d}_rate'] = float(
                movement_counts[action_index] / action_count
            )
            last_stats[f'rollout_pan_zoom_action_{action_index:02d}_rate'] = float(
                pan_zoom_counts[action_index] / action_count
            )
        last_stats.update(getattr(self, 'last_rollout_diagnostics', {}))
        num_targets = float(self.env.env.num_targets)
        for camera in range(rollout.uav_visible_target_counts.size(-1)):
            visible = rollout.uav_visible_target_counts[..., camera].mean()
            visible_pending = rollout.uav_visible_pending_task_target_counts[..., camera].mean()
            unique = rollout.uav_unique_visible_target_counts[..., camera].mean()
            novel = rollout.uav_newly_visible_target_counts[..., camera].mean()
            last_stats[f'uav_{camera}_mean_visible_target_count'] = float(visible)
            last_stats[f'uav_{camera}_mean_visible_target_rate'] = float(visible / num_targets)
            last_stats[f'uav_{camera}_mean_visible_pending_task_target_count'] = float(
                visible_pending
            )
            last_stats[f'uav_{camera}_mean_unique_visible_target_count'] = float(unique)
            last_stats[f'uav_{camera}_mean_unique_visible_target_rate'] = float(unique / num_targets)
            last_stats[f'uav_{camera}_mean_newly_visible_target_count_per_step'] = float(novel)
        team_novel = rollout.team_newly_visible_target_counts.float().mean()
        last_stats['team_mean_newly_visible_target_count_per_step'] = float(team_novel)
        last_stats['team_mean_newly_visible_target_rate_per_step'] = float(team_novel / num_targets)
        return last_stats

    @staticmethod
    def _module_grad_norm(module: nn.Module) -> torch.Tensor:
        norms = [
            parameter.grad.detach().norm(2)
            for parameter in module.parameters()
            if parameter.grad is not None
        ]
        if not norms:
            return torch.tensor(0.0)
        return torch.linalg.vector_norm(torch.stack(norms), ord=2)

    def train_iteration(self, steps: int) -> Dict[str, float]:
        return self.update(self.collect_rollout(steps))
