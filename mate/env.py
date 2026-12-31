from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

import torch

from mate import constants as consts
from mate.config import MateConfig, load_config
from mate.geometry import (
    camera_visibility,
    clip_norm,
    normalize_angle,
    obstruct_steps,
    polar2cartesian_deg,
)
from mate.placement import init_cargoes, place_entities

__all__ = ['TorchMultiAgentTracking']

Actions = Tuple[torch.Tensor, torch.Tensor]
StepResult = Tuple[
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor],
    torch.Tensor,
    Dict[str, Any],
]

ABNORMAL_DELIVERY_PENALTY = -10.0
TASK_COMPLETION_BONUS = 3.0
TRACKING_BASE_REWARD = 1.0
TRACKING_PROGRESS_REWARD = 0.0
PBRS_REWARD = False
PBRS_BONUS = 40.0
PBRS_ALPHA = 0.5
PBRS_GAMMA = 0.99
PBRS_BLEND = 1.0
TASK_LOCAL_WEIGHT = 0.0
HIDE_OBS_PROGRESS = False
# Per-agent safety costs (never averaged across the team before the policy sees them).
# Collisions no longer terminate the episode, so the *event* pulse has to be small
# relative to the per-step task reward (~2 per step for 4 cameras); otherwise
# "crash early to stop the bleeding" becomes optimal. A UAV that stays in contact keeps
# paying a much cheaper stick cost, so parking against an obstacle is not free but is also
# not the cheapest way to end the episode.
COLLISION_HIT_COST = 0.5
COLLISION_STICK_COST = 0.05
# Boundary potential: the terrain edge at +-(TERRAIN_SIZE - radius) used to be free to park
# against. A bounded C^1 well mirroring the obstacle clearance term makes hugging the wall
# costly too, while still leaving the approach lanes near the warehouses (|x| <= 850) free.
BOUNDARY_CLEARANCE_WEIGHT = 0.15
BOUNDARY_SAFE_MARGIN = 60.0
# Bounded C^1 clearance potential: zero at d >= CLEARANCE_SAFE_MARGIN, saturating exactly
# at CLEARANCE_COST_WEIGHT on the surface. A quadratic well has no cliff, so it cannot
# trade a huge one-step saving for a slightly smaller distance.
CLEARANCE_COST_WEIGHT = 0.15
CLEARANCE_SAFE_MARGIN = 40.0
# Crossing the terrain boundary is clamped geometrically; it only costs the overflow
# fraction of the attempted move, never a termination.
BOUNDARY_OVERFLOW_COST = 0.1
# Backwards-compatible aliases for external references to the old scalar penalties.
COLLISION_STEP_PENALTY = COLLISION_HIT_COST
BOUNDARY_STEP_PENALTY = BOUNDARY_OVERFLOW_COST
TRACKING_DECAY_COEF = 0.2


def _nonnegative(value: Any, name: str) -> float:
    value = float(value)
    if value < 0.0 or not value == value:
        raise ValueError(f'{name} must be a nonnegative finite float; got {value!r}.')
    return value


def _unit_interval(value: Any, name: str) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0 or not value == value:
        raise ValueError(f'{name} must be a finite float in [0, 1]; got {value!r}.')
    return value



class TorchMultiAgentTracking:


    def __init__(
        self,
        config: Union[MateConfig, Dict[str, Any], str, None] = None,
        num_envs: int = 1,
        device: Union[str, torch.device] = 'cuda' if torch.cuda.is_available() else 'cpu',
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
        auto_reset: bool = True,
        collision_hit_cost: Optional[float] = None,
        collision_stick_cost: Optional[float] = None,
        clearance_cost_weight: Optional[float] = None,
        clearance_safe_margin: Optional[float] = None,
        boundary_overflow_cost: Optional[float] = None,
        boundary_clearance_weight: Optional[float] = None,
        boundary_safe_margin: Optional[float] = None,
        task_completion_bonus: Optional[float] = None,
        tracking_base_reward: Optional[float] = None,
        tracking_progress_reward: Optional[float] = None,
        pbrs_reward: Optional[bool] = None,
        pbrs_bonus: Optional[float] = None,
        pbrs_alpha: Optional[float] = None,
        pbrs_gamma: Optional[float] = None,
        pbrs_blend: Optional[float] = None,
        task_local_weight: Optional[float] = None,
        hide_obs_progress: Optional[bool] = None,
        compute_target_obs: bool = True,
        **kwargs,
    ) -> None:
        self.config = config if isinstance(config, MateConfig) else load_config(config, **kwargs)
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.dtype = dtype
        self.auto_reset = auto_reset
        self.compute_target_obs = bool(compute_target_obs)

        # Safety-cost weights live on the environment, not in the YAML schema: they are
        # training-signal knobs, and they must be identical for the training env and every
        # evaluation / replay env, so they are threaded through explicitly.
        self.collision_hit_cost = _nonnegative(
            COLLISION_HIT_COST if collision_hit_cost is None else collision_hit_cost,
            'collision_hit_cost',
        )
        self.collision_stick_cost = _nonnegative(
            COLLISION_STICK_COST if collision_stick_cost is None else collision_stick_cost,
            'collision_stick_cost',
        )
        self.clearance_cost_weight = _nonnegative(
            CLEARANCE_COST_WEIGHT if clearance_cost_weight is None else clearance_cost_weight,
            'clearance_cost_weight',
        )
        self.clearance_safe_margin = _nonnegative(
            CLEARANCE_SAFE_MARGIN if clearance_safe_margin is None else clearance_safe_margin,
            'clearance_safe_margin',
        )
        self.boundary_overflow_cost = _nonnegative(
            BOUNDARY_OVERFLOW_COST if boundary_overflow_cost is None else boundary_overflow_cost,
            'boundary_overflow_cost',
        )
        self.boundary_clearance_weight = _nonnegative(
            BOUNDARY_CLEARANCE_WEIGHT
            if boundary_clearance_weight is None
            else boundary_clearance_weight,
            'boundary_clearance_weight',
        )
        self.boundary_safe_margin = _nonnegative(
            BOUNDARY_SAFE_MARGIN if boundary_safe_margin is None else boundary_safe_margin,
            'boundary_safe_margin',
        )
        self.task_completion_bonus = _nonnegative(
            TASK_COMPLETION_BONUS if task_completion_bonus is None else task_completion_bonus,
            'task_completion_bonus',
        )
        self.tracking_base_reward = _nonnegative(
            TRACKING_BASE_REWARD if tracking_base_reward is None else tracking_base_reward,
            'tracking_base_reward',
        )
        self.tracking_progress_reward = _nonnegative(
            TRACKING_PROGRESS_REWARD
            if tracking_progress_reward is None
            else tracking_progress_reward,
            'tracking_progress_reward',
        )
        self.pbrs_reward = bool(PBRS_REWARD if pbrs_reward is None else pbrs_reward)
        self.pbrs_bonus = _nonnegative(
            PBRS_BONUS if pbrs_bonus is None else pbrs_bonus,
            'pbrs_bonus',
        )
        self.pbrs_alpha = _nonnegative(
            PBRS_ALPHA if pbrs_alpha is None else pbrs_alpha,
            'pbrs_alpha',
        )
        gamma_val = float(PBRS_GAMMA if pbrs_gamma is None else pbrs_gamma)
        if not 0.0 <= gamma_val <= 1.0:
            raise ValueError(f'pbrs_gamma must be in [0, 1]; got {gamma_val!r}.')
        self.pbrs_gamma = gamma_val
        self.pbrs_blend = _unit_interval(
            PBRS_BLEND if pbrs_blend is None else pbrs_blend,
            'pbrs_blend',
        )
        self.task_local_weight = _unit_interval(
            TASK_LOCAL_WEIGHT if task_local_weight is None else task_local_weight,
            'task_local_weight',
        )
        self.hide_obs_progress = bool(
            HIDE_OBS_PROGRESS if hide_obs_progress is None else hide_obs_progress
        )

        cfg = self.config
        self.num_cameras = cfg.num_cameras
        self.num_targets = cfg.num_targets
        self.num_obstacles = cfg.num_obstacles
        self.num_warehouses = consts.NUM_WAREHOUSES
        self.terrain_size = float(cfg.terrain_size)
        self.terrain_width = float(cfg.terrain_width)
        self.max_episode_steps = cfg.max_episode_steps
        self.checking_step_threshold = cfg.checking_step
        self.abnormal_probability = cfg.abnormal_probability
        self.obstacle_transmittance = cfg.obstacle_transmittance
        self.freight_scale = cfg.freight_scale
        self.camera_observation_dim = consts.camera_observation_dim(
            self.num_cameras, self.num_targets, self.num_obstacles
        )
        self.target_observation_dim = consts.target_observation_dim(
            self.num_cameras, self.num_targets, self.num_obstacles
        )
        self.state_dim = consts.state_dim(
            self.num_cameras, self.num_targets, self.num_obstacles
        )
        self.camera_action_dim = consts.CAMERA_ACTION_DIM
        self.camera_action_low = torch.tensor(
            [
                -cfg.camera_rotation_step,
                -cfg.camera_zooming_step,
                -cfg.camera_step_size,
                -cfg.camera_step_size,
            ],
            device=self.device,
            dtype=self.dtype,
        )
        self.camera_action_high = -self.camera_action_low

        batch, num_c, num_t = self.num_envs, self.num_cameras, self.num_targets
        num_o, num_w = self.num_obstacles, self.num_warehouses

        def zeros(*shape, dt=self.dtype):
            return torch.zeros(*shape, device=self.device, dtype=dt)

        self.warehouses = consts.warehouses(self.device, self.dtype, terrain_size=self.terrain_size)


        self.camera_location = zeros(batch, num_c, 2)
        self.camera_orientation = zeros(batch, num_c)
        self.camera_viewing_angle = zeros(batch, num_c)
        self.camera_sight_range = zeros(batch, num_c)
        self.target_location = zeros(batch, num_t, 2)
        self.target_step_size = zeros(batch, num_t)
        self.target_capacity = zeros(batch, num_t, dt=torch.int64)
        self.obstacle_location = zeros(batch, num_o, 2)
        self.obstacle_radius = zeros(batch, num_o)


        self.remaining_cargoes = zeros(batch, num_w, num_w, dt=torch.int64)
        self.awaiting_cargo_counts = zeros(batch, num_w, dt=torch.int64)
        self.target_goal_bits = zeros(batch, num_t, num_w, dt=torch.int64)
        self.target_goals = zeros(batch, num_t, dt=torch.int64)
        self.target_empty_bits = zeros(batch, num_t, num_w, dt=torch.bool)
        self.freights = zeros(batch, num_t, dt=torch.int64)


        self.active_tracking_tasks = zeros(batch, num_t, dt=torch.bool)
        self.tracked_bits = zeros(batch, num_t, dt=torch.bool)
        self.consecutive_tracked_steps = zeros(batch, num_t, dt=torch.int64)
        self.current_tracked_steps = zeros(batch, num_t, dt=torch.int64)
        self.total_tracked_steps = zeros(batch, num_t, dt=torch.int64)
        # Number of steps each task has been active in the current attempt, and the sum over
        # finished attempts of min(Psi_m, elapsed). Together they normalise Psi without
        # pretending that every attempt really had Psi_m steps available.
        self.task_elapsed_steps = zeros(batch, num_t, dt=torch.int64)
        self.attempt_budget_steps = zeros(batch, dt=torch.int64)
        self.total_task_attempts = zeros(batch, dt=torch.int64)
        self.successful_task_count = zeros(batch, dt=torch.int64)
        self._last_agent_local_task_reward = zeros(batch, num_c)


        self.camera_target_view_mask = zeros(batch, num_c, num_t, dt=torch.bool)
        self.camera_camera_view_mask = zeros(batch, num_c, num_c, dt=torch.bool)
        self.camera_obstacle_view_mask = zeros(batch, num_c, num_o, dt=torch.bool)
        self.target_camera_view_mask = zeros(batch, num_t, num_c, dt=torch.bool)
        self.target_obstacle_view_mask = zeros(batch, num_t, num_o, dt=torch.bool)
        self.target_target_view_mask = zeros(batch, num_t, num_t, dt=torch.bool)
        self.camera_obstacle_observations = zeros(
            batch, num_c, num_o * (consts.OBSTACLE_STATE_DIM + 1)
        )
        # Per-agent contact state from the previous step: separates the first-impact pulse
        # from the cheaper "still leaning on the obstacle" cost, and is cleared on reset so a
        # fresh episode cannot inherit the previous one's contact.
        self.prev_agent_collision = zeros(batch, num_c, dt=torch.bool)
        # Obstacle-only rising edge, so the evaluator can count *new* obstacle hits per agent
        # separately from teammate contacts.
        self.prev_agent_obstacle_collision = zeros(batch, num_c, dt=torch.bool)


        self.episode_step = zeros(batch, dt=torch.int64)
        # Paper metrics: success rate, coverage rate (time-averaged over an episode).
        self.success_rate = zeros(batch)
        self.raw_success_rate = zeros(batch)
        self.coverage_rate_sum = zeros(batch)
        self.mean_coverage_rate = zeros(batch)
        # Diagnostic metrics (not reported in the paper).
        self.instant_coverage_rate = zeros(batch)
        self.tracking_progress = zeros(batch)

        self._batch_index = torch.arange(batch, device=self.device)
        self._camera_index = torch.arange(num_c, device=self.device, dtype=self.dtype)
        self._target_index = torch.arange(num_t, device=self.device, dtype=self.dtype)
        self._preserved_head = torch.tensor(
            [num_c, num_t, num_o, 0.0], device=self.device, dtype=self.dtype
        )
        self._preserved_tail = torch.cat(
            [
                self.warehouses.reshape(-1),
                torch.tensor([consts.WAREHOUSE_RADIUS], device=self.device, dtype=self.dtype),
            ]
        )
        self._camera_private_constants = torch.tensor(
            [
                cfg.camera_max_sight_range,
                cfg.camera_rotation_step,
                cfg.camera_zooming_step,
                cfg.camera_step_size,
            ],
            device=self.device,
            dtype=self.dtype,
        )
        self._camera_step_limits = torch.full(
            (batch, num_c), cfg.camera_step_size, device=self.device, dtype=self.dtype
        )
        self._camera_eye = torch.eye(num_c, device=self.device, dtype=torch.bool)
        self._target_eye = torch.eye(num_t, device=self.device, dtype=torch.bool)
        self._camera_upper_triangle = (
            torch.triu(torch.ones(num_c, num_c, device=self.device, dtype=torch.bool), diagonal=1)
            if num_c > 1
            else None
        )
        self._batch_inf = torch.full((batch,), float('inf'), device=self.device, dtype=self.dtype)
        self._camera_pair_radii = torch.full(
            (batch, num_c, num_c), 2.0 * float(cfg.camera_radius), device=self.device, dtype=self.dtype
        )
        self._empty_occluder_locations = torch.zeros(batch, 0, 2, device=self.device, dtype=self.dtype)
        self._empty_occluder_radii = torch.zeros(batch, 0, device=self.device, dtype=self.dtype)
        self._zero_scalar = torch.zeros(1, device=self.device, dtype=self.dtype)

        self._generator = torch.Generator(device=self.device)
        self.seed(seed)



    def seed(self, seed: Optional[int] = None) -> int:

        if seed is None:
            seed = torch.seed() % (2**63 - 1)
        self._generator.manual_seed(int(seed))
        return seed

    def _rand(self, *shape) -> torch.Tensor:
        return torch.rand(shape, generator=self._generator, device=self.device, dtype=self.dtype)

    def _permutations(self, batch: int, count: int) -> torch.Tensor:
        return torch.argsort(self._rand(batch, count), dim=-1)

    def _choice_uniform(self, mask: torch.Tensor) -> torch.Tensor:

        effective_mask = mask | ~mask.any(dim=-1, keepdim=True)
        scores = self._rand(*mask.shape).masked_fill(~effective_mask, -1.0)
        return scores.argmax(dim=-1)



    def reset(self, env_indices: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:

        rows = (
            self._batch_index
            if env_indices is None
            else env_indices.to(device=self.device, dtype=torch.int64)
        )
        self._reset_rows(rows)
        if env_indices is None:
            return self._observe(None)
        return self._observe(rows)


    def _reset_rows(self, rows: torch.Tensor) -> None:
        cfg, batch = self.config, rows.numel()
        if batch == 0:
            return

        camera_perm = target_perm = obstacle_perm = None
        if cfg.shuffle_entities:
            camera_perm = self._permutations(batch, self.num_cameras)
            target_perm = self._permutations(batch, self.num_targets)
            obstacle_perm = self._permutations(batch, max(1, self.num_obstacles))
            if self.num_obstacles == 0:
                obstacle_perm = None

        placement = place_entities(
            cfg,
            batch,
            self._generator,
            self.device,
            self.dtype,
            camera_permutation=camera_perm,
            obstacle_permutation=obstacle_perm,
            target_permutation=target_perm,
        )
        self.camera_location[rows] = placement.camera_location
        self.camera_orientation[rows] = placement.camera_orientation
        self.camera_viewing_angle[rows] = placement.camera_viewing_angle
        self.camera_sight_range[rows] = placement.camera_sight_range
        self.obstacle_location[rows] = placement.obstacle_location
        self.obstacle_radius[rows] = placement.obstacle_radius
        self.target_location[rows] = placement.target_location


        capacity = torch.ones(batch, self.num_targets, dtype=torch.int64, device=self.device)
        num_high = cfg.num_high_capacity_targets
        if num_high > 0:
            if cfg.shuffle_entities:
                ranks = self._permutations(batch, self.num_targets)
                capacity += (ranks < num_high).to(torch.int64)
            else:
                capacity[:, :num_high] += 1
        self.target_capacity[rows] = capacity
        self.target_step_size[rows] = cfg.target_step_size / capacity.to(self.dtype)


        remaining = init_cargoes(
            cfg.num_cargoes_per_target, self.num_targets, batch, self._generator, self.device
        )
        self.remaining_cargoes[rows] = remaining
        self.awaiting_cargo_counts[rows] = remaining.sum(dim=1)


        for buffer in (
            self.target_goal_bits,
            self.target_goals,
            self.freights,
            self.active_tracking_tasks,
            self.tracked_bits,
            self.consecutive_tracked_steps,
            self.current_tracked_steps,
            self.total_tracked_steps,
            self.task_elapsed_steps,
            self.attempt_budget_steps,
            self.total_task_attempts,
            self.successful_task_count,
            self.episode_step,
            self.success_rate,
            self.raw_success_rate,
            self.instant_coverage_rate,
            self.mean_coverage_rate,
            self.coverage_rate_sum,
            self.tracking_progress,
            self.target_empty_bits,
            self.prev_agent_collision,
            self.prev_agent_obstacle_collision,
        ):
            buffer[rows] = torch.zeros_like(buffer[rows])
        self.target_goals[rows] = -1

        self._compute_view_masks()
        self.tracked_bits[rows] = False

        active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        active[rows] = True
        self._assign_goals(active)

        if cfg.targets_start_with_cargoes:
            self._assign_initial_cargoes(active)

    def _assign_initial_cargoes(self, active: torch.Tensor) -> None:

        num_w = self.num_warehouses
        for t in range(self.num_targets):
            pending = active & (self.target_goals[:, t] < 0)
            perm = self._permutations(self.num_envs, num_w)
            for k in range(num_w):
                warehouse = perm[:, k]
                sender_rows = self.remaining_cargoes[self._batch_index, warehouse]
                has_any = (sender_rows > 0).any(dim=-1) & pending
                goal = self._choice_uniform(sender_rows > 0)
                remaining_at = sender_rows.gather(1, goal.unsqueeze(1)).squeeze(1)
                weight = torch.minimum(self.target_capacity[:, t], remaining_at)
                weight = torch.where(has_any, weight, torch.zeros_like(weight))

                flat_index = (warehouse * num_w + goal).unsqueeze(1)
                self.remaining_cargoes.view(self.num_envs, -1).scatter_add_(
                    1, flat_index, -weight.unsqueeze(1)
                )
                current = self.target_goal_bits[:, t].gather(1, goal.unsqueeze(1)).squeeze(1)
                self.target_goal_bits[:, t].scatter_(
                    1, goal.unsqueeze(1), torch.where(has_any, weight, current).unsqueeze(1)
                )
                self.freights[:, t] = torch.where(
                    has_any, weight * int(self.freight_scale), self.freights[:, t]
                )
                self.target_goals[:, t] = torch.where(has_any, goal, self.target_goals[:, t])
                pending = pending & ~has_any



    def _compute_pbrs_potential(self) -> torch.Tensor:
        """Potential Phi(s) = sum_{k in G_active} alpha * B * rho_k."""

        progress = (
            self.consecutive_tracked_steps.to(self.dtype)
            / max(float(self.checking_step_threshold), 1.0)
        ).clamp(0.0, 1.0)
        active_progress = torch.where(
            self.active_tracking_tasks, progress, torch.zeros_like(progress)
        )
        return (self.pbrs_alpha * self.pbrs_bonus) * active_progress.sum(dim=-1)

    def step(self, action: Actions) -> StepResult:

        camera_action, target_action = action
        use_pbrs = self.pbrs_reward and self.pbrs_blend > 0.0
        if use_pbrs:
            phi_prev = self._compute_pbrs_potential()
            prev_succ = self.successful_task_count.clone()
        camera_rewards, collision_info = self._simulate(camera_action, target_action)
        # Contacts no longer block goal bookkeeping: the episode keeps running.
        punish = self._assign_goals(None)
        dense_reward = camera_rewards + punish
        if self.task_local_weight > 0.0:
            local_dense = (
                float(self.num_cameras) * self._last_agent_local_task_reward
                + punish.unsqueeze(-1)
            )
            blended_dense = (
                (1.0 - self.task_local_weight) * dense_reward.unsqueeze(-1)
                + self.task_local_weight * local_dense
            )
        else:
            blended_dense = dense_reward.unsqueeze(-1).expand(-1, self.num_cameras)
        if use_pbrs:
            # Compute Phi(s_{t+1}) before auto_reset overwrites done_rows so truncated
            # episodes do not emit a spurious -Phi(s_T) drop on the final step.
            phi_next = self._compute_pbrs_potential()
            delta_succ = (self.successful_task_count - prev_succ).to(self.dtype)
            pbrs_term = self.pbrs_bonus * delta_succ + self.pbrs_gamma * phi_next - phi_prev
            if self.pbrs_blend >= 1.0:
                task_reward = pbrs_term
                agent_task_reward = pbrs_term.unsqueeze(-1).expand(-1, self.num_cameras)
            else:
                task_reward = (1.0 - self.pbrs_blend) * dense_reward + self.pbrs_blend * pbrs_term
                agent_task_reward = (
                    (1.0 - self.pbrs_blend) * blended_dense
                    + self.pbrs_blend * pbrs_term.unsqueeze(-1)
                )
        else:
            task_reward = dense_reward
            agent_task_reward = blended_dense
        safety = self._compute_safety_costs(collision_info)
        agent_safety_cost = safety['agent_safety_cost']
        # Team-level net aggregation, kept only for the legacy ``raw_reward`` interface; the
        # per-agent cost is what the policy actually sees (see ``TorchMultiCamera.step``).
        collision_penalty = -agent_safety_cost.mean(dim=-1)
        team_reward = task_reward + collision_penalty

        self.episode_step += 1
        truncated = self.episode_step >= self.max_episode_steps
        terminated = ~(self.awaiting_cargo_counts != 0).any(dim=-1)
        truncated = truncated & ~terminated
        done = truncated | terminated

        self._update_tracking_progress()

        camera_obs, target_obs = self._observe(None)

        # Paper's coverage rate: (1/L) * sum_t (number of currently tracked targets / N_g).
        self.coverage_rate_sum += self.instant_coverage_rate
        self.mean_coverage_rate = self.coverage_rate_sum / self.episode_step.to(self.dtype).clamp_min(1.0)

        info: Dict[str, Any] = {
            'raw_reward': team_reward,
            'task_reward': task_reward,
            'agent_task_reward': agent_task_reward,
            'collision_penalty': collision_penalty,
            'collision': collision_info['collision'],
            'collision_obstacle': collision_info['collision_obstacle'],
            'collision_inter_uav': collision_info['collision_inter_uav'],
            'boundary_crossing': collision_info['boundary_crossing'],
            'collision_count': collision_info['collision_count'],
            'collision_time': collision_info['collision_time'],
            'collision_step': torch.where(
                collision_info['collision'], self.episode_step, -torch.ones_like(self.episode_step)
            ),
            # Per-agent attribution of the same signals, shapes (batch, cameras).
            'agent_safety_cost': agent_safety_cost,
            'agent_hard_cost': safety['agent_hard_cost'],
            'agent_soft_cost': safety['agent_soft_cost'],
            'agent_hit_cost': safety['agent_hit_cost'],
            'agent_clearance_cost': safety['agent_clearance_cost'],
            'agent_boundary_cost': safety['agent_boundary_cost'],
            'agent_collision': collision_info['agent_collision'],
            'agent_collision_obstacle': collision_info['agent_collision_obstacle'],
            'agent_collision_inter_uav': collision_info['agent_collision_inter_uav'],
            'agent_obstacle_hit': safety['agent_obstacle_hit'],
            'agent_boundary_crossing': collision_info['agent_boundary_crossing'],
            'terminated': terminated,
            'truncated': truncated,
            'success_rate': self.success_rate.clone(),
            'raw_success_rate': self.raw_success_rate.clone(),
            'mean_coverage_rate': self.mean_coverage_rate.clone(),
            'instant_coverage_rate': self.instant_coverage_rate.clone(),
            'tracking_progress': self.tracking_progress.clone(),
        }

        if self.auto_reset and bool(done.any()):
            done_rows = done.nonzero(as_tuple=False).squeeze(-1)
            info['done_indices'] = done_rows
            info['final_observation'] = (camera_obs[done_rows], target_obs[done_rows])
            # Snapshot the global state *before* auto-reset overwrites the live tensors: a
            # truncated episode must bootstrap from its true last state, not from the s_0 of
            # the episode that replaced it.
            info['final_state'] = self.state()[done_rows]
            self._reset_rows(done_rows)
            fresh_camera, fresh_target = self._observe(done_rows)
            camera_obs = camera_obs.index_copy(0, done_rows, fresh_camera)
            target_obs = target_obs.index_copy(0, done_rows, fresh_target)

        return (camera_obs, target_obs), (team_reward, -team_reward), done, info

    def _update_tracking_progress(self) -> None:
        """Psi normalised by the tracking time the attempts actually had.

        Numerator: cumulative tracked steps over finished attempts plus the in-flight
        attempt (the paper's ``sum_k Psi(i, k)``). Denominator: ``min(Psi_m, elapsed)``
        per attempt, i.e. an attempt that only existed for 12 steps is judged out of 12,
        not out of ``Psi_m``. Multiplying the attempt count by ``Psi_m`` instead would
        conflate "short transport" with "bad tracking" and could never reach 1.
        """

        final_tracked = self.total_tracked_steps + torch.where(
            self.active_tracking_tasks,
            self.current_tracked_steps,
            torch.zeros_like(self.current_tracked_steps),
        )
        numerator = final_tracked.sum(dim=-1).to(self.dtype)
        in_flight_budget = torch.where(
            self.active_tracking_tasks,
            self.task_elapsed_steps.clamp_max(self.checking_step_threshold),
            torch.zeros_like(self.task_elapsed_steps),
        ).sum(dim=-1)
        denominator = (self.attempt_budget_steps + in_flight_budget).to(self.dtype)
        self.tracking_progress = torch.where(
            denominator > 0, numerator / denominator.clamp_min(1.0), torch.zeros_like(numerator)
        )

    def _simulate(
        self, camera_action: torch.Tensor, target_action: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        cfg = self.config
        camera_action = torch.as_tensor(camera_action, device=self.device)
        if not camera_action.dtype.is_floating_point:
            raise TypeError(
                f'Camera actions must be floating-point values; got {camera_action.dtype}.'
            )
        camera_action = camera_action.to(dtype=self.dtype)
        target_action = torch.as_tensor(target_action, device=self.device, dtype=self.dtype)
        expected_camera_shape = (self.num_envs, self.num_cameras, consts.CAMERA_ACTION_DIM)
        expected_target_shape = (self.num_envs, self.num_targets, consts.TARGET_ACTION_DIM)
        if tuple(camera_action.shape) != expected_camera_shape:
            raise ValueError(
                f'Camera actions must have shape {expected_camera_shape}; '
                f'got {tuple(camera_action.shape)}.'
            )
        if tuple(target_action.shape) != expected_target_shape:
            raise ValueError(
                f'Target actions must have shape {expected_target_shape}; '
                f'got {tuple(target_action.shape)}.'
            )

        delta_angle = camera_action[..., 0].clamp(-cfg.camera_rotation_step, cfg.camera_rotation_step)
        delta_viewing = camera_action[..., 1].clamp(-cfg.camera_zooming_step, cfg.camera_zooming_step)
        self.camera_orientation = normalize_angle(self.camera_orientation + delta_angle)
        self.camera_viewing_angle = (self.camera_viewing_angle + delta_viewing).clamp(
            cfg.camera_min_viewing_angle, consts.MAX_CAMERA_VIEWING_ANGLE
        )
        self.camera_sight_range = (cfg.camera_area_product / self.camera_viewing_angle).sqrt()

        camera_steps = clip_norm(
            camera_action[..., 2:4],
            self._camera_step_limits,
        )
        collision_info = self._move_cameras(camera_steps)

        steps = clip_norm(target_action, self.target_step_size)
        steps = obstruct_steps(
            self.target_location, steps, self.obstacle_location, self.obstacle_radius
        )
        target_candidate = (self.target_location + steps).clamp(
            -self.terrain_size, self.terrain_size
        )
        # UAVs fly above ground targets, so only static obstacles obstruct target motion.
        self.target_location = target_candidate

        self._compute_view_masks()
        return self._apply_tracking_side_effects(), collision_info

    @staticmethod
    def _swept_circle_entry_time(
        relative_start: torch.Tensor,
        relative_step: torch.Tensor,
        radii: torch.Tensor,
    ) -> torch.Tensor:
        """Return first contact fractions for swept circles, or +inf if clear."""

        epsilon = 1e-7
        quadratic = relative_step.square().sum(dim=-1)
        linear = (relative_start * relative_step).sum(dim=-1)
        constant = relative_start.square().sum(dim=-1) - radii.square()
        discriminant = linear.square() - quadratic * constant
        root = (-linear - discriminant.clamp_min(0.0).sqrt()) / quadratic.clamp_min(1e-12)

        # Allow outward escape (linear > 0) or strictly-convex tangential escape out of
        # float32 contact rounding; still block inward motion, standing still while
        # overlapping, or tangential motion that remains embedded inside the obstacle.
        initially_overlapping = (constant < -epsilon) & (
            (linear < 0.0) | ((linear <= 0.0) & (constant + quadratic <= epsilon))
        )
        touching_and_approaching = (constant <= epsilon) & (linear < 0.0)
        enters_during_step = (
            (quadratic > 1e-12)
            & (linear < 0.0)
            & (discriminant >= 0.0)
            & (root >= -epsilon)
            & (root <= 1.0 + epsilon)
        )
        no_contact = torch.full_like(root, float('inf'))
        entry = torch.where(enters_during_step, root.clamp(0.0, 1.0), no_contact)
        return torch.where(initially_overlapping | touching_and_approaching, 0.0, entry)

    @staticmethod
    def _simultaneous_hits(
        times: torch.Tensor, event_time: torch.Tensor, tolerance: float = 1e-6
    ) -> torch.Tensor:
        """Select the contacts that happen at the earliest event time of this round."""

        first = event_time.reshape((event_time.numel(),) + (1,) * (times.ndim - 1))
        return torch.isfinite(times) & ((times - first).abs() <= tolerance)

    def _move_cameras(self, desired_steps: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Advance all cameras and halt only the agents that actually make contact.

        A single global truncation fraction used to freeze the whole team at the earliest
        contact of any agent, which is a physical artefact: standing still is a consequence of
        *that agent's* contact, not of a teammate's. The loop below advances to the earliest
        event of the current round, freezes only the agents involved, and lets everybody else
        continue for the remainder of the step. Agents are masked rather than removed, so a
        teammate that runs into an already-halted UAV is still detected, and the outcome does
        not depend on agent ordering.

        Boundary crossing stays a pure clamp: the camera keeps the feasible part of the move
        and is flagged with the overflow fraction, but no contact event is produced.
        """

        batch, cameras, _ = desired_steps.shape
        boundary = self.terrain_size - self.config.camera_radius
        tolerance = 1e-6
        infinity = (
            self._batch_inf
            if batch == self.num_envs
            else torch.full((batch,), float('inf'), device=self.device, dtype=self.dtype)
        )
        camera_radius = float(self.config.camera_radius)
        upper_triangle = self._camera_upper_triangle
        pair_radii = (
            self._camera_pair_radii
            if batch == self.num_envs and cameras > 1
            else torch.full(
                (batch, cameras, cameras), 2.0 * camera_radius, device=self.device, dtype=self.dtype
            )
        )

        pos = self.camera_location.clone()
        target_pos = pos + desired_steps
        clamped_target = target_pos.clamp(-boundary, boundary)
        vel = clamped_target - pos
        overflow = torch.linalg.vector_norm(target_pos - clamped_target, dim=-1)
        step_scale = max(float(self.config.camera_step_size), 1e-6)
        agent_boundary_overflow = (overflow / step_scale).clamp(0.0, 1.0)
        agent_boundary_crossing = agent_boundary_overflow > tolerance
        stopped = torch.zeros(batch, cameras, device=self.device, dtype=torch.bool)
        elapsed = torch.zeros(batch, device=self.device, dtype=self.dtype)

        agent_obstacle_hit = torch.zeros(batch, cameras, device=self.device, dtype=torch.bool)
        agent_pair_hit = torch.zeros(batch, cameras, device=self.device, dtype=torch.bool)
        obstacle_hit_count = torch.zeros(batch, device=self.device, dtype=torch.int64)
        pair_hit_count = torch.zeros(batch, device=self.device, dtype=torch.int64)
        first_collision_time = torch.full((batch,), -1.0, device=self.device, dtype=self.dtype)

        # At most one agent is halted per round, so ``cameras`` rounds exhaust the events and
        # one extra round is available to finish the remaining travel.
        for round_idx in range(cameras + 1):
            remaining = (1.0 - elapsed).clamp_min(0.0)
            if round_idx > 0 and bool((remaining <= tolerance).all()):
                break
            remaining_steps = vel * remaining[:, None, None]
            # An environment that has already spent its whole step cannot produce a new event.
            # Masking it keeps a camera that begins the step in contact from re-reporting a
            # t = 0 contact on every remaining round.
            advancing = (remaining > tolerance)[:, None, None]

            if self.num_obstacles:
                obstacle_start = pos.unsqueeze(2) - self.obstacle_location.unsqueeze(1)
                obstacle_step = remaining_steps.unsqueeze(2).expand_as(obstacle_start)
                obstacle_radii = (
                    self.obstacle_radius.unsqueeze(1) + camera_radius
                ).expand(batch, cameras, self.num_obstacles)
                obstacle_times = self._swept_circle_entry_time(
                    obstacle_start, obstacle_step, obstacle_radii
                )
                obstacle_times = obstacle_times.masked_fill(
                    ~advancing | stopped.unsqueeze(-1), float('inf')
                )
                obstacle_first = obstacle_times.flatten(1).amin(dim=-1)
            else:
                obstacle_times = torch.full(
                    (batch, cameras, 0), float('inf'), device=self.device, dtype=self.dtype
                )
                obstacle_first = infinity

            if cameras > 1:
                pair_start = pos.unsqueeze(2) - pos.unsqueeze(1)
                pair_step = remaining_steps.unsqueeze(2) - remaining_steps.unsqueeze(1)
                pair_times = self._swept_circle_entry_time(pair_start, pair_step, pair_radii)
                # Two halted agents cannot collide again, but a mover and a halted agent can:
                # that secondary collision is exactly what has to be caught here.
                pair_times = pair_times.masked_fill(
                    ~advancing
                    | ~upper_triangle
                    | (stopped.unsqueeze(2) & stopped.unsqueeze(1)),
                    float('inf'),
                )
                pair_first = pair_times.flatten(1).amin(dim=-1)
            else:
                pair_times = torch.full(
                    (batch, cameras, cameras), float('inf'), device=self.device, dtype=self.dtype
                )
                pair_first = infinity

            event_time = torch.stack((obstacle_first, pair_first), dim=-1).amin(dim=-1)
            event_fraction = torch.where(
                torch.isfinite(event_time), event_time.clamp(0.0, 1.0), torch.ones_like(event_time)
            )
            advance = event_fraction * remaining
            pos = pos + vel * advance[:, None, None]
            elapsed = elapsed + advance

            obstacle_hits = self._simultaneous_hits(obstacle_times, event_time)
            pair_hits = self._simultaneous_hits(pair_times, event_time)
            obstacle_agents = obstacle_hits.any(dim=-1)
            # ``pair_times`` only keeps the upper triangle, so a hit pair appears once and has
            # to be read back to both of its agents.
            pair_agents = pair_hits.any(dim=-1) | pair_hits.any(dim=-2)
            hit_agents = obstacle_agents | pair_agents
            if not bool(hit_agents.any()):
                # No event anywhere: every environment still short of its full step already
                # advanced by its entire remainder above, so no later round can be non-empty.
                break

            stopped = stopped | hit_agents
            vel = vel.masked_fill(hit_agents.unsqueeze(-1), 0.0)
            agent_obstacle_hit |= obstacle_agents
            agent_pair_hit |= pair_agents
            obstacle_hit_count += obstacle_hits.sum(dim=(1, 2))
            pair_hit_count += pair_hits.sum(dim=(1, 2))
            first_collision_time = torch.where(
                hit_agents.any(dim=-1) & (first_collision_time < 0.0),
                elapsed,
                first_collision_time,
            )

        self.camera_location = pos.clamp(-boundary, boundary)

        agent_collision = agent_obstacle_hit | agent_pair_hit
        return {
            'collision': agent_collision.any(dim=-1),
            'collision_obstacle': agent_obstacle_hit.any(dim=-1),
            'collision_inter_uav': agent_pair_hit.any(dim=-1),
            'boundary_crossing': agent_boundary_crossing.any(dim=-1),
            'collision_count': obstacle_hit_count + pair_hit_count,
            'collision_time': first_collision_time,
            'agent_collision': agent_collision,
            'agent_collision_obstacle': agent_obstacle_hit,
            'agent_collision_inter_uav': agent_pair_hit,
            'agent_boundary_crossing': agent_boundary_crossing,
            'agent_boundary_overflow': agent_boundary_overflow,
        }

    def _compute_safety_costs(self, collision_info: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Per-agent, non-negative safety costs: first impact, sticking, clearance, boundary.

        Costs are computed per agent and never reduced across the team here: averaging them
        (as the shared task reward is averaged) is what made one agent's contact look like
        every agent's contact.
        """

        agent_collision = collision_info['agent_collision']
        # Legacy callers (and unit tests) may supply only the combined contact mask; fall
        # back to it when the obstacle-only attribution is absent.
        agent_obstacle = collision_info.get('agent_collision_obstacle', agent_collision)
        is_new_hit = agent_collision & ~self.prev_agent_collision
        is_stick = agent_collision & self.prev_agent_collision
        is_new_obstacle_hit = agent_obstacle & ~self.prev_agent_obstacle_collision
        hit_cost = (
            self.collision_hit_cost * is_new_hit.to(self.dtype)
            + self.collision_stick_cost * is_stick.to(self.dtype)
        )
        self.prev_agent_collision = agent_collision.clone()
        self.prev_agent_obstacle_collision = agent_obstacle.clone()

        batch, cameras = agent_collision.shape
        if self.clearance_cost_weight > 0.0 and self.clearance_safe_margin > 0.0:
            camera_radius = float(self.config.camera_radius)
            if self.num_obstacles:
                obstacle_gap = torch.linalg.vector_norm(
                    self.camera_location.unsqueeze(2) - self.obstacle_location.unsqueeze(1), dim=-1
                ) - camera_radius - self.obstacle_radius.unsqueeze(1)
                obstacle_gap = obstacle_gap.amin(dim=-1)
            else:
                obstacle_gap = torch.full(
                    (batch, cameras), float('inf'), device=self.device, dtype=self.dtype
                )
            if cameras > 1:
                teammate_gap = torch.linalg.vector_norm(
                    self.camera_location.unsqueeze(2) - self.camera_location.unsqueeze(1), dim=-1
                ) - 2.0 * camera_radius
                teammate_gap = teammate_gap.masked_fill(
                    self._camera_eye, float('inf')
                ).amin(dim=-1)
            else:
                teammate_gap = torch.full(
                    (batch, cameras), float('inf'), device=self.device, dtype=self.dtype
                )
            gap = torch.minimum(obstacle_gap, teammate_gap).clamp_min(0.0)
            # Bounded C^1 well: exactly 0 at the safe margin, derivative 0 there as well, and
            # saturating at the weight on the surface so it can never trade a large one-step
            # saving for a marginally smaller distance.
            profile = (1.0 - gap / self.clearance_safe_margin).clamp_min(0.0)
            clearance_cost = self.clearance_cost_weight * profile.pow(2)
        else:
            clearance_cost = torch.zeros(batch, cameras, device=self.device, dtype=self.dtype)

        # Distance to the terrain wall, measured from the same clamped edge the collision
        # handler uses. Parked on the wall (gap = 0) or sliding tangentially along it forces
        # zero overflow, so without this term hugging the boundary is literally free.
        if self.boundary_clearance_weight > 0.0 and self.boundary_safe_margin > 0.0:
            boundary = self.terrain_size - float(self.config.camera_radius)
            boundary_gap = (boundary - self.camera_location.abs()).amin(dim=-1).clamp_min(0.0)
            boundary_profile = (1.0 - boundary_gap / self.boundary_safe_margin).clamp_min(0.0)
            boundary_clearance_cost = self.boundary_clearance_weight * boundary_profile.pow(2)
        else:
            boundary_clearance_cost = torch.zeros(
                batch, cameras, device=self.device, dtype=self.dtype
            )
        boundary_overflow = self.boundary_overflow_cost * collision_info['agent_boundary_overflow']
        boundary_cost = boundary_overflow + boundary_clearance_cost
        # Strict cost decomposition: PID-Lagrangian constrains pulsed collision impacts
        # (`hit_cost` = obstacle + inter-UAV contacts) so boundary overflow and clearance
        # potentials remain protected by fixed `soft_cost_weight` even if `safety_lambda -> 0`.
        agent_hard_cost = hit_cost
        agent_soft_cost = clearance_cost + boundary_cost
        agent_safety_cost = agent_hard_cost + agent_soft_cost
        return {
            'agent_safety_cost': agent_safety_cost,
            'agent_hard_cost': agent_hard_cost,
            'agent_soft_cost': agent_soft_cost,
            'agent_hit_cost': hit_cost,
            'agent_clearance_cost': clearance_cost,
            'agent_boundary_cost': boundary_cost,
            'agent_obstacle_hit': is_new_obstacle_hit,
        }

    def _compute_view_masks(self) -> None:
        cfg = self.config
        self._compute_camera_obstacle_observations()
        if self.num_obstacles > 0 and cfg.obstacle_transmittance < 1.0:
            occluder_locations, occluder_radii = self.obstacle_location, self.obstacle_radius
        else:
            occluder_locations = self._empty_occluder_locations
            occluder_radii = self._empty_occluder_radii

        see_through = None
        if self.num_obstacles > 0 and cfg.obstacle_transmittance > 0.0:
            target_see_through = (
                self._rand(self.num_envs, self.num_cameras, self.num_targets)
                < cfg.obstacle_transmittance
            )
            cam_no_see = torch.zeros(
                self.num_envs, self.num_cameras, self.num_cameras,
                dtype=torch.bool, device=self.device,
            )
            see_through = torch.cat([target_see_through, cam_no_see], dim=-1)

        combined_points = torch.cat([self.target_location, self.camera_location], dim=1)
        combined_masks = camera_visibility(
            self.camera_location,
            self.camera_orientation,
            self.camera_viewing_angle,
            self.camera_sight_range,
            combined_points,
            occluder_locations,
            occluder_radii,
            cfg.camera_max_sight_range,
            see_through=see_through,
        )
        self.camera_target_view_mask = combined_masks[:, :, :self.num_targets]
        fov_camera_mask = combined_masks[:, :, self.num_targets:] | self._camera_eye
        if cfg.camera_safety_sense_range > 0.0 and self.num_cameras > 1:
            cam_dist = torch.linalg.vector_norm(
                self.camera_location.unsqueeze(1) - self.camera_location.unsqueeze(2), dim=-1
            )
            safety_sense_mask = cam_dist < cfg.camera_safety_sense_range
            self.camera_camera_view_mask = fov_camera_mask | safety_sense_mask
        else:
            self.camera_camera_view_mask = fov_camera_mask

        if self.compute_target_obs:
            rel_tc = self.camera_location.unsqueeze(1) - self.target_location.unsqueeze(2)
            self.target_camera_view_mask = (
                torch.linalg.vector_norm(rel_tc, dim=-1) <= cfg.target_sight_range + cfg.camera_radius
            )
            if self.num_obstacles > 0:
                rel_to = self.obstacle_location.unsqueeze(1) - self.target_location.unsqueeze(2)
                self.target_obstacle_view_mask = (
                    torch.linalg.vector_norm(rel_to, dim=-1)
                    <= cfg.target_sight_range + self.obstacle_radius.unsqueeze(1)
                )
            rel_tt = self.target_location.unsqueeze(1) - self.target_location.unsqueeze(2)
            self.target_target_view_mask = (
                torch.linalg.vector_norm(rel_tt, dim=-1) <= cfg.target_sight_range
            ) | self._target_eye

        self.tracked_bits = self.camera_target_view_mask.any(dim=1)

    def _compute_camera_obstacle_observations(self) -> None:

        if self.num_obstacles == 0:
            return
        diff = self.obstacle_location.unsqueeze(1) - self.camera_location.unsqueeze(2)
        distance = torch.linalg.vector_norm(diff, dim=-1)
        mask = distance < self.config.camera_max_sight_range + self.obstacle_radius.unsqueeze(1)
        self.camera_obstacle_view_mask = mask
        states = torch.cat(
            [self.obstacle_location, self.obstacle_radius.unsqueeze(-1)], dim=-1
        )
        flagged = torch.cat([states, torch.ones_like(states[..., :1])], dim=-1)
        self.camera_obstacle_observations = (
            flagged.unsqueeze(1) * mask.unsqueeze(-1).to(self.dtype)
        ).flatten(2)

    def _apply_tracking_side_effects(self) -> torch.Tensor:
        # Every currently active task gains one step of available tracking time, whether or
        # not it is covered this step: the budget is about opportunity, not success.
        self.task_elapsed_steps += self.active_tracking_tasks.to(torch.int64)

        tracked_active_task = self.tracked_bits & self.active_tracking_tasks
        increment = tracked_active_task.to(torch.int64)
        self.consecutive_tracked_steps += increment
        self.current_tracked_steps += increment

        num_covering = self.camera_target_view_mask.sum(dim=1).to(self.dtype)
        if self.tracking_progress_reward > 0.0:
            progress_ratio = (
                self.consecutive_tracked_steps.to(self.dtype)
                / max(float(self.checking_step_threshold), 1.0)
            ).clamp(0.0, 1.0)
            step_weight = self.tracking_base_reward + self.tracking_progress_reward * progress_ratio.square()
        else:
            step_weight = self.tracking_base_reward
        decay = torch.where(
            tracked_active_task,
            step_weight * torch.exp(-TRACKING_DECAY_COEF * (num_covering - 1.0)),
            self._zero_scalar,
        )
        camera_rewards = decay.sum(dim=-1)

        threshold_reached = (
            self.consecutive_tracked_steps >= self.checking_step_threshold
        ) & tracked_active_task
        # Charge the finished attempt with the time it really had, capped at Psi_m.
        self.attempt_budget_steps += torch.where(
            threshold_reached,
            self.task_elapsed_steps.clamp_max(self.checking_step_threshold),
            torch.zeros_like(self.task_elapsed_steps),
        ).sum(dim=-1)
        self.task_elapsed_steps = torch.where(
            threshold_reached, torch.zeros_like(self.task_elapsed_steps), self.task_elapsed_steps
        )
        self.active_tracking_tasks &= ~threshold_reached
        self.total_tracked_steps += self.current_tracked_steps * threshold_reached.to(torch.int64)
        self.current_tracked_steps = torch.where(
            threshold_reached, torch.zeros_like(self.current_tracked_steps), self.current_tracked_steps
        )
        self.successful_task_count += threshold_reached.sum(dim=-1).to(torch.int64)
        completion_bonus_per_target = self.task_completion_bonus * threshold_reached.to(self.dtype)
        completion_bonus = completion_bonus_per_target.sum(dim=-1)
        per_coverer_val = (decay + completion_bonus_per_target) / num_covering.clamp_min(1.0)
        self._last_agent_local_task_reward = (
            self.camera_target_view_mask.to(self.dtype) * per_coverer_val.unsqueeze(1)
        ).sum(dim=-1)
        return camera_rewards + completion_bonus


    def _assign_goals(self, active: Optional[torch.Tensor]) -> torch.Tensor:

        batch, num_w = self.num_envs, self.num_warehouses
        punish = torch.zeros(batch, device=self.device, dtype=self.dtype)

        chebyshev = (
            (self.target_location.unsqueeze(2) - self.warehouses.view(1, 1, num_w, 2))
            .abs()
            .amax(dim=-1)
        )
        arrived_warehouse = chebyshev <= consts.WAREHOUSE_RADIUS
        arrived_any = arrived_warehouse.any(dim=-1)
        if active is not None:
            arrived_any = arrived_any & active.unsqueeze(-1)
        warehouse_index = arrived_warehouse.to(torch.int64).argmax(dim=-1)

        goal_all = self.target_goals
        deliver_all = arrived_any & (goal_all >= 0) & (goal_all == warehouse_index)
        process_all = arrived_any & ((goal_all < 0) | deliver_all)

        # Single sync checking whether any target is at a warehouse and which targets actually
        # deliver/pick up cargo; targets merely exiting a warehouse skip the per-target loop.
        flags = torch.cat([arrived_any.any().view(1), process_all.any(dim=0)]).tolist()
        if not flags[0]:
            return punish

        process_targets = [t for t, has_process in enumerate(flags[1:]) if has_process]
        if process_targets:
            flat_remaining = self.remaining_cargoes.view(batch, -1)
            for t in process_targets:
                arrived = arrived_any[:, t]
                warehouse = warehouse_index[:, t]
                goal = goal_all[:, t]
                deliver = deliver_all[:, t]
                process = process_all[:, t]

                cargo_weight = self.target_goal_bits[:, t].gather(
                    1, goal.clamp_min(0).unsqueeze(1)
                ).squeeze(1)
                punish += ABNORMAL_DELIVERY_PENALTY * (deliver & self.active_tracking_tasks[:, t]).to(self.dtype)
                delivered = cargo_weight * deliver.to(torch.int64)
                self.awaiting_cargo_counts.scatter_add_(
                    1, goal.clamp_min(0).unsqueeze(1), -delivered.unsqueeze(1)
                )

                keep = ~process
                # A transport that ends before the task reaches Psi_m closes the attempt with
                # only the steps it really had; charge that to the denominator as well.
                self.attempt_budget_steps += torch.where(
                    process,
                    self.task_elapsed_steps[:, t].clamp_max(self.checking_step_threshold),
                    torch.zeros_like(self.task_elapsed_steps[:, t]),
                )
                self.task_elapsed_steps[:, t] *= keep.to(torch.int64)
                self.freights[:, t] *= keep.to(torch.int64)
                self.consecutive_tracked_steps[:, t] *= keep.to(torch.int64)
                self.target_goal_bits[:, t] *= keep.to(torch.int64).unsqueeze(-1)
                self.target_goals[:, t] = torch.where(
                    process, torch.full_like(goal, -1), self.target_goals[:, t]
                )
                self.total_tracked_steps[:, t] += self.current_tracked_steps[:, t] * process.to(
                    torch.int64
                )
                self.current_tracked_steps[:, t] *= keep.to(torch.int64)

                conversion = process & (self._rand(batch) < self.abnormal_probability)
                self.active_tracking_tasks[:, t] |= conversion
                self.total_task_attempts += conversion.to(torch.int64)

                sender_rows = self.remaining_cargoes[self._batch_index, warehouse]
                available = sender_rows > 0
                new_goal_valid = process & available.any(dim=-1)
                new_goal = self._choice_uniform(available)
                remaining_at = sender_rows.gather(1, new_goal.unsqueeze(1)).squeeze(1)
                weight = torch.minimum(self.target_capacity[:, t], remaining_at)
                weight = torch.where(new_goal_valid, weight, torch.zeros_like(weight))

                flat_index = (warehouse * num_w + new_goal).unsqueeze(1)
                flat_remaining.scatter_add_(1, flat_index, -weight.unsqueeze(1))
                current_bits = self.target_goal_bits[:, t].gather(1, new_goal.unsqueeze(1)).squeeze(1)
                self.target_goal_bits[:, t].scatter_(
                    1,
                    new_goal.unsqueeze(1),
                    torch.where(new_goal_valid, weight, current_bits).unsqueeze(1),
                )
                self.freights[:, t] = torch.where(
                    new_goal_valid, weight * int(self.freight_scale), self.freights[:, t]
                )
                self.target_goals[:, t] = torch.where(new_goal_valid, new_goal, self.target_goals[:, t])

                sender_nonempty = self.remaining_cargoes.sum(dim=-1) > 0
                row_arrived = arrived_warehouse[:, t] & arrived[:, None]
                self.target_empty_bits[:, t] = torch.where(
                    row_arrived, ~sender_nonempty, self.target_empty_bits[:, t]
                )

        # Update empty-warehouse beliefs for arrived targets that did not trigger process (e.g.
        # targets leaving their pickup warehouse still inside WAREHOUSE_RADIUS).
        sender_nonempty = self.remaining_cargoes.sum(dim=-1) > 0
        non_process_arrived = arrived_warehouse & (arrived_any & ~process_all).unsqueeze(-1)
        self.target_empty_bits = torch.where(
            non_process_arrived, (~sender_nonempty).unsqueeze(1), self.target_empty_bits
        )

        return punish



    def _observe(
        self, rows: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        def sel(tensor: torch.Tensor) -> torch.Tensor:
            return tensor if rows is None else tensor[rows]

        batch = self.num_envs if rows is None else rows.numel()
        dtype = self.dtype

        camera_public = self._camera_states_public(sel)
        camera_private = torch.cat(
            [
                camera_public,
                self._camera_private_constants.expand(batch, self.num_cameras, 4),
            ],
            dim=-1,
        )
        target_public = self._target_states_public(sel)
        if self.hide_obs_progress:
            # Asymmetric CTDE: mask cumulative tracking progress (dim 5) in actor camera
            # observations while leaving target_obs and global state() untouched so the
            # centralised critic still sees true Psi / Psi_m. Keep dim 4 (is_active_task).
            camera_target_public = target_public.clone()
            camera_target_public[..., 5] = 0.0
        else:
            camera_target_public = target_public

        ones = torch.ones(batch, 1, 1, device=self.device, dtype=dtype)
        camera_flagged = torch.cat(
            [camera_public, ones.expand(batch, self.num_cameras, 1)], dim=-1
        )
        target_flagged = torch.cat(
            [target_public, ones.expand(batch, self.num_targets, 1)], dim=-1
        )
        camera_target_flagged = torch.cat(
            [camera_target_public, ones.expand(batch, self.num_targets, 1)], dim=-1
        )

        camera_obs = torch.cat(
            [
                self._preserved(batch, self.num_cameras, self._camera_index),
                camera_private,
                (
                    camera_target_flagged.unsqueeze(1)
                    * sel(self.camera_target_view_mask).unsqueeze(-1).to(dtype)
                ).flatten(2),
                sel(self.camera_obstacle_observations),
                (
                    camera_flagged.unsqueeze(1)
                    * sel(self.camera_camera_view_mask).unsqueeze(-1).to(dtype)
                ).flatten(2),
            ],
            dim=-1,
        )
        if self.compute_target_obs:
            target_private = torch.cat(
                [
                    target_public,
                    sel(self.target_step_size).unsqueeze(-1),
                    sel(self.target_capacity).to(dtype).unsqueeze(-1),
                    sel(self.target_goal_bits).to(dtype),
                    sel(self.target_empty_bits).to(dtype),
                ],
                dim=-1,
            )
            target_obs = torch.cat(
                [
                    self._preserved(batch, self.num_targets, self._target_index),
                    target_private,
                    (
                        camera_flagged.unsqueeze(1)
                        * sel(self.target_camera_view_mask).unsqueeze(-1).to(dtype)
                    ).flatten(2),
                    (
                        self._obstacle_flagged(sel, batch).unsqueeze(1)
                        * sel(self.target_obstacle_view_mask).unsqueeze(-1).to(dtype)
                    ).flatten(2),
                    (
                        target_flagged.unsqueeze(1)
                        * sel(self.target_target_view_mask).unsqueeze(-1).to(dtype)
                    ).flatten(2),
                ],
                dim=-1,
            )
        else:
            target_obs = camera_obs.new_empty((batch, self.num_targets, 0))

        raw_attempts = sel(self.total_task_attempts)
        # In-flight attempts younger than Psi_m at episode truncation physically cannot reach
        # Psi_m tracked steps yet, so including them in the denominator caps an oracle at <1.
        ineligible_inflight = (
            sel(self.active_tracking_tasks)
            & (sel(self.task_elapsed_steps) < self.checking_step_threshold)
        ).sum(dim=-1)
        eligible_attempts = (raw_attempts - ineligible_inflight).clamp_min(0)
        episode_raw_success_rate = torch.where(
            raw_attempts > 0,
            sel(self.successful_task_count).to(dtype) / raw_attempts.to(dtype).clamp_min(1.0),
            torch.zeros_like(sel(self.raw_success_rate)),
        )
        episode_success_rate = torch.where(
            eligible_attempts > 0,
            sel(self.successful_task_count).to(dtype) / eligible_attempts.to(dtype).clamp_min(1.0),
            torch.zeros_like(sel(self.success_rate)),
        )
        episode_coverage_rate = sel(self.tracked_bits).sum(dim=-1).to(dtype) / self.num_targets
        if rows is None:
            self.success_rate = episode_success_rate
            self.raw_success_rate = episode_raw_success_rate
            self.instant_coverage_rate = episode_coverage_rate
        else:
            self.success_rate[rows] = episode_success_rate
            self.raw_success_rate[rows] = episode_raw_success_rate
            self.instant_coverage_rate[rows] = episode_coverage_rate

        return camera_obs, target_obs

    def _camera_states_public(self, sel) -> torch.Tensor:
        direction = polar2cartesian_deg(sel(self.camera_sight_range), sel(self.camera_orientation))
        radius = torch.full_like(sel(self.camera_sight_range), self.config.camera_radius)
        return torch.cat(
            [
                sel(self.camera_location),
                radius.unsqueeze(-1),
                direction,
                sel(self.camera_viewing_angle).unsqueeze(-1),
            ],
            dim=-1,
        )

    def _target_states_public(self, sel) -> torch.Tensor:
        is_loaded = (sel(self.target_goal_bits) != 0).any(dim=-1).to(self.dtype)
        is_active_task = sel(self.active_tracking_tasks).to(self.dtype)
        sight = torch.full_like(is_loaded, self.config.target_sight_range)
        # Gate by is_active_task: consecutive_tracked_steps is only reset on warehouse
        # delivery/pickup, so a completed task would otherwise carry stale 1.0 progress.
        tracking_progress = (
            sel(self.consecutive_tracked_steps).to(self.dtype)
            / max(float(self.checking_step_threshold), 1.0)
        ).clamp(0.0, 1.0) * is_active_task
        return torch.cat(
            [
                sel(self.target_location),
                sight.unsqueeze(-1),
                is_loaded.unsqueeze(-1),
                is_active_task.unsqueeze(-1),
                tracking_progress.unsqueeze(-1),
            ],
            dim=-1,
        )

    def _obstacle_flagged(self, sel, batch: int) -> torch.Tensor:
        states = torch.cat(
            [sel(self.obstacle_location), sel(self.obstacle_radius).unsqueeze(-1)], dim=-1
        )
        ones = torch.ones(batch, self.num_obstacles, 1, device=self.device, dtype=self.dtype)
        return torch.cat([states, ones], dim=-1)

    def _preserved(self, batch: int, num_agents: int, agent_index: torch.Tensor) -> torch.Tensor:
        head = self._preserved_head.expand(batch, num_agents, 4).clone()
        head[..., 3] = agent_index
        tail = self._preserved_tail.expand(batch, num_agents, -1)
        return torch.cat([head, tail], dim=-1)



    def joint_observation(self) -> Tuple[torch.Tensor, torch.Tensor]:

        return self._observe(None)

    def state(self) -> torch.Tensor:

        def sel(tensor: torch.Tensor) -> torch.Tensor:
            return tensor

        camera_public = self._camera_states_public(sel)
        camera_private = torch.cat(
            [
                camera_public,
                self._camera_private_constants.expand(self.num_envs, self.num_cameras, 4),
            ],
            dim=-1,
        )
        target_public = self._target_states_public(sel)
        target_private = torch.cat(
            [
                target_public,
                self.target_step_size.unsqueeze(-1),
                self.target_capacity.to(self.dtype).unsqueeze(-1),
                self.target_goal_bits.to(self.dtype),
                self.target_empty_bits.to(self.dtype),
            ],
            dim=-1,
        )
        obstacle_states = torch.cat(
            [self.obstacle_location, self.obstacle_radius.unsqueeze(-1)], dim=-1
        )
        preserved = torch.cat([self._preserved_head, self._preserved_tail]).expand(
            self.num_envs, -1
        )
        return torch.cat(
            [
                preserved,
                camera_private.flatten(1),
                target_private.flatten(1),
                obstacle_states.flatten(1),
            ],
            dim=-1,
        )

    def __str__(self) -> str:
        return (
            f'{self.__class__.__name__}(num_envs={self.num_envs}, {self.num_cameras} cameras, '
            f'{self.num_targets} targets, {self.num_obstacles} obstacles, device={self.device})'
        )
