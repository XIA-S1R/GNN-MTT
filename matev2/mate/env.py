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

TRACKING_TASK_FAILURE_PENALTY = -10.0
COLLISION_PENALTY = 10.0
TRACKING_DECAY_COEF = 0.2



class TorchMultiAgentTracking:


    def __init__(
        self,
        config: Union[MateConfig, Dict[str, Any], str, None] = None,
        num_envs: int = 1,
        device: Union[str, torch.device] = 'cuda' if torch.cuda.is_available() else 'cpu',
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
        auto_reset: bool = True,
        **kwargs,
    ) -> None:
        self.config = config if isinstance(config, MateConfig) else load_config(config, **kwargs)
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.dtype = dtype
        self.auto_reset = auto_reset

        cfg = self.config
        self.num_cameras = cfg.num_cameras
        self.num_targets = cfg.num_targets
        self.num_obstacles = cfg.num_obstacles
        self.num_warehouses = consts.NUM_WAREHOUSES
        self.max_episode_steps = cfg.max_episode_steps
        self.tracking_success_threshold = cfg.tracking_success_threshold
        self.obstacle_transmittance = cfg.obstacle_transmittance
        self.freight_scale = cfg.freight_scale
        self.camera_observation_dim = consts.camera_observation_dim(
            self.num_cameras, self.num_targets, self.num_obstacles
        )
        self.target_observation_dim = consts.target_observation_dim(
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

        self.warehouses = consts.warehouses(self.device, self.dtype)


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
        self.num_delivered_cargoes = zeros(batch, dt=torch.int64)


        self.tracking_task_pending_bits = zeros(batch, num_t, dt=torch.bool)
        self.tracked_bits = zeros(batch, num_t, dt=torch.bool)
        self.tracking_steps_in_task = zeros(batch, num_t, dt=torch.int64)
        self.tracking_tasks_attempted = zeros(batch, dt=torch.int64)
        self.tracking_tasks_succeeded = zeros(batch, dt=torch.int64)


        self.camera_target_view_mask = zeros(batch, num_c, num_t, dt=torch.bool)
        self.camera_visible_pending_task_bits = zeros(batch, num_c, num_t, dt=torch.bool)
        self.seen_camera_target_bits = zeros(batch, num_c, num_t, dt=torch.bool)
        self.seen_target_bits = zeros(batch, num_t, dt=torch.bool)
        self.camera_camera_view_mask = zeros(batch, num_c, num_c, dt=torch.bool)
        self.camera_obstacle_view_mask = zeros(batch, num_c, num_o, dt=torch.bool)
        self.target_camera_view_mask = zeros(batch, num_t, num_c, dt=torch.bool)
        self.target_obstacle_view_mask = zeros(batch, num_t, num_o, dt=torch.bool)
        self.target_target_view_mask = zeros(batch, num_t, num_t, dt=torch.bool)
        self.camera_obstacle_observations = zeros(
            batch, num_c, num_o * (consts.OBSTACLE_STATE_DIM + 1)
        )


        self.episode_step = zeros(batch, dt=torch.int64)
        self.coverage_step_sum = zeros(batch)
        self.success_rate = zeros(batch)
        self.coverage_rate = zeros(batch)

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

        probs = mask.to(self.dtype) + (~mask.any(dim=-1, keepdim=True)).to(self.dtype)
        return torch.multinomial(probs, 1, generator=self._generator).squeeze(-1)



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
            self.num_delivered_cargoes,
            self.tracking_task_pending_bits,
            self.tracked_bits,
            self.tracking_steps_in_task,
            self.tracking_tasks_attempted,
            self.tracking_tasks_succeeded,
            self.episode_step,
            self.coverage_step_sum,
            self.success_rate,
            self.coverage_rate,
            self.target_empty_bits,
        ):
            buffer[rows] = torch.zeros_like(buffer[rows])
        self.seen_camera_target_bits[rows] = False
        self.seen_target_bits[rows] = False
        self.camera_visible_pending_task_bits[rows] = False
        self.target_goals[rows] = -1

        self._compute_view_masks()
        self.seen_camera_target_bits[rows] = self.camera_target_view_mask[rows]
        self.seen_target_bits[rows] = self.tracked_bits[rows]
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
                self.tracking_task_pending_bits[:, t] |= has_any
                self.tracking_steps_in_task[:, t] = torch.where(
                    has_any,
                    torch.zeros_like(self.tracking_steps_in_task[:, t]),
                    self.tracking_steps_in_task[:, t],
                )
                self.tracking_tasks_attempted += has_any.to(torch.int64)
                pending = pending & ~has_any



    def step(self, action: Actions) -> StepResult:

        camera_action, target_action = action
        camera_rewards, collision_info = self._simulate(camera_action, target_action)
        punish = self._assign_goals(~collision_info['collision'])
        task_reward = camera_rewards + punish
        collision_penalty = -COLLISION_PENALTY * collision_info['collision'].to(self.dtype)
        team_reward = task_reward + collision_penalty

        self.episode_step += 1
        done = (self.episode_step >= self.max_episode_steps) | ~(
            self.awaiting_cargo_counts != 0
        ).any(dim=-1) | collision_info['collision']

        visible_target_fraction = self.tracked_bits.to(self.dtype).mean(dim=-1)
        self.coverage_step_sum += visible_target_fraction
        self.coverage_rate = self.coverage_step_sum / self.episode_step.clamp_min(1).to(self.dtype)
        self.success_rate = (
            self.tracking_tasks_succeeded.to(self.dtype)
            / self.tracking_tasks_attempted.clamp_min(1).to(self.dtype)
        )

        camera_obs, target_obs = self._observe(None)

        visible_by_camera = self.camera_target_view_mask
        visible_by_team = visible_by_camera.any(dim=1)
        uav_visible_target_count = visible_by_camera.sum(dim=-1)
        visible_camera_count = visible_by_camera.sum(dim=1, keepdim=True)
        uav_unique_visible_target_count = (
            visible_by_camera & (visible_camera_count == 1)
        ).sum(dim=-1)
        uav_newly_visible_target_count = (
            visible_by_camera & ~self.seen_camera_target_bits
        ).sum(dim=-1)
        team_newly_visible_target_count = (
            visible_by_team & ~self.seen_target_bits
        ).sum(dim=-1)
        uav_visible_pending_task_target_count = self.camera_visible_pending_task_bits.sum(dim=-1)
        self.seen_camera_target_bits |= visible_by_camera
        self.seen_target_bits |= visible_by_team

        info: Dict[str, Any] = {
            'raw_reward': team_reward,
            'task_reward': task_reward,
            'collision_penalty': collision_penalty,
            'collision': collision_info['collision'],
            'collision_obstacle': collision_info['collision_obstacle'],
            'collision_inter_uav': collision_info['collision_inter_uav'],
            'collision_boundary': collision_info['collision_boundary'],
            'collision_count': collision_info['collision_count'],
            'collision_time': collision_info['collision_time'],
            'collision_step': torch.where(
                collision_info['collision'], self.episode_step, -torch.ones_like(self.episode_step)
            ),
            'success_rate': self.success_rate.clone(),
            'coverage_rate': self.coverage_rate.clone(),
            'tracking_tasks_attempted': self.tracking_tasks_attempted.clone(),
            'tracking_tasks_succeeded': self.tracking_tasks_succeeded.clone(),
            'uav_visible_target_count': uav_visible_target_count.clone(),
            'uav_unique_visible_target_count': uav_unique_visible_target_count.clone(),
            'uav_newly_visible_target_count': uav_newly_visible_target_count.clone(),
            'uav_visible_pending_task_target_count': uav_visible_pending_task_target_count.clone(),
            'team_visible_target_count': visible_by_team.sum(dim=-1).clone(),
            'team_newly_visible_target_count': team_newly_visible_target_count.clone(),
        }

        if self.auto_reset and bool(done.any()):
            done_rows = done.nonzero(as_tuple=False).squeeze(-1)
            info['done_indices'] = done_rows
            info['final_observation'] = (camera_obs[done_rows], target_obs[done_rows])
            self._reset_rows(done_rows)
            fresh_camera, fresh_target = self._observe(done_rows)
            camera_obs = camera_obs.index_copy(0, done_rows, fresh_camera)
            target_obs = target_obs.index_copy(0, done_rows, fresh_target)

        return (camera_obs, target_obs), (team_reward, -team_reward), done, info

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
            torch.full_like(self.camera_orientation, cfg.camera_step_size),
        )
        collision_info = self._move_cameras(camera_steps)

        steps = clip_norm(target_action, self.target_step_size)
        circle_centers = torch.cat([self.obstacle_location, self.camera_location], dim=1)
        camera_radii = torch.full(
            (self.num_envs, self.num_cameras), cfg.camera_radius, device=self.device, dtype=self.dtype
        )
        circle_radii = torch.cat([self.obstacle_radius, camera_radii], dim=1)
        steps = obstruct_steps(self.target_location, steps, circle_centers, circle_radii)
        target_candidate = (self.target_location + steps).clamp(
            -consts.TERRAIN_SIZE, consts.TERRAIN_SIZE
        )
        self.target_location = torch.where(
            collision_info['collision'][:, None, None], self.target_location, target_candidate
        )

        self._compute_view_masks()
        self.camera_visible_pending_task_bits = (
            self.camera_target_view_mask & self.tracking_task_pending_bits.unsqueeze(1)
        )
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

        initially_overlapping = constant < -epsilon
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

    def _move_cameras(self, desired_steps: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Move all cameras synchronously and stop the episode at first contact."""

        batch, cameras, _ = desired_steps.shape
        start = self.camera_location.clone()
        boundary = consts.TERRAIN_SIZE - self.config.camera_radius
        end = start + desired_steps
        infinity = torch.full((batch,), float('inf'), device=self.device, dtype=self.dtype)
        tolerance = 1e-6

        if self.num_obstacles:
            obstacle_start = start.unsqueeze(2) - self.obstacle_location.unsqueeze(1)
            obstacle_step = desired_steps.unsqueeze(2).expand_as(obstacle_start)
            obstacle_radii = (
                self.obstacle_radius.unsqueeze(1) + self.config.camera_radius
            ).expand(batch, cameras, self.num_obstacles)
            obstacle_times = self._swept_circle_entry_time(
                obstacle_start, obstacle_step, obstacle_radii
            )
            obstacle_first = obstacle_times.flatten(1).amin(dim=-1)
        else:
            obstacle_times = torch.full(
                (batch, cameras, 0), float('inf'), device=self.device, dtype=self.dtype
            )
            obstacle_first = infinity

        if cameras > 1:
            pair_start = start.unsqueeze(2) - start.unsqueeze(1)
            pair_step = desired_steps.unsqueeze(2) - desired_steps.unsqueeze(1)
            pair_radii = torch.full(
                (batch, cameras, cameras),
                2.0 * self.config.camera_radius,
                device=self.device,
                dtype=self.dtype,
            )
            pair_times = self._swept_circle_entry_time(pair_start, pair_step, pair_radii)
            upper_triangle = torch.triu(
                torch.ones(cameras, cameras, device=self.device, dtype=torch.bool), diagonal=1
            )
            pair_times = torch.where(upper_triangle, pair_times, float('inf'))
            pair_first = pair_times.flatten(1).amin(dim=-1)
        else:
            pair_times = torch.full(
                (batch, cameras, cameras), float('inf'), device=self.device, dtype=self.dtype
            )
            pair_first = infinity

        positive_crossing = (desired_steps > 0.0) & (end > boundary + tolerance)
        negative_crossing = (desired_steps < 0.0) & (end < -boundary - tolerance)
        positive_denominator = torch.where(desired_steps > 0.0, desired_steps, 1.0)
        negative_denominator = torch.where(desired_steps < 0.0, desired_steps, -1.0)
        positive_times = (boundary - start) / positive_denominator
        negative_times = (-boundary - start) / negative_denominator
        boundary_coordinate_times = torch.stack(
            (
                torch.where(positive_crossing, positive_times, float('inf')),
                torch.where(negative_crossing, negative_times, float('inf')),
            ),
            dim=-1,
        ).amin(dim=-1)
        boundary_camera_times = boundary_coordinate_times.amin(dim=-1)
        boundary_times = boundary_camera_times.amin(dim=-1)

        first_time = torch.stack((obstacle_first, pair_first, boundary_times), dim=-1).amin(dim=-1)
        collision = torch.isfinite(first_time)
        fraction = torch.where(collision, first_time.clamp(0.0, 1.0), 1.0)
        self.camera_location = start + desired_steps * fraction[:, None, None]

        def at_first_contact(times: torch.Tensor) -> torch.Tensor:
            first = first_time.reshape((batch,) + (1,) * (times.ndim - 1))
            return torch.isfinite(times) & ((times - first).abs() <= tolerance)

        obstacle_hits = at_first_contact(obstacle_times)
        pair_hits = at_first_contact(pair_times)
        boundary_hits = at_first_contact(boundary_camera_times)
        obstacle_collision = obstacle_hits.any(dim=(1, 2))
        inter_uav_collision = pair_hits.any(dim=(1, 2))
        boundary_collision = boundary_hits.any(dim=1)
        collision_count = (
            obstacle_hits.sum(dim=(1, 2))
            + pair_hits.sum(dim=(1, 2))
            + boundary_hits.sum(dim=1)
        ).to(torch.int64)

        return {
            'collision': collision,
            'collision_obstacle': obstacle_collision,
            'collision_inter_uav': inter_uav_collision,
            'collision_boundary': boundary_collision,
            'collision_count': collision_count,
            'collision_time': torch.where(collision, first_time, -1.0),
        }

    def _compute_view_masks(self) -> None:
        cfg = self.config
        self._compute_camera_obstacle_observations()
        if self.num_obstacles > 0 and cfg.obstacle_transmittance < 1.0:
            occluder_locations, occluder_radii = self.obstacle_location, self.obstacle_radius
        else:
            occluder_locations = torch.zeros(
                self.num_envs, 0, 2, device=self.device, dtype=self.dtype
            )
            occluder_radii = torch.zeros(self.num_envs, 0, device=self.device, dtype=self.dtype)

        see_through = None
        if self.num_obstacles > 0 and cfg.obstacle_transmittance > 0.0:
            see_through = (
                self._rand(self.num_envs, self.num_cameras, self.num_targets)
                < cfg.obstacle_transmittance
            )

        self.camera_target_view_mask = camera_visibility(
            self.camera_location,
            self.camera_orientation,
            self.camera_viewing_angle,
            self.camera_sight_range,
            self.target_location,
            occluder_locations,
            occluder_radii,
            cfg.camera_max_sight_range,
            see_through=see_through,
        )
        camera_mask = camera_visibility(
            self.camera_location,
            self.camera_orientation,
            self.camera_viewing_angle,
            self.camera_sight_range,
            self.camera_location,
            occluder_locations,
            occluder_radii,
            cfg.camera_max_sight_range,
        )
        eye = torch.eye(self.num_cameras, dtype=torch.bool, device=self.device)
        self.camera_camera_view_mask = camera_mask | eye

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
        eye_t = torch.eye(self.num_targets, dtype=torch.bool, device=self.device)
        self.target_target_view_mask = (
            torch.linalg.vector_norm(rel_tt, dim=-1) <= cfg.target_sight_range
        ) | eye_t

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
        tracked_pending_task = self.tracked_bits & self.tracking_task_pending_bits
        increment = tracked_pending_task.to(torch.int64)
        self.tracking_steps_in_task += increment

        num_covering = self.camera_target_view_mask.sum(dim=1).to(self.dtype)
        decay = torch.where(
            tracked_pending_task,
            torch.exp(-TRACKING_DECAY_COEF * (num_covering - 1.0)),
            torch.zeros(1, device=self.device, dtype=self.dtype),
        )
        camera_rewards = decay.sum(dim=-1)

        threshold_reached = (
            self.tracking_steps_in_task >= self.tracking_success_threshold
        ) & tracked_pending_task
        self.tracking_task_pending_bits &= ~threshold_reached
        self.tracking_tasks_succeeded += threshold_reached.sum(dim=-1).to(torch.int64)
        return camera_rewards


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

        flat_remaining = self.remaining_cargoes.view(batch, -1)
        for t in range(self.num_targets):
            arrived = arrived_any[:, t]
            warehouse = warehouse_index[:, t]
            goal = self.target_goals[:, t]

            deliver = arrived & (goal >= 0) & (goal == warehouse)
            process = arrived & ((goal < 0) | deliver)

            cargo_weight = self.target_goal_bits[:, t].gather(
                1, goal.clamp_min(0).unsqueeze(1)
            ).squeeze(1)
            tracking_failed = deliver & self.tracking_task_pending_bits[:, t]
            punish += TRACKING_TASK_FAILURE_PENALTY * tracking_failed.to(self.dtype)
            delivered = cargo_weight * deliver.to(torch.int64)
            self.num_delivered_cargoes += delivered
            self.awaiting_cargo_counts.scatter_add_(
                1, goal.clamp_min(0).unsqueeze(1), -delivered.unsqueeze(1)
            )

            keep = ~process
            self.freights[:, t] *= keep.to(torch.int64)
            self.tracking_task_pending_bits[:, t] &= keep
            self.tracking_steps_in_task[:, t] *= keep.to(torch.int64)
            self.target_goal_bits[:, t] *= keep.to(torch.int64).unsqueeze(-1)
            self.target_goals[:, t] = torch.where(
                process, torch.full_like(goal, -1), self.target_goals[:, t]
            )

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
            self.tracking_task_pending_bits[:, t] |= new_goal_valid
            self.tracking_steps_in_task[:, t] = torch.where(
                new_goal_valid,
                torch.zeros_like(self.tracking_steps_in_task[:, t]),
                self.tracking_steps_in_task[:, t],
            )
            self.tracking_tasks_attempted += new_goal_valid.to(torch.int64)

            sender_nonempty = (self.remaining_cargoes.sum(dim=-1) > 0)
            row_arrived = arrived_warehouse[:, t] & arrived[:, None]
            self.target_empty_bits[:, t] = torch.where(
                row_arrived, ~sender_nonempty, self.target_empty_bits[:, t]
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
                torch.tensor(
                    [
                        self.config.camera_max_sight_range,
                        self.config.camera_rotation_step,
                        self.config.camera_zooming_step,
                        self.config.camera_step_size,
                    ],
                    device=self.device,
                    dtype=dtype,
                ).expand(batch, self.num_cameras, 4),
            ],
            dim=-1,
        )
        target_public = self._target_states_public(sel)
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

        ones = torch.ones(batch, 1, 1, device=self.device, dtype=dtype)
        camera_flagged = torch.cat(
            [camera_public, ones.expand(batch, self.num_cameras, 1)], dim=-1
        )
        target_flagged = torch.cat(
            [target_public, ones.expand(batch, self.num_targets, 1)], dim=-1
        )

        camera_obs = torch.cat(
            [
                self._preserved(batch, self.num_cameras, self._camera_index),
                camera_private,
                (
                    target_flagged.unsqueeze(1)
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
        tracking_task_pending = sel(self.tracking_task_pending_bits).to(self.dtype)
        sight = torch.full_like(is_loaded, self.config.target_sight_range)
        return torch.cat(
            [
                sel(self.target_location),
                sight.unsqueeze(-1),
                is_loaded.unsqueeze(-1),
                tracking_task_pending.unsqueeze(-1),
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
                torch.tensor(
                    [
                        self.config.camera_max_sight_range,
                        self.config.camera_rotation_step,
                        self.config.camera_zooming_step,
                        self.config.camera_step_size,
                    ],
                    device=self.device,
                    dtype=self.dtype,
                ).expand(self.num_envs, self.num_cameras, 4),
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
