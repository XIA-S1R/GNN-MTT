"""Observation-only 5x5 discrete APF heuristic baseline for MATE-4v8-9-mobile.

Strictly consumes ONLY the rescaled local observation tensor returned by ``TorchMultiCamera``
(identical information access to ``CommunicationPolicy``: visible targets with Psi/Psi_m,
omni-visible obstacles within max_sight_range+r, FOV/UWB-visible teammates within 400px,
and own private state), and outputs ONLY valid 5x5 discrete pan/zoom + 5x5 discrete movement
actions via ``discrete_camera_actions``.
"""

from __future__ import annotations

import argparse
import math
from typing import Dict

import torch
import torch.nn.functional as F

from mate import constants as consts
from mate.algorithms.actions import discrete_camera_actions
from mate.multicamera import TorchMultiCamera


class Heuristic5x5Policy:
    """Decentralized observation-only APF + priority-tracking heuristic in 5x5x5x5 action space."""

    def __init__(
        self,
        num_cameras: int,
        num_targets: int,
        num_obstacles: int,
        *,
        rotation_step: float,
        zooming_step: float,
        camera_step_size: float,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.num_cameras = int(num_cameras)
        self.num_targets = int(num_targets)
        self.num_obstacles = int(num_obstacles)
        self.rotation_step = float(rotation_step)
        self.zooming_step = float(zooming_step)
        self.camera_step_size = float(camera_step_size)
        self._slices = consts.camera_observation_indices(
            self.num_cameras, self.num_targets, self.num_obstacles
        )

        # Precompute exact 25 discrete (d_ori, d_zoom) and 25 discrete (dx, dy) action tables.
        idx = torch.arange(25, device=device, dtype=torch.int64)
        table = discrete_camera_actions(
            idx,
            self.rotation_step,
            self.zooming_step,
            movement_actions=idx,
            camera_step_size=self.camera_step_size,
            dtype=dtype,
            validate=False,
        )
        self.pan_zoom_table = table[:, :2]   # [25, 2]
        self.movement_table = table[:, 2:4]  # [25, 2]

    @torch.no_grad()
    def act(self, observation: torch.Tensor) -> torch.Tensor:
        """Map local observations [B, C, obs_dim] -> discrete action indices [B, C, 2]."""
        leading = observation.shape[:-1]
        x = observation.reshape(-1, observation.shape[-1])
        batch = x.size(0)
        s0, s1, s2, s3, s4, s5 = self._slices

        preserved = x[:, s0:s1]
        cam_priv = x[:, s1:s2]

        # Decode own physical state from ObservationPipeline(rescale=True).
        self_x = cam_priv[:, 0] * consts.TERRAIN_WIDTH
        self_y = cam_priv[:, 1] * consts.TERRAIN_WIDTH
        cam_r = (cam_priv[:, 2] + 1.0) * (0.5 * consts.TERRAIN_SIZE)
        dir_x = cam_priv[:, 3] * consts.TERRAIN_WIDTH
        dir_y = cam_priv[:, 4] * consts.TERRAIN_WIDTH
        self_ori = torch.atan2(dir_y, dir_x) * (180.0 / math.pi)
        self_fov = (cam_priv[:, 5] + 1.0) * (0.5 * consts.MAX_CAMERA_VIEWING_ANGLE)

        # 1) Visible targets -> priority selection (active + near-40-step progress + close).
        t_raw = x[:, s2:s3].view(batch, self.num_targets, consts.TARGET_STATE_DIM_PUBLIC + 1)
        t_dx = t_raw[..., 0] * consts.TERRAIN_WIDTH
        t_dy = t_raw[..., 1] * consts.TERRAIN_WIDTH
        t_active = t_raw[..., 4] > 0.0
        t_prog = (t_raw[..., 5] + 1.0) * 0.5
        t_vis = t_raw[..., 6] > 0.5
        t_dist = (t_dx.square() + t_dy.square()).clamp_min(1e-12).sqrt()

        t_score = t_active.to(x.dtype) * 2000.0 + (t_active.to(x.dtype) * t_prog) * 800.0 - t_dist
        t_score = t_score.masked_fill(~t_vis, -1e9)
        best_t = t_score.argmax(dim=-1)
        row_idx = torch.arange(batch, device=x.device)
        has_t = t_vis.any(dim=-1)

        sel_dx = t_dx[row_idx, best_t]
        sel_dy = t_dy[row_idx, best_t]
        sel_dist = t_dist[row_idx, best_t].clamp_min(1e-6)

        # Desired pan/zoom: lock onto selected target, or scan & widen FOV when blind.
        target_ori = torch.atan2(sel_dy, sel_dx) * (180.0 / math.pi)
        ang_diff = (target_ori - self_ori + 180.0) % 360.0 - 180.0
        d_ori_track = ang_diff.clamp(-self.rotation_step, self.rotation_step)
        desired_fov = torch.where(
            sel_dist > 420.0,
            torch.full_like(self_fov, 45.0),
            torch.full_like(self_fov, 70.0),
        )
        d_zoom_track = (desired_fov - self_fov).clamp(-self.zooming_step, self.zooming_step)

        # Patrol scan when no target is visible: sweep pan and widen FOV toward 75 deg.
        d_ori_patrol = torch.full_like(d_ori_track, self.rotation_step)
        d_zoom_patrol = (75.0 - self_fov).clamp(-self.zooming_step, self.zooming_step)
        desired_pan_zoom = torch.stack(
            (
                torch.where(has_t, d_ori_track, d_ori_patrol),
                torch.where(has_t, d_zoom_track, d_zoom_patrol),
            ),
            dim=-1,
        )

        # 2) Desired movement: track target with standoff, or drift inward to core when blind.
        track_speed = (sel_dist - 220.0).clamp(0.0, self.camera_step_size)
        move_track = torch.stack(
            (sel_dx / sel_dist * track_speed, sel_dy / sel_dist * track_speed), dim=-1
        )

        to_center = torch.stack((-self_x, -self_y), dim=-1)
        r_self = torch.linalg.vector_norm(to_center, dim=-1, keepdim=True).clamp_min(1e-6)
        patrol_speed = (r_self - 320.0).clamp(0.0, self.camera_step_size)
        move_patrol = (to_center / r_self) * patrol_speed
        desired_move = torch.where(has_t.unsqueeze(-1), move_track, move_patrol)

        # 3) APF repulsion from visible obstacles.
        if self.num_obstacles > 0:
            o_raw = x[:, s3:s4].view(batch, self.num_obstacles, consts.OBSTACLE_STATE_DIM + 1)
            o_dx = o_raw[..., 0] * consts.TERRAIN_WIDTH
            o_dy = o_raw[..., 1] * consts.TERRAIN_WIDTH
            o_r = (o_raw[..., 2] + 1.0) * (0.5 * consts.TERRAIN_SIZE)
            o_vis = o_raw[..., 3] > 0.5
            o_dist = (o_dx.square() + o_dy.square()).clamp_min(1e-12).sqrt()
            o_gap = o_dist - o_r - cam_r.unsqueeze(-1)
            o_mag = ((100.0 - o_gap).clamp_min(0.0) / 100.0).square() * 35.0
            o_mag = o_mag.masked_fill(~o_vis, 0.0)
            rep_o = torch.stack(
                ((-o_dx / o_dist * o_mag).sum(dim=-1), (-o_dy / o_dist * o_mag).sum(dim=-1)),
                dim=-1,
            )
            desired_move = desired_move + rep_o

        # 4) APF repulsion from visible teammates (FOV + short-range 400px broadcast).
        if self.num_cameras > 1:
            c_raw = x[:, s4:s5].view(batch, self.num_cameras, consts.CAMERA_STATE_DIM_PUBLIC + 1)
            c_dx = c_raw[..., 0] * consts.TERRAIN_WIDTH
            c_dy = c_raw[..., 1] * consts.TERRAIN_WIDTH
            c_r = (c_raw[..., 2] + 1.0) * (0.5 * consts.TERRAIN_SIZE)
            self_idx = preserved[:, 3].round().long().clamp(0, self.num_cameras - 1)
            is_self = F.one_hot(self_idx, num_classes=self.num_cameras).bool()
            c_vis = (c_raw[..., -1] > 0.5) & ~is_self
            c_dist = (c_dx.square() + c_dy.square()).clamp_min(1e-12).sqrt()
            c_gap = c_dist - c_r - cam_r.unsqueeze(-1)
            c_mag = ((120.0 - c_gap).clamp_min(0.0) / 120.0).square() * 35.0
            c_mag = c_mag.masked_fill(~c_vis, 0.0)
            rep_c = torch.stack(
                ((-c_dx / c_dist * c_mag).sum(dim=-1), (-c_dy / c_dist * c_mag).sum(dim=-1)),
                dim=-1,
            )
            desired_move = desired_move + rep_c

        # 5) Boundary wall repulsion from own (self_x, self_y).
        wall = consts.TERRAIN_SIZE - cam_r
        bx_pos = ((80.0 - (wall - self_x)).clamp_min(0.0) / 80.0).square() * 30.0
        bx_neg = ((80.0 - (wall + self_x)).clamp_min(0.0) / 80.0).square() * 30.0
        by_pos = ((80.0 - (wall - self_y)).clamp_min(0.0) / 80.0).square() * 30.0
        by_neg = ((80.0 - (wall + self_y)).clamp_min(0.0) / 80.0).square() * 30.0
        desired_move = desired_move + torch.stack((bx_neg - bx_pos, by_neg - by_pos), dim=-1)

        # Clip desired movement norm before projecting to 5x5 discrete grid.
        mnorm = torch.linalg.vector_norm(desired_move, dim=-1, keepdim=True).clamp_min(1e-6)
        desired_move = desired_move * (self.camera_step_size / mnorm).clamp_max(1.0)

        # Project to nearest 5x5 discrete pan/zoom and 5x5 discrete movement actions.
        pz_scale = torch.tensor(
            [max(self.rotation_step, 1e-6), max(self.zooming_step, 1e-6)],
            device=x.device,
            dtype=x.dtype,
        )
        pz_err = ((self.pan_zoom_table.unsqueeze(0) - desired_pan_zoom.unsqueeze(1)) / pz_scale).square().sum(dim=-1)
        pz_idx = pz_err.argmin(dim=-1)

        mv_err = (self.movement_table.unsqueeze(0) - desired_move.unsqueeze(1)).square().sum(dim=-1)
        mv_idx = mv_err.argmin(dim=-1)

        return torch.stack((pz_idx, mv_idx), dim=-1).view(*leading, 2)


def evaluate_heuristic(
    config: str = 'MATE-4v8-9-mobile.yaml',
    episodes: int = 32,
    seed: int = 100800,
    device_str: str = 'auto',
    collision_stick_cost: float = 0.25,
    clearance_cost_weight: float = 0.10,
    clearance_safe_margin: float = 50.0,
    boundary_overflow_cost: float = 0.4,
    task_completion_bonus: float = 3.0,
) -> Dict[str, float]:
    device = torch.device(
        ('cuda' if torch.cuda.is_available() else 'cpu') if device_str == 'auto' else device_str
    )
    env = TorchMultiCamera(
        config,
        num_envs=episodes,
        device=device,
        seed=seed,
        include_state=False,
        collision_stick_cost=collision_stick_cost,
        clearance_cost_weight=clearance_cost_weight,
        clearance_safe_margin=clearance_safe_margin,
        boundary_overflow_cost=boundary_overflow_cost,
        task_completion_bonus=task_completion_bonus,
    )
    heuristic = Heuristic5x5Policy(
        env.num_cameras,
        env.env.num_targets,
        env.env.num_obstacles,
        rotation_step=float(env.env.config.camera_rotation_step),
        zooming_step=float(env.env.config.camera_zooming_step),
        camera_step_size=float(env.env.config.camera_step_size),
        device=device,
        dtype=env.env.dtype,
    )
    obs = env.reset()
    task_ret = torch.zeros(episodes, device=device)
    cost_ret = torch.zeros(episodes, device=device)
    obs_steps = torch.zeros(episodes, device=device)
    uav_steps = torch.zeros(episodes, device=device)
    uav_any = torch.zeros(episodes, device=device, dtype=torch.bool)
    obs_hits = torch.zeros(episodes, device=device)
    radii_sum = 0.0
    in_core_sum = 0.0
    fov_sum = 0.0
    fov46_sum = 0.0
    max_steps = env.env.max_episode_steps
    succ = cov = prog = 0.0

    with torch.no_grad():
        for step_idx in range(max_steps):
            act_idx = heuristic.act(obs)
            act = discrete_camera_actions(
                act_idx[..., 0],
                float(env.env.config.camera_rotation_step),
                float(env.env.config.camera_zooming_step),
                movement_actions=act_idx[..., 1],
                camera_step_size=float(env.env.config.camera_step_size),
                dtype=obs.dtype,
                validate=False,
            )
            obs, _, _, info = env.step(act)
            task_ret += info['task_rewards'].mean(dim=-1)
            cost_ret += info['agent_safety_cost'].mean(dim=-1)
            obs_steps += info['agent_collision_obstacle'].float().sum(dim=-1)
            uav_steps += info['agent_collision_inter_uav'].float().sum(dim=-1)
            uav_any |= info['collision_inter_uav']
            obs_hits += info['agent_obstacle_hit'].float().sum(dim=-1)
            r = torch.linalg.vector_norm(env.env.camera_location, dim=-1)
            radii_sum += float(r.mean())
            in_core_sum += float((r <= 600.0).float().mean())
            fov_sum += float(env.env.camera_viewing_angle.mean())
            fov46_sum += float((env.env.camera_viewing_angle <= 46.0).float().mean())
            if step_idx == max_steps - 1:
                succ = float(info['success_rate'].mean())
                cov = float(info['mean_coverage_rate'].mean())
                prog = float(info['tracking_progress'].mean())

    return {
        'net': float((task_ret - cost_ret).mean()),
        'task': float(task_ret.mean()),
        'cost': float(cost_ret.mean()),
        'succ': succ,
        'cov': cov,
        'prog': prog,
        'ag_obs': float((obs_steps / (max_steps * env.num_cameras)).mean()),
        'hits': float((obs_hits / env.num_cameras).mean()),
        'uav_ep': float(uav_any.float().mean()),
        'uav_st': float((uav_steps / (max_steps * env.num_cameras)).mean()),
        'mean_r': radii_sum / max_steps,
        'in_core_pct': 100.0 * in_core_sum / max_steps,
        'mean_fov': fov_sum / max_steps,
        'fov46_pct': 100.0 * fov46_sum / max_steps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Evaluate observation-only 5x5 APF heuristic baseline.')
    parser.add_argument('--config', default='MATE-4v8-9-mobile.yaml')
    parser.add_argument('--episodes', type=int, default=32)
    parser.add_argument('--seed', type=int, default=100800)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    stats = evaluate_heuristic(
        config=args.config, episodes=args.episodes, seed=args.seed, device_str=args.device
    )
    print(
        f"HEURISTIC_5x5 ({args.episodes}ep, seed={args.seed}): "
        f"net={stats['net']:.1f} task={stats['task']:.1f} cost={stats['cost']:.1f} "
        f"succ={stats['succ']:.3f} cov={stats['cov']:.3f} prog={stats['prog']:.3f} "
        f"ag_obs={stats['ag_obs']:.4f} hits={stats['hits']:.2f} "
        f"uav_ep={stats['uav_ep']:.3f} uav_st={stats['uav_st']:.4f} "
        f"mean_r={stats['mean_r']:.1f} in_core(<=600)={stats['in_core_pct']:.1f}% "
        f"mean_fov={stats['mean_fov']:.1f} fov<=46={stats['fov46_pct']:.1f}%"
    )


if __name__ == '__main__':
    main()
