"""Omniscient continuous-action upper-bound baseline for MATE-4v8-9-mobile.

Consumes true global environment state (all target positions, active tracking flags,
tracking progress Psi/Psi_m, obstacles, and teammates) and outputs continuous 4D camera
actions (delta_orientation, delta_viewing_angle, dx, dy) matching the reference Oracle
in ``analysis/replay_compare.html``.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict

import torch

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mate.geometry import clip_norm
from mate.multicamera import TorchMultiCamera


class OmniscientOraclePolicy:
    """Global-state sequential greedy assignment + APF upper-bound policy."""

    def __init__(
        self,
        *,
        active_weight: float = 5000.0,
        progress_weight: float = 1000.0,
        fov_switch_dist: float = 450.0,
        fov_far: float = 45.0,
        fov_near: float = 70.0,
        standoff_dist: float = 200.0,
        repulsion_margin: float = 80.0,
        repulsion_gain: float = 25.0,
    ) -> None:
        self.active_weight = float(active_weight)
        self.progress_weight = float(progress_weight)
        self.fov_switch_dist = float(fov_switch_dist)
        self.fov_far = float(fov_far)
        self.fov_near = float(fov_near)
        self.standoff_dist = float(standoff_dist)
        self.repulsion_margin = float(repulsion_margin)
        self.repulsion_gain = float(repulsion_gain)

    @torch.no_grad()
    def act(self, env: TorchMultiCamera) -> torch.Tensor:
        """Compute continuous 4D camera actions [B, C, 4] from true global state."""
        base = env.env
        batch = base.num_envs
        num_c = base.num_cameras
        num_t = base.num_targets
        device = base.device
        dtype = base.dtype

        c_loc = base.camera_location
        c_ori = base.camera_orientation
        c_fov = base.camera_viewing_angle
        t_loc = base.target_location
        t_act = base.active_tracking_tasks.to(dtype)
        t_prog = (
            base.consecutive_tracked_steps.to(dtype)
            / max(float(base.checking_step_threshold), 1.0)
        ).clamp(0.0, 1.0)

        cam_r = float(base.config.camera_radius)
        rot_step = float(base.config.camera_rotation_step)
        zoom_step = float(base.config.camera_zooming_step)
        move_step = float(base.config.camera_step_size)

        rel_ct = t_loc.unsqueeze(1) - c_loc.unsqueeze(2)
        dist_ct = torch.linalg.vector_norm(rel_ct, dim=-1)
        score = (
            t_act.unsqueeze(1) * self.active_weight
            + (t_act * t_prog).unsqueeze(1) * self.progress_weight
            - dist_ct
        )

        # Sequential greedy unique assignment; allow reuse only if num_cameras > num_targets.
        b_idx = torch.arange(batch, device=device)
        used = torch.zeros(batch, num_t, dtype=torch.bool, device=device)
        assigned = torch.zeros(batch, num_c, dtype=torch.int64, device=device)
        for ci in range(num_c):
            available = ~used
            has_unused = available.any(dim=-1, keepdim=True)
            eff_mask = available | ~has_unused
            sc_i = score[:, ci].masked_fill(~eff_mask, -1e9)
            best_t = sc_i.argmax(dim=-1)
            assigned[:, ci] = best_t
            used[b_idx, best_t] = True

        sel_t = t_loc[b_idx.unsqueeze(1), assigned]
        vec = sel_t - c_loc
        dist = torch.linalg.vector_norm(vec, dim=-1).clamp_min(1e-6)

        tgt_ori = torch.atan2(vec[..., 1], vec[..., 0]) * (180.0 / math.pi)
        d_ori = ((tgt_ori - c_ori + 180.0) % 360.0 - 180.0).clamp(-rot_step, rot_step)
        desired_fov = torch.where(
            dist > self.fov_switch_dist,
            torch.full_like(c_fov, self.fov_far),
            torch.full_like(c_fov, self.fov_near),
        )
        d_zoom = (desired_fov - c_fov).clamp(-zoom_step, zoom_step)

        speed = (dist - self.standoff_dist).clamp(0.0, move_step)
        move = (vec / dist.unsqueeze(-1)) * speed.unsqueeze(-1)

        if base.num_obstacles > 0:
            rel_co = c_loc.unsqueeze(2) - base.obstacle_location.unsqueeze(1)
            dist_co = torch.linalg.vector_norm(rel_co, dim=-1).clamp_min(1e-6)
            gap_co = dist_co - base.obstacle_radius.unsqueeze(1) - cam_r
            mag_co = (
                self.repulsion_gain
                * ((self.repulsion_margin - gap_co).clamp_min(0.0) / self.repulsion_margin)
            )
            move = move + (mag_co.unsqueeze(-1) * (rel_co / dist_co.unsqueeze(-1))).sum(dim=2)

        if num_c > 1:
            rel_cc = c_loc.unsqueeze(2) - c_loc.unsqueeze(1)
            dist_cc = torch.linalg.vector_norm(rel_cc, dim=-1).clamp_min(1e-6)
            gap_cc = dist_cc - 2.0 * cam_r
            eye = torch.eye(num_c, dtype=torch.bool, device=device).unsqueeze(0)
            mag_cc = (
                self.repulsion_gain
                * ((self.repulsion_margin - gap_cc).clamp_min(0.0) / self.repulsion_margin)
            ).masked_fill(eye, 0.0)
            move = move + (mag_cc.unsqueeze(-1) * (rel_cc / dist_cc.unsqueeze(-1))).sum(dim=2)

        move = clip_norm(move, torch.full((batch, num_c), move_step, device=device, dtype=dtype))
        return torch.cat((d_ori.unsqueeze(-1), d_zoom.unsqueeze(-1), move), dim=-1)


def evaluate_oracle(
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
    oracle = OmniscientOraclePolicy()
    env.reset()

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
            act = oracle.act(env)
            _, _, _, info = env.step(act)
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
    parser = argparse.ArgumentParser(
        description='Evaluate omniscient continuous-action upper-bound Oracle baseline.'
    )
    parser.add_argument('--config', default='MATE-4v8-9-mobile.yaml')
    parser.add_argument('--episodes', type=int, default=32)
    parser.add_argument('--seed', type=int, default=100800)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    stats = evaluate_oracle(
        config=args.config, episodes=args.episodes, seed=args.seed, device_str=args.device
    )
    print(
        f"OMNISCIENT_ORACLE ({args.episodes}ep, seed={args.seed}): "
        f"net={stats['net']:.1f} task={stats['task']:.1f} cost={stats['cost']:.1f} "
        f"succ={stats['succ']:.3f} cov={stats['cov']:.3f} prog={stats['prog']:.3f} "
        f"ag_obs={stats['ag_obs']:.4f} hits={stats['hits']:.2f} "
        f"uav_ep={stats['uav_ep']:.3f} uav_st={stats['uav_st']:.4f} "
        f"mean_r={stats['mean_r']:.1f} in_core(<=600)={stats['in_core_pct']:.1f}% "
        f"mean_fov={stats['mean_fov']:.1f} fov<=46={stats['fov46_pct']:.1f}%"
    )


if __name__ == '__main__':
    main()
