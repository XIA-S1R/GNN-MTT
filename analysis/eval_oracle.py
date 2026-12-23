"""Omniscient continuous-action upper-bound baseline (ORACLE_V2) for MATE-4v8-9-mobile.

Consumes true global environment state (all target positions, 1-step target velocity lead,
active tracking flags, tracking progress Psi/Psi_m, obstacle line-of-sight occlusion, and
teammates), performs global max-bid 1-to-1 active-target auction + coordinated 4-quadrant
idle anchor dispatch, uses narrow max-reach FOV with opportunistic double-target widening,
and applies APF avoidance with tangential obstacle swirl and boundary margin repulsion.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, Optional

import torch

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mate import constants as consts
from mate.geometry import clip_norm, occluded_ray_length
from mate.multicamera import TorchMultiCamera


class OmniscientOraclePolicy:
    """Global-state LOS-aware auction + velocity-lead + quadrant-dispatch upper-bound policy."""

    def __init__(
        self,
        *,
        base_bid: float = 2500.0,
        progress_weight: float = 1600.0,
        los_bonus: float = 350.0,
        standoff_dist: float = 200.0,
        patrol_radius: float = 430.0,
        patrol_orbit_speed: float = 10.0,
        opp_wide: bool = True,
        max_target_speed: float = 25.0,
    ) -> None:
        self.base_bid = float(base_bid)
        self.progress_weight = float(progress_weight)
        self.los_bonus = float(los_bonus)
        self.standoff_dist = float(standoff_dist)
        self.patrol_radius = float(patrol_radius)
        self.patrol_orbit_speed = float(patrol_orbit_speed)
        self.opp_wide = bool(opp_wide)
        self.max_target_speed = float(max_target_speed)
        self.last_assigned: Optional[torch.Tensor] = None
        self._prev_t_loc: Optional[torch.Tensor] = None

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
        t_act = base.active_tracking_tasks
        t_prog = (
            base.consecutive_tracked_steps.to(dtype)
            / max(float(base.checking_step_threshold), 1.0)
        ).clamp(0.0, 1.0)

        cam_r = float(base.config.camera_radius)
        rot_step = float(base.config.camera_rotation_step)
        zoom_step = float(base.config.camera_zooming_step)
        move_step = float(base.config.camera_step_size)
        max_sr = float(base.config.camera_max_sight_range)
        min_fov = float(base.config.camera_min_viewing_angle)
        boundary = consts.TERRAIN_SIZE - cam_r

        # True 1-step target velocity lead (zeroed on episode reset rows).
        reset_rows = base.episode_step == 0
        if self._prev_t_loc is None or self._prev_t_loc.shape != t_loc.shape:
            t_vel = torch.zeros_like(t_loc)
        else:
            raw_v = t_loc - self._prev_t_loc
            t_vel = clip_norm(
                raw_v, torch.full((batch, num_t), self.max_target_speed, device=device, dtype=dtype)
            )
            t_vel = torch.where(reset_rows.view(batch, 1, 1), torch.zeros_like(t_vel), t_vel)
        self._prev_t_loc = t_loc.clone()
        lead_t = (t_loc + t_vel).clamp(-consts.TERRAIN_SIZE, consts.TERRAIN_SIZE)

        rel_ct = lead_t.unsqueeze(1) - c_loc.unsqueeze(2)  # [B, C, T, 2]
        dist_ct = torch.linalg.vector_norm(rel_ct, dim=-1).clamp_min(1e-6)

        # True obstacle line-of-sight bonus so unoccluded cameras win bids.
        if base.num_obstacles > 0 and self.los_bonus > 0.0:
            dirs = rel_ct / dist_ct.unsqueeze(-1)
            ray_len = occluded_ray_length(
                c_loc, dirs, base.obstacle_location, base.obstacle_radius, max_sr
            )
            has_los = (dist_ct <= ray_len + 1.0) & (dist_ct <= max_sr * 1.15)
        else:
            has_los = torch.ones((batch, num_c, num_t), dtype=torch.bool, device=device)

        bids = (
            self.base_bid
            + self.progress_weight * t_prog.unsqueeze(1)
            + self.los_bonus * has_los.to(dtype)
            - dist_ct
        )
        bids = bids.masked_fill(~t_act.unsqueeze(1), -1e9)

        # Global max-bid 1-to-1 active-target auction (never assigns completed carts).
        b_vec = torch.arange(batch, device=device)
        assigned_t = torch.full((batch, num_c), -1, dtype=torch.int64, device=device)
        used_c = torch.zeros(batch, num_c, dtype=torch.bool, device=device)
        used_t = torch.zeros(batch, num_t, dtype=torch.bool, device=device)
        for _ in range(min(num_c, num_t)):
            avail = (~used_c.unsqueeze(2)) & (~used_t.unsqueeze(1)) & t_act.unsqueeze(1)
            masked_bids = bids.masked_fill(~avail, -1e9).view(batch, -1)
            best_val, best_flat = masked_bids.max(dim=-1)
            valid_round = best_val > -1e8
            if not bool(valid_round.any()):
                break
            pick_c = best_flat // num_t
            pick_t = best_flat % num_t
            assigned_t[b_vec[valid_round], pick_c[valid_round]] = pick_t[valid_round]
            used_c[b_vec[valid_round], pick_c[valid_round]] = True
            used_t[b_vec[valid_round], pick_t[valid_round]] = True

        has_task = assigned_t >= 0
        safe_t = assigned_t.clamp_min(0)
        self.last_assigned = torch.where(has_task, assigned_t, dist_ct.argmin(dim=-1)).detach().clone()

        c_idx = torch.arange(num_c, device=device).unsqueeze(0)
        sel_rel = rel_ct[b_vec.unsqueeze(1), c_idx, safe_t]
        sel_dist = torch.linalg.vector_norm(sel_rel, dim=-1).clamp_min(1e-6)

        tgt_ori = torch.atan2(sel_rel[..., 1], sel_rel[..., 0]) * (180.0 / math.pi)
        d_ori_trk = ((tgt_ori - c_ori + 180.0) % 360.0 - 180.0).clamp(-rot_step, rot_step)
        des_fov = torch.full_like(c_fov, min_fov)
        if self.opp_wide:
            # Opportunistically widen to 68 deg only if primary target is close and a second
            # active target fits cleanly inside the widened cone.
            t_ori_all = torch.atan2(rel_ct[..., 1], rel_ct[..., 0]) * (180.0 / math.pi)
            ang_to_prim = ((t_ori_all - tgt_ori.unsqueeze(-1) + 180.0) % 360.0 - 180.0).abs()
            t_range = torch.arange(num_t, device=device).view(1, 1, num_t)
            other_act = t_act.unsqueeze(1) & (t_range != safe_t.unsqueeze(-1))
            can_double = (
                (sel_dist < 360.0).unsqueeze(-1)
                & other_act
                & (dist_ct < 500.0)
                & (ang_to_prim <= 33.0)
            )
            des_fov = torch.where(can_double.any(dim=-1), torch.full_like(c_fov, 68.0), des_fov)
        d_zoom_trk = (des_fov - c_fov).clamp(-zoom_step, zoom_step)

        # Coordinated 4-quadrant anchor dispatch for idle UAVs.
        q_pts = torch.tensor(
            [[1.0, 1.0], [1.0, -1.0], [-1.0, -1.0], [-1.0, 1.0]],
            device=device,
            dtype=dtype,
        ) * self.patrol_radius
        ass_pos = torch.where(
            has_task.unsqueeze(-1),
            lead_t[b_vec.unsqueeze(1), safe_t],
            torch.full((batch, num_c, 2), 9999.0, device=device, dtype=dtype),
        )
        q_occ = (
            torch.linalg.vector_norm(ass_pos.unsqueeze(2) - q_pts.view(1, 1, 4, 2), dim=-1) < 480.0
        ).any(dim=1)
        dist_cq = torch.linalg.vector_norm(c_loc.unsqueeze(2) - q_pts.view(1, 1, 4, 2), dim=-1)
        q_bids = -dist_cq - 600.0 * q_occ.unsqueeze(1).to(dtype)
        assigned_q = dist_cq.argmin(dim=-1)
        used_idle_c = has_task.clone()
        used_q = torch.zeros(batch, 4, device=device, dtype=torch.bool)
        for _ in range(min(num_c, 4)):
            av_q = (~used_idle_c.unsqueeze(2)) & (~used_q.unsqueeze(1))
            mq = q_bids.masked_fill(~av_q, -1e9).view(batch, -1)
            bv, bf = mq.max(dim=-1)
            vr = bv > -1e8
            if not bool(vr.any()):
                break
            pick_c = bf // 4
            pick_q = bf % 4
            assigned_q[b_vec[vr], pick_c[vr]] = pick_q[vr]
            used_idle_c[b_vec[vr], pick_c[vr]] = True
            used_q[b_vec[vr], pick_q[vr]] = True

        anc = q_pts[assigned_q]
        to_anc = anc - c_loc
        d_anc = torch.linalg.vector_norm(to_anc, dim=-1, keepdim=True).clamp_min(1e-6)
        r_norm = torch.linalg.vector_norm(c_loc, dim=-1, keepdim=True).clamp_min(1e-6)
        tang = torch.stack((-c_loc[..., 1], c_loc[..., 0]), dim=-1) / r_norm
        mv_pat = clip_norm(
            (to_anc / d_anc) * (d_anc - 40.0).clamp(0.0, move_step)
            + tang * (self.patrol_orbit_speed * (1.0 - d_anc / 220.0).clamp(0.0, 1.0)),
            torch.full((batch, num_c), move_step, device=device, dtype=dtype),
        )
        speed = (sel_dist - self.standoff_dist).clamp(0.0, move_step)
        mv_trk = (sel_rel / sel_dist.unsqueeze(-1)) * speed.unsqueeze(-1)
        move = torch.where(has_task.unsqueeze(-1), mv_trk, mv_pat)

        d_ori = torch.where(has_task, d_ori_trk, torch.full_like(d_ori_trk, rot_step))
        d_zoom = torch.where(has_task, d_zoom_trk, (min_fov - c_fov).clamp(-zoom_step, zoom_step))

        # APF avoidance: obstacle repulsion + head-on tangential swirl, teammate, and boundary.
        if base.num_obstacles > 0:
            rel_co = c_loc.unsqueeze(2) - base.obstacle_location.unsqueeze(1)
            dist_co = torch.linalg.vector_norm(rel_co, dim=-1).clamp_min(1e-6)
            gap_co = dist_co - base.obstacle_radius.unsqueeze(1) - cam_r
            prof_co = (100.0 - gap_co).clamp_min(0.0) / 100.0
            nx, ny = rel_co[..., 0] / dist_co, rel_co[..., 1] / dist_co
            mv_norm = torch.linalg.vector_norm(move, dim=-1, keepdim=True).clamp_min(1e-6)
            mv_dir = move / mv_norm
            head_on = -(mv_dir[..., 0].unsqueeze(-1) * nx + mv_dir[..., 1].unsqueeze(-1) * ny)
            near_block = (gap_co < 80.0) & (head_on > 0.55)
            cross = mv_dir[..., 0].unsqueeze(-1) * ny - mv_dir[..., 1].unsqueeze(-1) * nx
            side = torch.where(cross >= 0.0, torch.ones_like(cross), -torch.ones_like(cross))
            swirl = prof_co * 18.0 * near_block.to(dtype)
            rep_ox = (nx * prof_co.square() * 38.0 - ny * side * swirl).sum(dim=-1)
            rep_oy = (ny * prof_co.square() * 38.0 + nx * side * swirl).sum(dim=-1)
            move = move + torch.stack((rep_ox, rep_oy), dim=-1)

        if num_c > 1:
            rel_cc = c_loc.unsqueeze(2) - c_loc.unsqueeze(1)
            dist_cc = torch.linalg.vector_norm(rel_cc, dim=-1).clamp_min(1e-6)
            gap_cc = dist_cc - 2.0 * cam_r
            eye = torch.eye(num_c, dtype=torch.bool, device=device).unsqueeze(0)
            mag_cc = (((120.0 - gap_cc).clamp_min(0.0) / 120.0).square() * 40.0).masked_fill(
                eye, 0.0
            )
            move = move + (mag_cc.unsqueeze(-1) * (rel_cc / dist_cc.unsqueeze(-1))).sum(dim=2)

        bx_pos = ((70.0 - (boundary - c_loc[..., 0])).clamp_min(0.0) / 70.0).square() * 30.0
        bx_neg = ((70.0 - (boundary + c_loc[..., 0])).clamp_min(0.0) / 70.0).square() * 30.0
        by_pos = ((70.0 - (boundary - c_loc[..., 1])).clamp_min(0.0) / 70.0).square() * 30.0
        by_neg = ((70.0 - (boundary + c_loc[..., 1])).clamp_min(0.0) / 70.0).square() * 30.0
        move = clip_norm(
            move + torch.stack((bx_neg - bx_pos, by_neg - by_pos), dim=-1),
            torch.full((batch, num_c), move_step, device=device, dtype=dtype),
        )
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
    base = env.env
    base.auto_reset = False
    oracle = OmniscientOraclePolicy()
    env.reset()

    boundary = consts.TERRAIN_SIZE - float(base.config.camera_radius)
    task_ret = torch.zeros(episodes, device=device)
    pbrs80_ret = torch.zeros(episodes, device=device)
    cost_ret = torch.zeros(episodes, device=device)
    cost_bnd08 = torch.zeros(episodes, device=device)
    obs_steps = torch.zeros(episodes, device=device)
    uav_steps = torch.zeros(episodes, device=device)
    uav_any = torch.zeros(episodes, device=device, dtype=torch.bool)
    obs_hits = torch.zeros(episodes, device=device)
    radii_sum = 0.0
    in_core_sum = 0.0
    fov_sum = 0.0
    fov46_sum = 0.0
    max_steps = base.max_episode_steps
    succ = raw_succ = cov = prog = 0.0

    def phi80() -> torch.Tensor:
        p = (
            base.consecutive_tracked_steps.float()
            / max(float(base.checking_step_threshold), 1.0)
        ).clamp(0.0, 1.0)
        return 40.0 * torch.where(base.active_tracking_tasks, p, torch.zeros_like(p)).sum(dim=-1)

    with torch.no_grad():
        for step_idx in range(max_steps):
            prev_phi = phi80()
            prev_succ = base.successful_task_count.clone()
            act = oracle.act(env)
            _, _, _, info = env.step(act)
            task_ret += info['task_rewards'].mean(dim=-1)
            d_succ = (base.successful_task_count - prev_succ).float()
            pbrs80_ret += 80.0 * d_succ + 0.99 * phi80() - prev_phi
            c_o = info['agent_safety_cost'].mean(dim=-1)
            cost_ret += c_o
            bnd_gap = (boundary - base.camera_location.abs()).amin(dim=-1).clamp_min(0.0)
            bnd_clr = (0.15 * (1.0 - bnd_gap / 60.0).clamp_min(0.0).square()).mean(dim=-1)
            bnd_ovf_04 = (info['agent_boundary_cost'].mean(dim=-1) - bnd_clr).clamp_min(0.0)
            cost_bnd08 += c_o + bnd_ovf_04
            obs_steps += info['agent_collision_obstacle'].float().sum(dim=-1)
            uav_steps += info['agent_collision_inter_uav'].float().sum(dim=-1)
            uav_any |= info['collision_inter_uav']
            obs_hits += info['agent_obstacle_hit'].float().sum(dim=-1)
            r = torch.linalg.vector_norm(base.camera_location, dim=-1)
            radii_sum += float(r.mean())
            in_core_sum += float((r <= 600.0).float().mean())
            fov_sum += float(base.camera_viewing_angle.mean())
            fov46_sum += float((base.camera_viewing_angle <= 46.0).float().mean())
            if step_idx == max_steps - 1:
                succ = float(info['success_rate'].mean())
                raw_succ = float(info['raw_success_rate'].mean())
                cov = float(info['mean_coverage_rate'].mean())
                prog = float(info['tracking_progress'].mean())

    return {
        'net': float((task_ret - cost_ret).mean()),
        'task': float(task_ret.mean()),
        'cost': float(cost_ret.mean()),
        'pbrs80': float((pbrs80_ret - cost_bnd08).mean()),
        'succ': succ,
        'raw_succ': raw_succ,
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
        description='Evaluate omniscient continuous-action upper-bound Oracle baseline (ORACLE_V2).'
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
        f"OMNISCIENT_ORACLE ({args.config}, {args.episodes}ep, seed={args.seed}): "
        f"net={stats['net']:.1f} task={stats['task']:.1f} cost={stats['cost']:.1f} "
        f"pbrs80={stats['pbrs80']:.1f} succ={stats['succ']:.3f} raw={stats['raw_succ']:.3f} "
        f"cov={stats['cov']:.3f} prog={stats['prog']:.3f} "
        f"ag_obs={stats['ag_obs']:.4f} hits={stats['hits']:.2f} "
        f"uav_ep={stats['uav_ep']:.3f} uav_st={stats['uav_st']:.4f} "
        f"mean_r={stats['mean_r']:.1f} in_core(<=600)={stats['in_core_pct']:.1f}% "
        f"mean_fov={stats['mean_fov']:.1f} fov<=46={stats['fov46_pct']:.1f}%"
    )


if __name__ == '__main__':
    main()
