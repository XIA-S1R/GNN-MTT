from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import torch


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from mate import constants
from mate.algorithms.actions import discrete_camera_actions
from mate.algorithms.model import CommunicationPolicy
from mate.env import (
    BOUNDARY_CLEARANCE_WEIGHT,
    BOUNDARY_OVERFLOW_COST,
    BOUNDARY_SAFE_MARGIN,
    CLEARANCE_COST_WEIGHT,
    CLEARANCE_SAFE_MARGIN,
    COLLISION_HIT_COST,
    COLLISION_STICK_COST,
    HIDE_OBS_PROGRESS,
    PBRS_ALPHA,
    PBRS_BLEND,
    PBRS_BONUS,
    PBRS_GAMMA,
    PBRS_REWARD,
    TASK_COMPLETION_BONUS,
    TASK_LOCAL_WEIGHT,
    TRACKING_BASE_REWARD,
    TRACKING_PROGRESS_REWARD,
)
from mate.multicamera import TorchMultiCamera

SAFETY_DEFAULTS = {
    'collision_hit_cost': COLLISION_HIT_COST,
    'collision_stick_cost': COLLISION_STICK_COST,
    'clearance_cost_weight': CLEARANCE_COST_WEIGHT,
    'clearance_safe_margin': CLEARANCE_SAFE_MARGIN,
    'boundary_overflow_cost': BOUNDARY_OVERFLOW_COST,
    'boundary_clearance_weight': BOUNDARY_CLEARANCE_WEIGHT,
    'boundary_safe_margin': BOUNDARY_SAFE_MARGIN,
    'task_completion_bonus': TASK_COMPLETION_BONUS,
    'tracking_base_reward': TRACKING_BASE_REWARD,
    'tracking_progress_reward': TRACKING_PROGRESS_REWARD,
    'pbrs_reward': PBRS_REWARD,
    'pbrs_bonus': PBRS_BONUS,
    'pbrs_alpha': PBRS_ALPHA,
    'pbrs_gamma': PBRS_GAMMA,
    'pbrs_blend': PBRS_BLEND,
    'task_local_weight': TASK_LOCAL_WEIGHT,
    'hide_obs_progress': HIDE_OBS_PROGRESS,
}


def as_list(tensor: torch.Tensor):
    return tensor.detach().cpu().tolist()


def collect(checkpoint_path: Path, episodes: int, num_envs: int, seed: int, device: str):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    run_args = checkpoint.get("arguments", {})
    config = run_args.get("config", "MATE-4v8-9.yaml")
    # Replay has to use the same safety costs the policy was trained with, otherwise the
    # returns it reports are not comparable to the training curves.
    safety_kwargs = {
        key: bool(run_args.get(key, default)) if isinstance(default, bool) else float(run_args.get(key, default))
        for key, default in SAFETY_DEFAULTS.items()
    }
    env = TorchMultiCamera(
        config, num_envs=num_envs, device=device, seed=seed, include_state=False, **safety_kwargs
    )
    env.env.auto_reset = False
    observation = env.reset()
    encoder_type = run_args.get("encoder_type")
    if encoder_type is None:
        encoder_type = "entity" if any(k.startswith("observation_encoder.self_mlp") for k in checkpoint["policy"]) else "mlp"
    entity_layout = (
        (env.num_cameras, env.env.num_targets, env.env.num_obstacles)
        if encoder_type == "entity"
        else None
    )
    policy_state = checkpoint["policy"]
    hidden_dim = (
        int(policy_state["gru.weight_hh_l0"].shape[1])
        if "gru.weight_hh_l0" in policy_state
        else int(run_args.get("hidden_dim", 128))
    )
    gat_dim = (
        int(policy_state["gat.proj_value.weight"].shape[0])
        if "gat.proj_value.weight" in policy_state
        else int(run_args.get("gat_dim", 256))
    )
    factorized_actions = (
        int(policy_state["policy_head.weight"].shape[0]) != 25
        if "policy_head.weight" in policy_state
        else (run_args.get("action_head_mode", "joint") == "factorized")
    )
    use_edge_geo = 'message_aggregator.edge_key.weight' in policy_state
    fusion_mode = 'rezero' if 'comm_alpha' in policy_state else 'legacy'
    use_comm_memory = 'comm_mem_gate.weight' in policy_state
    comm_x_norm_mode = 'layernorm' if 'comm_x_norm.weight' in policy_state else 'soft_rms'
    policy = CommunicationPolicy(
        env.observation_dim,
        hidden_dim=hidden_dim,
        gat_dim=gat_dim,
        entity_layout=entity_layout,
        factorized_actions=factorized_actions,
        comm_agg=run_args.get("comm_agg", "attention"),
        use_edge_geo=use_edge_geo,
        fusion_mode=fusion_mode,
        use_comm_memory=use_comm_memory,
        comm_x_norm_mode=comm_x_norm_mode,
        terrain_size=env.env.terrain_size,
    ).to(device)
    policy.load_state_dict(policy_state)
    graph_mode = run_args.get("graph_mode", "learned")
    policy.scheduler.force_zero_graph = graph_mode == "zero"
    policy.scheduler.freeze_full_graph = graph_mode == "full"
    policy.scheduler.static_mode = graph_mode if graph_mode in ("knn", "random") else None
    policy.scheduler.static_density = float(run_args.get("fixed_graph_density", 0.33))
    policy.eval()

    batch, agents = env.num_envs, env.num_cameras
    hidden = policy.initial_hidden(batch, agents, device=device, dtype=observation.dtype)
    previous_done = torch.zeros(batch, device=device, dtype=torch.bool)
    episode_returns = torch.zeros(batch, device=device, dtype=observation.dtype)
    episode_task_returns = torch.zeros_like(episode_returns)
    episode_safety_costs = torch.zeros_like(episode_returns)
    episode_lengths = torch.zeros(batch, device=device, dtype=torch.int64)
    contact_any = torch.zeros(batch, device=device, dtype=torch.bool)
    obstacle_any = torch.zeros(batch, device=device, dtype=torch.bool)
    inter_uav_any = torch.zeros(batch, device=device, dtype=torch.bool)
    boundary_any = torch.zeros(batch, device=device, dtype=torch.bool)
    contact_steps = torch.zeros(batch, device=device, dtype=torch.int64)
    records: list[dict] = []

    def new_episode(row: int, episode_id: int):
        return {
            "episode": episode_id,
            "positions": [as_list(env.env.camera_location[row])],
            "targets": [as_list(env.env.target_location[row])],
            "obstacle_xy": as_list(env.env.obstacle_location[row]),
            "obstacle_radii": as_list(env.env.obstacle_radius[row]),
            "movement_actions": [],
            "pan_zoom_actions": [],
            "delta_xy": [],
            "rewards": [],
            "task_rewards": [],
            "safety_costs": [],
            "entropy_movement": [],
            "entropy_pan_zoom": [],
            "graph_density": [],
        }

    episode_id_by_row = [i for i in range(batch)]
    current = [new_episode(i, i) for i in range(batch)]
    episode_returns.zero_()
    episode_lengths.zero_()
    max_vector_steps = 600 * (math.ceil(episodes / batch) + 1)

    with torch.no_grad():
        for _ in range(max_vector_steps):
            output = policy(
                observation,
                hidden,
                reset_mask=previous_done,
                deterministic=True,
            )
            camera_action = discrete_camera_actions(
                output.action[..., 0],
                float(env.env.config.camera_rotation_step),
                float(env.env.config.camera_zooming_step),
                movement_actions=output.action[..., 1],
                camera_step_size=float(env.env.config.camera_step_size),
                dtype=observation.dtype,
                validate=False,
            )
            next_observation, reward, done, info = env.step(camera_action)
            episode_returns += reward.mean(dim=-1)
            episode_task_returns += info["task_rewards"].mean(dim=-1)
            episode_safety_costs += info["agent_safety_cost"].mean(dim=-1)
            episode_lengths += 1
            contact_any |= info["collision"]
            contact_steps += info["collision"].to(torch.int64)
            obstacle_any |= info["collision_obstacle"]
            inter_uav_any |= info["collision_inter_uav"]
            boundary_any |= info["boundary_crossing"]
            distributions = torch.distributions.Categorical(logits=output.logits)
            entropies = distributions.entropy()

            for row in range(batch):
                record = current[row]
                record["movement_actions"].append(as_list(output.action[row, :, 1]))
                record["pan_zoom_actions"].append(as_list(output.action[row, :, 0]))
                record["delta_xy"].append(as_list(camera_action[row, :, 2:4]))
                record["positions"].append(as_list(env.env.camera_location[row]))
                record["targets"].append(as_list(env.env.target_location[row]))
                record["rewards"].append(float(reward[row].mean()))
                record["task_rewards"].append(float(info["task_rewards"][row].mean()))
                record["safety_costs"].append(float(info["agent_safety_cost"][row].mean()))
                record["entropy_pan_zoom"].append(float(entropies[row, :, 0].mean()))
                record["entropy_movement"].append(float(entropies[row, :, 1].mean()))
                record["graph_density"].append(float(output.graph_density[row]))

            done_rows = done[:, 0].bool()
            for row in done_rows.nonzero(as_tuple=False).flatten().tolist():
                record = current[row]
                record.update(
                    {
                        "return": float(episode_returns[row]),
                        "task_return": float(episode_task_returns[row]),
                        "safety_cost": float(episode_safety_costs[row]),
                        "length": int(episode_lengths[row]),
                        "collision": bool(contact_any[row]),
                        "collision_obstacle": bool(obstacle_any[row]),
                        "collision_inter_uav": bool(inter_uav_any[row]),
                        "boundary_crossing": bool(boundary_any[row]),
                        "contact_steps": int(contact_steps[row]),
                        "terminated": bool(info["terminated"][row]),
                        "collision_step": int(info["collision_step"][row]),
                        "collision_count": int(info["collision_count"][row]),
                        "mean_coverage_rate": float(info["mean_coverage_rate"][row]),
                        "instant_coverage_rate": float(info["instant_coverage_rate"][row]),
                        "success_rate": float(info["success_rate"][row]),
                        "tracking_progress": float(info["tracking_progress"][row]),
                    }
                )
                records.append(record)
                episode_returns[row] = 0.0
                episode_task_returns[row] = 0.0
                episode_safety_costs[row] = 0.0
                episode_lengths[row] = 0
                contact_any[row] = False
                obstacle_any[row] = False
                inter_uav_any[row] = False
                boundary_any[row] = False
                contact_steps[row] = 0
                episode_id_by_row[row] = max(episode_id_by_row) + 1

            if len(records) >= episodes:
                break

            if bool(done_rows.any()):
                rows = done_rows.nonzero(as_tuple=False).flatten()
                env.env._reset_rows(rows)
                env.opponent.reset(rows)
                fresh_camera, _ = env.env._observe(rows)
                fresh_obs = env.observation_pipeline(fresh_camera)
                next_observation = next_observation.index_copy(0, rows, fresh_obs)
                for row in rows.tolist():
                    current[row] = new_episode(row, episode_id_by_row[row])

            observation = next_observation
            hidden = output.next_hidden
            previous_done = done.any(dim=-1)

    records = records[:episodes]
    if len(records) != episodes:
        raise RuntimeError(f"Collected {len(records)} of {episodes} requested episodes.")
    cfg = env.env.config
    return {
        "checkpoint": str(checkpoint_path),
        "checkpoint_iteration": int(checkpoint.get("iteration", -1)),
        "seed": seed,
        "episodes": episodes,
        "num_envs": batch,
        "camera_radius": float(cfg.camera_radius),
        "camera_step_size": float(cfg.camera_step_size),
        "terrain_size": float(constants.TERRAIN_SIZE),
        "records": records,
    }


def summarize(data: dict) -> dict:
    records = data["records"]
    action_stats = {}
    for key in ("pan_zoom_actions", "movement_actions"):
        counts = Counter(
            int(action)
            for ep in records
            for step in ep[key]
            for action in step
        )
        total = sum(counts.values())
        action_stats[key] = {
            "unique": len(counts),
            "mode_action": counts.most_common(1)[0][0],
            "mode_share": counts.most_common(1)[0][1] / max(total, 1),
            "histogram": {str(k): v for k, v in sorted(counts.items())},
        }

    per_agent = []
    for agent in range(len(records[0]["positions"][0])):
        moves = [int(step[agent]) for ep in records for step in ep["movement_actions"]]
        counts = Counter(moves)
        per_agent.append(
            {
                "agent": agent + 1,
                "unique_movement_actions": len(counts),
                "movement_mode": counts.most_common(1)[0][0],
                "movement_mode_share": counts.most_common(1)[0][1] / len(moves),
                "nonzero_action_rate": sum(x != 12 for x in moves) / len(moves),
                "mean_path_length": sum(
                    math.dist(p0[agent], p1[agent])
                    for ep in records
                    for p0, p1 in zip(ep["positions"], ep["positions"][1:])
                ) / len(records),
            }
        )

    return {
        "checkpoint_iteration": data["checkpoint_iteration"],
        "episodes": len(records),
        "mean_return": sum(ep["return"] for ep in records) / len(records),
        "mean_task_return": sum(ep["task_return"] for ep in records) / len(records),
        "mean_safety_cost": sum(ep["safety_cost"] for ep in records) / len(records),
        "std_return": (
            sum((ep["return"] - sum(x["return"] for x in records) / len(records)) ** 2 for ep in records)
            / max(len(records) - 1, 1)
        ) ** 0.5,
        "mean_length": sum(ep["length"] for ep in records) / len(records),
        "collision_rate": sum(ep["collision"] for ep in records) / len(records),
        "obstacle_collision_rate": sum(ep["collision_obstacle"] for ep in records) / len(records),
        "inter_uav_collision_rate": sum(ep["collision_inter_uav"] for ep in records) / len(records),
        "boundary_crossing_rate": sum(ep["boundary_crossing"] for ep in records) / len(records),
        "mean_contact_steps": sum(ep["contact_steps"] for ep in records) / len(records),
        "termination_rate": sum(ep["terminated"] for ep in records) / len(records),
        "mean_coverage_rate": sum(ep["mean_coverage_rate"] for ep in records) / len(records),
        "mean_instant_coverage_rate": sum(ep["instant_coverage_rate"] for ep in records) / len(records),
        "mean_success_rate": sum(ep["success_rate"] for ep in records) / len(records),
        "mean_tracking_progress": sum(ep["tracking_progress"] for ep in records) / len(records),
        "mean_graph_density": sum(sum(ep["graph_density"]) / len(ep["graph_density"]) for ep in records) / len(records),
        "movement_actions": action_stats["movement_actions"],
        "pan_zoom_actions": action_stats["pan_zoom_actions"],
        "per_agent_movement": per_agent,
    }


def plot(data: dict, summary: dict, output: Path) -> None:
    records = data["records"]
    median_return = sorted(ep["return"] for ep in records)[len(records) // 2]
    episode = min(records, key=lambda ep: abs(ep["return"] - median_return))
    colors = ["#2563eb", "#16966b", "#9556b8", "#e18424"]
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), constrained_layout=True)
    fig.suptitle(
        f"Deterministic evaluation | checkpoint {data['checkpoint_iteration']} | "
        f"{len(records)} episodes | seed {data['seed']}",
        fontsize=17,
        fontweight="bold",
    )

    ax = axes[0, 0]
    ax.set_title(f"Median-return trajectory (episode {episode['episode']}, return {episode['return']:.1f})")
    ax.set_xlim(-data["terrain_size"], data["terrain_size"])
    ax.set_ylim(-data["terrain_size"], data["terrain_size"])
    ax.set_aspect("equal")
    ax.grid(alpha=0.22)
    for center, radius in zip(episode["obstacle_xy"], episode["obstacle_radii"]):
        ax.add_patch(Circle(center, radius, color="#d64d48", alpha=0.9))
        ax.add_patch(Circle(center, radius + data["camera_radius"], fill=False, color="#e18424", linestyle="--", alpha=0.6))
    positions = episode["positions"]
    for agent in range(len(positions[0])):
        xs = [p[agent][0] for p in positions]
        ys = [p[agent][1] for p in positions]
        ax.plot(xs, ys, color=colors[agent % len(colors)], linewidth=1.7, label=f"UAV {agent + 1}")
        ax.scatter(xs[0], ys[0], marker="o", facecolor="white", edgecolor=colors[agent], s=35, zorder=4)
        ax.scatter(xs[-1], ys[-1], marker="x", color=colors[agent], s=45, zorder=5)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_xlabel("x (simulation units)")
    ax.set_ylabel("y (simulation units)")

    ax = axes[0, 1]
    ax.set_title("Episode returns (red = collision termination)")
    returns = [ep["return"] for ep in records]
    bar_colors = ["#c43d3d" if ep["collision"] else "#3978b8" for ep in records]
    ax.bar(range(1, len(records) + 1), returns, color=bar_colors)
    ax.axhline(summary["mean_return"], color="#202833", linestyle="--", label=f"mean {summary['mean_return']:.1f}")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Cumulative reward")
    ax.legend()

    movement_counts = Counter(int(a) for ep in records for step in ep["movement_actions"] for a in step)
    movement_grid = [[movement_counts.get(x + 5 * y, 0) for x in range(5)] for y in range(4, -1, -1)]
    ax = axes[1, 0]
    ax.set_title("Deterministic movement actions (pooled across UAVs)")
    image = ax.imshow(movement_grid, cmap="Blues", aspect="auto")
    ax.set_xticks(range(5), ["-20", "-10", "0", "10", "20"])
    ax.set_yticks(range(5), ["20", "10", "0", "-10", "-20"])
    ax.set_xlabel("Δx per step")
    ax.set_ylabel("Δy per step")
    for y in range(5):
        for x in range(5):
            ax.text(x, y, str(movement_grid[y][x]), ha="center", va="center", fontsize=8,
                    color="white" if movement_grid[y][x] > max(movement_counts.values(), default=0) * 0.45 else "#17202a")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Action count")

    pan_counts = Counter(int(a) for ep in records for step in ep["pan_zoom_actions"] for a in step)
    pan_grid = [[pan_counts.get(x + 5 * y, 0) for x in range(5)] for y in range(4, -1, -1)]
    ax = axes[1, 1]
    ax.set_title("Pan/zoom actions (pooled; categories mapped to 5×5 grid)")
    image = ax.imshow(pan_grid, cmap="Greens", aspect="auto")
    ax.set_xticks(range(5), ["-max", "-half", "0", "+half", "+max"])
    ax.set_yticks(range(5), ["+max", "+half", "0", "-half", "-max"])
    ax.set_xlabel("Pan category")
    ax.set_ylabel("Zoom category")
    for y in range(5):
        for x in range(5):
            ax.text(x, y, str(pan_grid[y][x]), ha="center", va="center", fontsize=8,
                    color="white" if pan_grid[y][x] > max(pan_counts.values(), default=0) * 0.45 else "#17202a")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Action count")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=105000)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    data = collect(args.checkpoint, args.episodes, args.num_envs, args.seed, args.device)
    summary = summarize(data)
    args.output.mkdir(parents=True, exist_ok=True)
    stem = f"deterministic_eval_iter{data['checkpoint_iteration']}"
    json_path = args.output / f"{stem}.json"
    png_path = args.output / f"{stem}.png"
    json_path.write_text(json.dumps({**data, "summary": summary}, indent=2), encoding="utf-8")
    plot(data, summary, png_path)
    print(json.dumps(summary, indent=2))
    print(f"JSON: {json_path}")
    print(f"PNG: {png_path}")


if __name__ == "__main__":
    main()
