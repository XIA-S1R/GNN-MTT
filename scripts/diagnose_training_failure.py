from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mate import constants as consts
from mate.algorithms.actions import discrete_camera_actions
from mate.algorithms.model import CommunicationPolicy
from mate.algorithms.ppo import PPOTrainer
from mate.env import TorchMultiAgentTracking
from mate.multicamera import TorchMultiCamera


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(sum(values) / len(values)) if values else 0.0


def _script_action(
    mode: str,
    num_envs: int,
    num_cameras: int,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator,
) -> torch.Tensor:
    pan_zoom = torch.full(
        (num_envs, num_cameras), 12, device=device, dtype=torch.int64
    )
    if mode == 'static':
        movement = pan_zoom.clone()
    elif mode == 'move_x':
        movement = torch.full_like(pan_zoom, 14)
    elif mode == 'move_diag':
        movement = torch.full_like(pan_zoom, 24)
    elif mode == 'random_move':
        movement = torch.randint(
            0, 25, pan_zoom.shape, generator=generator, device=device
        )
    elif mode == 'random_view':
        pan_zoom = torch.randint(
            0, 25, pan_zoom.shape, generator=generator, device=device
        )
        movement = torch.full_like(pan_zoom, 12)
    else:
        raise ValueError(f'Unknown script mode: {mode}')
    return discrete_camera_actions(
        pan_zoom,
        20.0,
        2.5,
        movement_actions=movement,
        camera_step_size=20.0,
        dtype=dtype,
    )


def run_scripted_policy(
    config: str,
    mode: str,
    *,
    episodes: int,
    num_envs: int,
    device: torch.device,
    seed: int,
) -> Dict[str, float]:
    env = TorchMultiCamera(
        config, num_envs=min(num_envs, episodes), device=device, seed=seed,
        target_noise_scale=0.0,
    )
    observation = env.reset()
    batch = env.num_envs
    generator = torch.Generator(device=device)
    generator.manual_seed(seed + 100000)
    returns = torch.zeros(batch, device=device, dtype=observation.dtype)
    lengths = torch.zeros(batch, device=device, dtype=torch.int64)
    records: List[Dict[str, float]] = []
    max_vector_steps = env.env.max_episode_steps * (math.ceil(episodes / batch) + 1)
    for _ in range(max_vector_steps):
        action = _script_action(
            mode, batch, env.num_cameras, device, observation.dtype, generator
        )
        observation, reward, done, info = env.step(action)
        returns += reward[:, 0]
        lengths += 1
        for row in done[:, 0].nonzero(as_tuple=False).flatten().tolist():
            records.append(
                {
                    'return': float(returns[row]),
                    'length': float(lengths[row]),
                    'collision': float(info['collision'][row]),
                    'obstacle_collision': float(info['collision_obstacle'][row]),
                    'inter_uav_collision': float(info['collision_inter_uav'][row]),
                    'boundary_collision': float(info['collision_boundary'][row]),
                    'collision_step': float(info['collision_step'][row]),
                    'coverage_rate': float(info['coverage_rate'][row]),
                    'success_rate': float(info['success_rate'][row]),
                    'tracking_tasks_attempted': float(info['tracking_tasks_attempted'][row]),
                    'tracking_tasks_succeeded': float(info['tracking_tasks_succeeded'][row]),
                }
            )
            returns[row] = 0.0
            lengths[row] = 0
            if len(records) >= episodes:
                break
        if len(records) >= episodes:
            break
    if len(records) < episodes:
        raise RuntimeError(f'{mode}: completed {len(records)} of {episodes} episodes')
    records = records[:episodes]

    def mean(key: str) -> float:
        return _mean(row[key] for row in records)

    return {
        'episodes': float(len(records)),
        'mean_return': mean('return'),
        'mean_length': mean('length'),
        'collision_rate': mean('collision'),
        'obstacle_collision_rate': mean('obstacle_collision'),
        'inter_uav_collision_rate': mean('inter_uav_collision'),
        'boundary_collision_rate': mean('boundary_collision'),
        'mean_collision_step': _mean(
            row['collision_step'] for row in records if row['collision'] > 0.5
        ),
        'mean_coverage_rate': mean('coverage_rate'),
        'mean_success_rate': mean('success_rate'),
        'mean_tracking_tasks_attempted': mean('tracking_tasks_attempted'),
        'mean_tracking_tasks_succeeded': mean('tracking_tasks_succeeded'),
    }


def geometry_diagnostic(config: str, *, samples: int, device: torch.device, seed: int) -> Dict[str, float]:
    env = TorchMultiAgentTracking(config, num_envs=samples, device=device, seed=seed)
    env.reset()
    camera = env.camera_location
    obstacles = env.obstacle_location
    obstacle_radius = env.obstacle_radius
    camera_radius = env.config.camera_radius
    if env.num_obstacles:
        camera_obstacle_distance = torch.linalg.vector_norm(
            camera.unsqueeze(2) - obstacles.unsqueeze(1), dim=-1
        ) - obstacle_radius.unsqueeze(1) - camera_radius
        min_camera_obstacle_clearance = float(camera_obstacle_distance.min())
        obstacle_area = math.pi * obstacle_radius.square().sum(dim=-1)
        nominal_density = obstacle_area / (4.0 * consts.TERRAIN_SIZE**2)
    else:
        min_camera_obstacle_clearance = float('inf')
        nominal_density = torch.zeros(samples, device=device)
    if env.num_cameras > 1:
        camera_distance = torch.linalg.vector_norm(
            camera.unsqueeze(2) - camera.unsqueeze(1), dim=-1
        )
        upper = torch.triu(
            torch.ones(env.num_cameras, env.num_cameras, device=device, dtype=torch.bool),
            diagonal=1,
        )
        initial_pair_clearance = camera_distance - 2.0 * camera_radius
        min_camera_pair_clearance = float(initial_pair_clearance[:, upper].min())
    else:
        min_camera_pair_clearance = float('inf')
    obstacle_radius_flat = obstacle_radius.flatten()
    return {
        'terrain_width': 2.0 * consts.TERRAIN_SIZE,
        'camera_radius': camera_radius,
        'camera_step_size': env.config.camera_step_size,
        'camera_step_to_radius': env.config.camera_step_size / camera_radius,
        'camera_step_to_collision_distance': env.config.camera_step_size / (2.0 * camera_radius),
        'num_obstacles': float(env.num_obstacles),
        'obstacle_radius_mean': float(obstacle_radius_flat.mean()) if env.num_obstacles else 0.0,
        'obstacle_radius_min': float(obstacle_radius_flat.min()) if env.num_obstacles else 0.0,
        'obstacle_radius_max': float(obstacle_radius_flat.max()) if env.num_obstacles else 0.0,
        'nominal_obstacle_area_density_mean': float(nominal_density.mean()),
        'nominal_obstacle_area_density_max': float(nominal_density.max()),
        'initial_camera_obstacle_clearance_min': min_camera_obstacle_clearance,
        'initial_camera_pair_clearance_min': min_camera_pair_clearance,
        'initial_visible_target_rate': float(env.camera_target_view_mask.float().mean()),
    }


def one_step_reward_diagnostic(
    config: str, *, samples: int, device: torch.device, seed: int
) -> Dict[str, float]:
    def run(mode: str) -> Dict[str, float]:
        env = TorchMultiAgentTracking(
            config, num_envs=samples, device=device, seed=seed, auto_reset=False
        )
        env.reset()
        action = _script_action(
            mode, samples, env.num_cameras, device, env.dtype,
            torch.Generator(device=device).manual_seed(seed + 9),
        )
        target_action = torch.zeros(
            samples, env.num_targets, 2, device=device, dtype=env.dtype
        )
        _, rewards, done, info = env.step((action, target_action))
        return {
            'mean_team_reward': float(rewards[0].mean()),
            'mean_task_reward': float(info['task_reward'].mean()),
            'mean_collision_penalty': float(info['collision_penalty'].mean()),
            'collision_rate': float(info['collision'].float().mean()),
            'mean_visible_target_rate': float(env.camera_target_view_mask.float().mean()),
            'mean_coverage_rate': float(info['coverage_rate'].mean()),
            'done_rate': float(done.float().mean()),
        }

    static = run('static')
    move_x = run('move_x')
    return {
        **{f'static_{key}': value for key, value in static.items()},
        **{f'move_x_{key}': value for key, value in move_x.items()},
        'move_x_minus_static_team_reward': move_x['mean_team_reward'] - static['mean_team_reward'],
        'move_x_minus_static_task_reward': move_x['mean_task_reward'] - static['mean_task_reward'],
    }


def _loss_gradient_norms(trainer: PPOTrainer, rollout, term: str) -> Dict[str, float]:
    log_probs, values, entropy_pan, entropy_move, _ = trainer._evaluate_rollout(rollout)
    advantages = rollout.advantages
    valid = torch.isfinite(advantages)
    advantages = advantages[valid]
    advantages = ((advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)).detach()
    if term == 'policy':
        ratio = torch.exp(log_probs - rollout.old_log_probs)[valid]
        clipped = ratio.clamp(1.0 - trainer.clip_range, 1.0 + trainer.clip_range)
        loss = -torch.minimum(ratio * advantages, clipped * advantages).mean()
    elif term == 'value':
        old_values = rollout.old_values
        clipped_values = old_values + (values - old_values).clamp(
            -trainer.clip_range, trainer.clip_range
        )
        loss = 0.5 * torch.maximum(
            (values - rollout.returns).square(),
            (clipped_values - rollout.returns).square(),
        ).mean()
    elif term == 'entropy':
        loss = -(entropy_pan.mean() + entropy_move.mean())
    else:
        raise ValueError(term)
    trainer.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    result = {'loss': float(loss.detach())}
    result['total'] = float(
        torch.linalg.vector_norm(
            torch.stack([
                parameter.grad.detach().norm()
                for parameter in trainer.policy.parameters()
                if parameter.grad is not None
            ])
        )
    )
    for name, module in (
        ('encoder', trainer.policy.observation_encoder),
        ('gru', trainer.policy.gru),
        ('gat', trainer.policy.gat),
        ('scheduler', trainer.policy.scheduler),
        ('aggregator', trainer.policy.message_aggregator),
        ('pan_zoom_head', trainer.policy.policy_head),
        ('movement_head', trainer.policy.movement_head),
        ('value_head', trainer.policy.value_head),
    ):
        grads = [parameter.grad.detach().norm() for parameter in module.parameters() if parameter.grad is not None]
        result[name] = float(torch.linalg.vector_norm(torch.stack(grads))) if grads else 0.0
    return result


def gradient_diagnostic(config: str, *, device: torch.device, seed: int) -> Dict[str, object]:
    torch.manual_seed(seed)
    env = TorchMultiCamera(config, num_envs=4, device=device, seed=seed)
    policy = CommunicationPolicy(env.observation_dim, hidden_dim=128, gat_dim=256).to(device)
    trainer = PPOTrainer(
        policy, env, learning_rate=3e-4, ppo_epochs=1, entropy_coef=0.01, detach_gap=600
    )
    rollout = trainer.collect_rollout(64)
    output = {
        'reward_mean': float(rollout.rewards.mean()),
        'reward_std': float(rollout.rewards.std(unbiased=False)),
        'value_mean': float(rollout.old_values.mean()),
        'value_std': float(rollout.old_values.std(unbiased=False)),
        'return_mean': float(rollout.returns.mean()),
        'return_std': float(rollout.returns.std(unbiased=False)),
        'advantage_mean': float(rollout.advantages.mean()),
        'advantage_std': float(rollout.advantages.std(unbiased=False)),
        'collision_rate': float(rollout.collisions.float().mean()),
        'graph_density_mean': float(rollout.graph_density.mean()),
        'entropy_pan_zoom_mean': float(policy.evaluate_actions(
            rollout.observations[0], rollout.actions[0], gumbel_noise=rollout.gumbel_noise[0]
        ).entropy_pan_zoom.mean().detach()),
        'terms': {},
    }
    for term in ('policy', 'value', 'entropy'):
        output['terms'][term] = _loss_gradient_norms(trainer, rollout, term)
    return output


def graph_diagnostic(config: str, *, device: torch.device, seed: int) -> Dict[str, float]:
    torch.manual_seed(seed)
    env = TorchMultiCamera(config, num_envs=8, device=device, seed=seed)
    observation = env.reset()
    policy = CommunicationPolicy(env.observation_dim, hidden_dim=128, gat_dim=256).to(device)
    hidden = policy.initial_hidden(env.num_envs, env.num_cameras, device=device, dtype=observation.dtype)
    sampled_densities, deterministic_densities = [], []
    closed_gradients, open_gradients = [], []
    for _ in range(16):
        output = policy(observation, hidden, deterministic=False)
        deterministic = policy(
            observation, hidden, deterministic=True, gumbel_noise=output.gumbel_noise
        )
        sampled_densities.append(output.graph_density.detach())
        deterministic_densities.append(deterministic.graph_density.detach())
        graph = output.graph
        graph.retain_grad()
        output.message.square().mean().backward()
        offdiag = ~torch.eye(env.num_cameras, device=device, dtype=torch.bool)
        grad = graph.grad[..., offdiag]
        sampled_graph = output.graph.detach()[..., offdiag]
        closed_gradients.append(grad[sampled_graph < 0.5].abs())
        open_gradients.append(grad[sampled_graph > 0.5].abs())
        policy.zero_grad(set_to_none=True)
        hidden = output.next_hidden.detach()
        observation, _, done, _ = env.step(
            discrete_camera_actions(
                output.action[..., 0], 20.0, 2.5,
                movement_actions=output.action[..., 1], camera_step_size=20.0,
                dtype=observation.dtype,
            )
        )
        hidden = hidden.masked_fill(done.any(dim=-1)[:, None, None], 0.0)
    closed = torch.cat([x for x in closed_gradients if x.numel()])
    opened = torch.cat([x for x in open_gradients if x.numel()])
    return {
        'sampled_graph_density_mean': float(torch.cat(sampled_densities).mean()),
        'deterministic_graph_density_mean': float(torch.cat(deterministic_densities).mean()),
        'closed_edge_message_grad_mean': float(closed.mean()) if closed.numel() else 0.0,
        'open_edge_message_grad_mean': float(opened.mean()) if opened.numel() else 0.0,
        'closed_edge_count': float(closed.numel()),
        'open_edge_count': float(opened.numel()),
    }


def make_markdown(results: Dict[str, object]) -> str:
    geometry = results['geometry']
    scripts = results['scripted_policies']
    one_step = results['one_step_reward']
    gradients = results['gradient_diagnostic']
    graph = results['graph_diagnostic']
    lines = [
        '# General training-failure diagnostic',
        '',
        'This report measures the current implementation without changing the training model.',
        '',
        '## Geometry',
        f"- Terrain width: {geometry['terrain_width']:.0f}; camera radius: {geometry['camera_radius']:.1f}; step size: {geometry['camera_step_size']:.1f}.",
        f"- Step/radius={geometry['camera_step_to_radius']:.2f}; step/(inter-UAV collision distance)={geometry['camera_step_to_collision_distance']:.2f}.",
        f"- Obstacles: {geometry['num_obstacles']:.0f}; mean radius={geometry['obstacle_radius_mean']:.2f}; nominal area density={geometry['nominal_obstacle_area_density_mean']:.4f}.",
        f"- Minimum sampled initial camera-obstacle clearance={geometry['initial_camera_obstacle_clearance_min']:.2f}; camera-pair clearance={geometry['initial_camera_pair_clearance_min']:.2f}.",
        '',
        '## Scripted policies',
        '| policy | return | length | collision | obstacle | pair | boundary | success | coverage |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for name, data in scripts.items():
        lines.append(
            f"| {name} | {data['mean_return']:.3f} | {data['mean_length']:.1f} | {data['collision_rate']:.3f} | {data['obstacle_collision_rate']:.3f} | {data['inter_uav_collision_rate']:.3f} | {data['boundary_collision_rate']:.3f} | {data['mean_success_rate']:.3f} | {data['mean_coverage_rate']:.3f} |"
        )
    lines += [
        '',
        '## One-step reward comparison',
        f"- Static team reward={one_step['static_mean_team_reward']:.4f}; +x movement={one_step['move_x_mean_team_reward']:.4f}; difference={one_step['move_x_minus_static_team_reward']:.4f}.",
        f"- Static collision rate={one_step['static_collision_rate']:.4f}; +x collision rate={one_step['move_x_collision_rate']:.4f}.",
        '',
        '## Gradient decomposition',
        f"- Rollout reward mean/std={gradients['reward_mean']:.4f}/{gradients['reward_std']:.4f}; return mean/std={gradients['return_mean']:.4f}/{gradients['return_std']:.4f}; advantage mean/std={gradients['advantage_mean']:.4f}/{gradients['advantage_std']:.4f}.",
    ]
    for term, data in gradients['terms'].items():
        lines.append(
            f"- {term}: total={data['total']:.4f}, encoder={data['encoder']:.4f}, GRU={data['gru']:.4f}, GAT={data['gat']:.4f}, scheduler={data['scheduler']:.4f}, aggregator={data['aggregator']:.4f}, pan/zoom={data['pan_zoom_head']:.4f}, movement={data['movement_head']:.4f}, value={data['value_head']:.4f}."
        )
    lines += [
        '',
        '## Graph signal',
        f"- Sampled density={graph['sampled_graph_density_mean']:.4f}; deterministic argmax density={graph['deterministic_graph_density_mean']:.4f}.",
        f"- Message-loss gradient on sampled closed edges={graph['closed_edge_message_grad_mean']:.6g} ({graph['closed_edge_count']:.0f} samples); open edges={graph['open_edge_message_grad_mean']:.6g} ({graph['open_edge_count']:.0f} samples).",
        '',
        '## Interpretation',
        '- A script baseline separates collision geometry from PPO learning. A high collision rate for random/constant motion with near-zero collisions for static means the current task supplies a safety incentive but may make exploration unsafe.',
        '- If movement has no positive one-step task-reward advantage over static, the current reward does not directly justify motion; movement must be rewarded through future tracking improvement, which is a harder credit-assignment problem.',
        '- A value-gradient norm much larger than the policy-gradient norm indicates critic scale/residual is dominating the shared encoder. A large scheduler gradient is not required for a graph to become sparse; the edge logits must receive a state-dependent task signal that distinguishes removing an edge from retaining it.',
        '- Nonzero gradients on sampled closed edges confirm that the current post-gating renormalization provides a differentiable straight-through path; this is a local gradient check, not evidence that the graph objective prefers sparsity.',
    ]
    return '\n'.join(lines) + '\n'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='MATE-4v8-9.yaml')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=20261111)
    parser.add_argument('--episodes', type=int, default=64)
    parser.add_argument('--geometry-samples', type=int, default=1024)
    parser.add_argument('--output-dir', type=Path, default=Path('runs/diagnostic-general-20261111'))
    args = parser.parse_args()
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, object] = {
        'config': args.config,
        'seed': args.seed,
        'geometry': geometry_diagnostic(
            args.config, samples=args.geometry_samples, device=device, seed=args.seed
        ),
        'scripted_policies': {
            mode: run_scripted_policy(
                args.config, mode, episodes=args.episodes, num_envs=32,
                device=device, seed=args.seed + index * 1000,
            )
            for index, mode in enumerate(('static', 'random_move', 'move_x', 'move_diag', 'random_view'))
        },
        'one_step_reward': one_step_reward_diagnostic(
            args.config, samples=args.geometry_samples, device=device, seed=args.seed + 1
        ),
        'gradient_diagnostic': gradient_diagnostic(
            args.config, device=device, seed=args.seed + 2
        ),
        'graph_diagnostic': graph_diagnostic(
            args.config, device=device, seed=args.seed + 3
        ),
    }
    (args.output_dir / 'results.json').write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    (args.output_dir / 'report.md').write_text(
        make_markdown(results), encoding='utf-8'
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f'Artifacts saved in: {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
