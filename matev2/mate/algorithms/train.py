from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import torch

from mate.algorithms.actions import discrete_camera_actions
from mate.algorithms.model import CommunicationPolicy
from mate.algorithms.ppo import PPOTrainer
from mate.env import (
    BOUNDARY_CLEARANCE_WEIGHT,
    BOUNDARY_OVERFLOW_COST,
    BOUNDARY_SAFE_MARGIN,
    CLEARANCE_COST_WEIGHT,
    CLEARANCE_SAFE_MARGIN,
    COLLISION_HIT_COST,
    COLLISION_STICK_COST,
)
from mate.multicamera import TorchMultiCamera


def evaluate_policy(
    policy: CommunicationPolicy,
    config: str,
    *,
    episodes: int,
    num_envs: int,
    device: torch.device,
    seed: int,
    safety_kwargs: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Evaluate a deterministic policy until the requested episodes finish."""

    num_envs = min(num_envs, episodes)
    env = TorchMultiCamera(
        config,
        num_envs=num_envs,
        device=device,
        seed=seed,
        **(safety_kwargs or {}),
    )
    observation = env.reset()
    hidden = policy.initial_hidden(
        num_envs, env.num_cameras, device=observation.device, dtype=observation.dtype
    )
    previous_done = torch.zeros(num_envs, device=device, dtype=torch.bool)
    episode_returns = torch.zeros(num_envs, device=device, dtype=observation.dtype)
    # Components of the net return, kept apart so a drop in reward can be attributed to the
    # task or to safety instead of being a single opaque number.
    episode_task_returns = torch.zeros_like(episode_returns)
    episode_safety_costs = torch.zeros_like(episode_returns)
    episode_hit_costs = torch.zeros_like(episode_returns)
    episode_clearance_costs = torch.zeros_like(episode_returns)
    episode_boundary_costs = torch.zeros_like(episode_returns)
    episode_lengths = torch.zeros(num_envs, device=device, dtype=torch.int64)
    # Contacts no longer terminate an episode, so they are accumulated per episode instead of
    # being read off the terminal step.
    episode_contact = torch.zeros(num_envs, device=device, dtype=torch.bool)
    episode_obstacle = torch.zeros(num_envs, device=device, dtype=torch.bool)
    episode_inter_uav = torch.zeros(num_envs, device=device, dtype=torch.bool)
    episode_boundary = torch.zeros(num_envs, device=device, dtype=torch.bool)
    episode_contact_steps = torch.zeros(num_envs, device=device, dtype=torch.int64)
    records: List[Dict[str, float]] = []
    graph_density_sum = 0.0
    expected_density_sum = 0.0
    graph_density_steps = 0
    max_steps = env.env.max_episode_steps * (math.ceil(episodes / num_envs) + 1)

    was_training = policy.training
    policy.eval()
    with torch.no_grad():
        for _ in range(max_steps):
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
            )
            next_observation, reward, done, info = env.step(camera_action)
            # Rewards are per agent now, so the team objective is their mean, not agent 0.
            episode_returns += reward.mean(dim=-1)
            episode_task_returns += info['task_rewards'].mean(dim=-1)
            episode_safety_costs += info['agent_safety_cost'].mean(dim=-1)
            episode_hit_costs += info['agent_hit_cost'].mean(dim=-1)
            episode_clearance_costs += info['agent_clearance_cost'].mean(dim=-1)
            episode_boundary_costs += info['agent_boundary_cost'].mean(dim=-1)
            episode_lengths += 1
            episode_contact |= info['collision']
            episode_contact_steps += info['collision'].to(torch.int64)
            episode_obstacle |= info['collision_obstacle']
            episode_inter_uav |= info['collision_inter_uav']
            episode_boundary |= info['boundary_crossing']
            graph_density_sum += float(output.graph_density.mean())
            expected_density_sum += float(output.edge_prob_mean.mean())
            graph_density_steps += 1

            done_rows = done[:, 0].bool()
            for row in done_rows.nonzero(as_tuple=False).flatten().tolist():
                records.append(
                    {
                        'return': float(episode_returns[row]),
                        'task_return': float(episode_task_returns[row]),
                        'safety_cost': float(episode_safety_costs[row]),
                        'hit_cost': float(episode_hit_costs[row]),
                        'clearance_cost': float(episode_clearance_costs[row]),
                        'boundary_cost': float(episode_boundary_costs[row]),
                        'length': float(episode_lengths[row]),
                        'collision': float(episode_contact[row]),
                        'collision_obstacle': float(episode_obstacle[row]),
                        'collision_inter_uav': float(episode_inter_uav[row]),
                        'boundary_crossing': float(episode_boundary[row]),
                        'contact_steps': float(episode_contact_steps[row]),
                        'terminated': float(info['terminated'][row]),
                        'mean_coverage_rate': float(info['mean_coverage_rate'][row]),
                        'instant_coverage_rate': float(info['instant_coverage_rate'][row]),
                        'success_rate': float(info['success_rate'][row]),
                        'tracking_progress': float(info['tracking_progress'][row]),
                    }
                )
                episode_returns[row] = 0.0
                episode_task_returns[row] = 0.0
                episode_safety_costs[row] = 0.0
                episode_hit_costs[row] = 0.0
                episode_clearance_costs[row] = 0.0
                episode_boundary_costs[row] = 0.0
                episode_lengths[row] = 0
                episode_contact[row] = False
                episode_obstacle[row] = False
                episode_inter_uav[row] = False
                episode_boundary[row] = False
                episode_contact_steps[row] = 0
                if len(records) >= episodes:
                    break

            observation = next_observation
            hidden = output.next_hidden
            previous_done = done.any(dim=-1)
            if len(records) >= episodes:
                break

    policy.train(was_training)
    if len(records) < episodes:
        raise RuntimeError(
            f'Evaluation completed {len(records)} of {episodes} episodes '
            f'within {max_steps} vector steps.'
        )
    records = records[:episodes]

    def mean(key: str) -> float:
        return sum(row[key] for row in records) / len(records)

    return {
        'eval_episodes': float(len(records)),
        'eval_mean_return': mean('return'),
        'eval_mean_task_return': mean('task_return'),
        'eval_mean_safety_cost': mean('safety_cost'),
        'eval_mean_hit_cost': mean('hit_cost'),
        'eval_mean_clearance_cost': mean('clearance_cost'),
        'eval_mean_boundary_cost': mean('boundary_cost'),
        'eval_mean_length': mean('length'),
        'eval_collision_rate': mean('collision'),
        'eval_obstacle_collision_rate': mean('collision_obstacle'),
        'eval_inter_uav_collision_rate': mean('collision_inter_uav'),
        'eval_boundary_crossing_rate': mean('boundary_crossing'),
        'eval_contact_steps': mean('contact_steps'),
        'eval_termination_rate': mean('terminated'),
        'eval_mean_coverage_rate': mean('mean_coverage_rate'),
        'eval_instant_coverage_rate': mean('instant_coverage_rate'),
        'eval_success_rate': mean('success_rate'),
        'eval_tracking_progress': mean('tracking_progress'),
        'eval_graph_density': graph_density_sum / max(graph_density_steps, 1),
        'eval_expected_density': expected_density_sum / max(graph_density_steps, 1),
    }


def _resolve_device(value: str) -> torch.device:
    if value == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = torch.device(value)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is not available.')
    return device


def _save_checkpoint(path: Path, payload: Dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description='Train the MATE communication policy with PPO.')
    parser.add_argument('--config', default='MATE-4v8-9.yaml')
    parser.add_argument('--num-envs', type=int, default=32)
    parser.add_argument('--steps', type=int, default=600, help='environment steps per rollout')
    parser.add_argument('--iterations', type=int, default=1)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--learning-rate', type=float, default=5e-3)
    parser.add_argument(
        '--scheduler-lr',
        type=float,
        default=2e-4,
        help='separate Adam learning rate for policy.scheduler (edge_mlp) to prevent single-update collapse',
    )
    parser.add_argument('--ppo-epochs', type=int, default=5)
    parser.add_argument(
        '--cost-advantage-weight',
        type=float,
        default=1.0,
        help='beta_cost in front of the safety advantage used by the movement head only',
    )
    parser.add_argument(
        '--target-kl',
        type=float,
        default=None,
        help='optional Schulman k3 KL threshold that stops the remaining PPO epochs; None disables',
    )
    parser.add_argument(
        '--collision-hit-cost',
        type=float,
        default=COLLISION_HIT_COST,
        help='per-agent pulse cost charged on the first step of a contact',
    )
    parser.add_argument(
        '--collision-stick-cost',
        type=float,
        default=COLLISION_STICK_COST,
        help='per-agent cost charged on every further step still in contact',
    )
    parser.add_argument(
        '--clearance-cost-weight',
        type=float,
        default=CLEARANCE_COST_WEIGHT,
        help='saturation value of the bounded clearance cost; 0 disables the term',
    )
    parser.add_argument(
        '--clearance-safe-margin',
        type=float,
        default=CLEARANCE_SAFE_MARGIN,
        help='surface distance beyond which the clearance cost is exactly zero',
    )
    parser.add_argument(
        '--boundary-overflow-cost',
        type=float,
        default=BOUNDARY_OVERFLOW_COST,
        help='cost of a full step of boundary overflow, scaled by the overflow fraction',
    )
    parser.add_argument(
        '--boundary-clearance-weight',
        type=float,
        default=BOUNDARY_CLEARANCE_WEIGHT,
        help='height of the C^1 boundary potential saturating on the terrain wall',
    )
    parser.add_argument(
        '--boundary-safe-margin',
        type=float,
        default=BOUNDARY_SAFE_MARGIN,
        help='distance from the terrain wall within which the boundary potential is active',
    )
    parser.add_argument(
        '--comm-budget',
        type=float,
        default=None,
        help=(
            'target expected off-diagonal graph density rho; setting it enables the dual '
            'budget term lambda * (p_bar - rho). None keeps the term disabled.'
        ),
    )
    parser.add_argument(
        '--comm-lambda-lr',
        type=float,
        default=0.02,
        help='dual ascent step size eta for the communication budget multiplier',
    )
    parser.add_argument(
        '--comm-lambda-max',
        type=float,
        default=5.0,
        help='upper clip on the communication budget multiplier',
    )
    parser.add_argument(
        '--comm-warmup-iterations',
        type=int,
        default=0,
        help='iterations during which lambda stays at zero before dual ascent starts',
    )
    parser.add_argument('--entropy-coef-start', type=float)
    parser.add_argument('--entropy-coef-end', type=float)
    parser.add_argument('--entropy-decay-iterations', type=int)
    parser.add_argument('--eval-every', type=int, default=1)
    parser.add_argument('--eval-episodes', type=int, default=8)
    parser.add_argument('--eval-envs', type=int, default=4)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument(
        '--no-return-normalization',
        action='store_true',
        help='do not divide rewards by the running standard deviation of episode returns',
    )
    parser.add_argument(
        '--reset-optimizer',
        action='store_true',
        help='load policy weights and RNG from --resume, but start with a fresh Adam optimizer.',
    )
    parser.add_argument(
        '--critic-lr',
        type=float,
        default=None,
        help='learning rate of the centralised critic; defaults to --learning-rate',
    )
    parser.add_argument(
        '--no-value-normalization',
        action='store_true',
        help='disable running mean/std normalisation of the critic regression targets',
    )
    parser.add_argument(
        '--freeze-graph-iterations',
        type=int,
        default=0,
        help=(
            'for the first N iterations the scheduler short-circuits to the fully connected '
            'graph and never runs edge_mlp, so the topology decision is seeded by a phase in '
            'which communication is certainly available; 0 disables the freeze'
        ),
    )
    args = parser.parse_args()

    if min(args.num_envs, args.steps, args.iterations, args.ppo_epochs) <= 0:
        parser.error('num-envs, steps, iterations, and ppo-epochs must be positive.')
    if args.eval_every < 0 or args.eval_episodes <= 0 or args.eval_envs <= 0:
        parser.error('eval-every must be nonnegative; eval-episodes and eval-envs must be positive.')
    if args.comm_budget is not None and not 0.0 <= args.comm_budget <= 1.0:
        parser.error('comm-budget must be a density in [0, 1].')
    if args.comm_lambda_lr < 0 or args.comm_lambda_max < 0 or args.comm_warmup_iterations < 0:
        parser.error('comm-lambda-lr, comm-lambda-max, and comm-warmup-iterations must be nonnegative.')
    if args.scheduler_lr < 0:
        parser.error('scheduler-lr must be nonnegative.')
    if args.cost_advantage_weight < 0:
        parser.error('cost-advantage-weight must be nonnegative.')
    if args.target_kl is not None and args.target_kl <= 0:
        parser.error('target-kl must be positive when set.')
    # One dict, used for the training env, every evaluation env and the checkpoint record, so
    # the reward the policy is trained on and the reward it is scored on cannot drift apart.
    safety_kwargs = {
        'collision_hit_cost': args.collision_hit_cost,
        'collision_stick_cost': args.collision_stick_cost,
        'clearance_cost_weight': args.clearance_cost_weight,
        'clearance_safe_margin': args.clearance_safe_margin,
        'boundary_overflow_cost': args.boundary_overflow_cost,
        'boundary_clearance_weight': args.boundary_clearance_weight,
        'boundary_safe_margin': args.boundary_safe_margin,
    }
    if any(value < 0 for value in safety_kwargs.values()):
        parser.error('every safety-cost weight must be nonnegative.')

    device = _resolve_device(args.device)
    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)

    if args.output_dir is None:
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
        output_dir = Path('runs') / f'mate4v8-9-{stamp}'
    else:
        output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / 'metrics.jsonl'

    if args.resume is None and any(output_dir.iterdir()):
        parser.error(f'output directory is not empty: {output_dir}; use --resume or a new directory.')

    env = TorchMultiCamera(
        args.config, num_envs=args.num_envs, device=device, seed=args.seed, **safety_kwargs
    )
    policy = CommunicationPolicy(
        env.observation_dim, hidden_dim=128, gat_dim=256, action_dim=25
    ).to(device)
    trainer = PPOTrainer(
        policy,
        env,
        learning_rate=args.learning_rate,
        scheduler_lr=args.scheduler_lr,
        ppo_epochs=args.ppo_epochs,
        entropy_coef=0.0,
        normalize_returns=not args.no_return_normalization,
        cost_advantage_weight=args.cost_advantage_weight,
        target_kl=args.target_kl,
        comm_budget=args.comm_budget,
        comm_lambda_lr=args.comm_lambda_lr,
        comm_lambda_max=args.comm_lambda_max,
        comm_warmup_iterations=args.comm_warmup_iterations,
        critic_lr=args.critic_lr,
        value_normalization=not args.no_value_normalization,
    )

    start_iteration = 0
    entropy_schedule_step = 0
    best_eval_return = float('-inf')
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        policy.load_state_dict(checkpoint['policy'])
        if not args.reset_optimizer and 'optimizer' in checkpoint:
            trainer.optimizer.load_state_dict(checkpoint['optimizer'])
        # The return scaler is a property of the reward distribution, not of the optimizer,
        # so it is restored even when Adam is deliberately reset.
        if 'return_scaler' in checkpoint:
            trainer.return_scaler.load_state_dict(checkpoint['return_scaler'])
        if 'critic' in checkpoint and trainer.critic is not None and checkpoint['critic'] is not None:
            trainer.critic.load_state_dict(checkpoint['critic'])
        if (
            not args.reset_optimizer
            and 'critic_optimizer' in checkpoint
            and trainer.critic_optimizer is not None
            and checkpoint['critic_optimizer'] is not None
        ):
            trainer.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        if 'task_value_norm' in checkpoint:
            trainer.task_value_norm.load_state_dict(checkpoint['task_value_norm'])
        if 'cost_value_norm' in checkpoint:
            trainer.cost_value_norm.load_state_dict(checkpoint['cost_value_norm'])
        # The multiplier is a property of the constraint, not of the weights, so it is restored
        # like the return scaler: resuming must not restart the dual ascent from zero.
        if 'comm_lambda' in checkpoint:
            trainer.comm_lambda = float(checkpoint['comm_lambda'])
        if 'update_count' in checkpoint:
            trainer.update_count = int(checkpoint['update_count'])
        start_iteration = int(checkpoint['iteration'])
        entropy_schedule_step = int(checkpoint.get('entropy_schedule_step', 0))
        best_eval_return = float(checkpoint.get('best_eval_return', best_eval_return))
        if 'environment_rng_state' in checkpoint:
            env.env._generator.set_state(checkpoint['environment_rng_state'].cpu())
        if 'torch_rng_state' in checkpoint:
            torch.set_rng_state(checkpoint['torch_rng_state'].cpu())
        if device.type == 'cuda' and checkpoint.get('cuda_rng_state') is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint['cuda_rng_state']])

    saved_schedule = checkpoint.get('entropy_schedule', {}) if args.resume is not None else {}
    if args.entropy_coef_start is None:
        args.entropy_coef_start = float(saved_schedule.get('start', 0.01))
    if args.entropy_coef_end is None:
        args.entropy_coef_end = float(saved_schedule.get('end', 0.001))
    if args.entropy_decay_iterations is None:
        args.entropy_decay_iterations = int(saved_schedule.get('iterations', 60))
    if args.entropy_coef_start < 0 or args.entropy_coef_end < 0:
        parser.error('entropy coefficients must be nonnegative.')
    if args.entropy_decay_iterations <= 0:
        parser.error('entropy-decay-iterations must be positive.')
    trainer.entropy_coef = float(args.entropy_coef_start)

    config_record = vars(args).copy()
    config_record['output_dir'] = str(output_dir)
    config_record['resume'] = str(args.resume) if args.resume else None
    config_record['resolved_device'] = str(device)
    config_path = output_dir / 'run_config.json'
    if not config_path.exists():
        config_path.write_text(json.dumps(config_record, indent=2), encoding='utf-8')

    for iteration in range(start_iteration + 1, start_iteration + args.iterations + 1):
        # ``iteration`` is absolute, so a resumed run unfreezes at the same point.
        policy.scheduler.freeze_full_graph = iteration <= args.freeze_graph_iterations
        start_time = time.perf_counter()
        entropy_schedule_step += 1
        schedule_progress = min(
            (entropy_schedule_step - 1) / max(args.entropy_decay_iterations - 1, 1), 1.0
        )
        trainer.entropy_coef = args.entropy_coef_start + schedule_progress * (
            args.entropy_coef_end - args.entropy_coef_start
        )
        stats = trainer.train_iteration(args.steps)
        record: Dict[str, object] = {
            'iteration': iteration,
            'seed': args.seed,
            'num_envs': args.num_envs,
            'rollout_steps': args.steps,
            'environment_transitions': args.num_envs * args.steps,
            'agent_transitions': args.num_envs * args.steps * env.num_cameras,
            'entropy_coef': trainer.entropy_coef,
            'entropy_schedule_step': entropy_schedule_step,
            **stats,
        }

        if args.eval_every and iteration % args.eval_every == 0:
            evaluation = evaluate_policy(
                policy,
                args.config,
                episodes=args.eval_episodes,
                num_envs=args.eval_envs,
                device=device,
                seed=args.seed + 100_000 + iteration,
                safety_kwargs=safety_kwargs,
            )
            record.update(evaluation)
            if evaluation['eval_mean_return'] > best_eval_return:
                best_eval_return = evaluation['eval_mean_return']

        record['best_eval_return'] = best_eval_return if math.isfinite(best_eval_return) else None
        record['iteration_seconds'] = time.perf_counter() - start_time
        with metrics_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            stream.flush()

        payload: Dict[str, object] = {
            'iteration': iteration,
            'entropy_schedule_step': entropy_schedule_step,
            'entropy_schedule': {
                'start': args.entropy_coef_start,
                'end': args.entropy_coef_end,
                'iterations': args.entropy_decay_iterations,
            },
            'policy': policy.state_dict(),
            'optimizer': trainer.optimizer.state_dict(),
            'critic': trainer.critic.state_dict() if trainer.critic is not None else None,
            'critic_optimizer': (
                trainer.critic_optimizer.state_dict()
                if trainer.critic_optimizer is not None
                else None
            ),
            'task_value_norm': trainer.task_value_norm.state_dict(),
            'cost_value_norm': trainer.cost_value_norm.state_dict(),
            'return_scaler': trainer.return_scaler.state_dict(),
            'comm_lambda': trainer.comm_lambda,
            'update_count': trainer.update_count,
            'best_eval_return': best_eval_return,
            'arguments': config_record,
            'environment_rng_state': env.env._generator.get_state(),
            'torch_rng_state': torch.get_rng_state(),
            'cuda_rng_state': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
        }
        _save_checkpoint(output_dir / 'checkpoint_latest.pt', payload)
        if (
            'eval_mean_return' in record
            and record['eval_mean_return'] == best_eval_return
        ):
            _save_checkpoint(output_dir / 'checkpoint_best.pt', payload)
        print(json.dumps(record, ensure_ascii=False), flush=True)

    print(f'Artifacts saved in: {output_dir.resolve()}')


if __name__ == '__main__':
    main()
