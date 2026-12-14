from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from mate.algorithms.actions import discrete_camera_actions
from mate.algorithms.model import CommunicationPolicy
from mate.algorithms.ppo import PPOTrainer
from mate.multicamera import TorchMultiCamera


def evaluate_policy(
    policy: CommunicationPolicy,
    config: str,
    *,
    episodes: int,
    num_envs: int,
    device: torch.device,
    seed: int,
) -> Dict[str, float]:
    devices = [torch.cuda.current_device()] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if device.type == 'cuda':
            torch.cuda.manual_seed_all(seed)
        return _evaluate_policy_impl(
            policy,
            config,
            episodes=episodes,
            num_envs=num_envs,
            device=device,
            seed=seed,
        )


def _evaluate_policy_impl(
    policy: CommunicationPolicy,
    config: str,
    *,
    episodes: int,
    num_envs: int,
    device: torch.device,
    seed: int,
) -> Dict[str, float]:
    """Evaluate a deterministic policy until the requested episodes finish."""

    num_envs = min(num_envs, episodes)
    env = TorchMultiCamera(config, num_envs=num_envs, device=device, seed=seed)
    observation = env.reset()
    hidden = policy.initial_hidden(
        num_envs, env.num_cameras, device=observation.device, dtype=observation.dtype
    )
    previous_done = torch.zeros(num_envs, device=device, dtype=torch.bool)
    episode_returns = torch.zeros(num_envs, device=device, dtype=observation.dtype)
    episode_lengths = torch.zeros(num_envs, device=device, dtype=torch.int64)
    records: List[Dict[str, float]] = []
    graph_density_sum = 0.0
    graph_density_steps = 0
    pan_zoom_action_counts = torch.zeros(25, device=device, dtype=torch.int64)
    movement_action_counts = torch.zeros(25, device=device, dtype=torch.int64)
    pan_zoom_entropy_sum = 0.0
    movement_entropy_sum = 0.0
    commanded_translation_norm_sum = 0.0
    agent_action_samples = 0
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
            pan_zoom_action_counts += torch.bincount(
                output.action[..., 0].reshape(-1), minlength=25
            )
            movement_action_counts += torch.bincount(
                output.action[..., 1].reshape(-1), minlength=25
            )
            pan_zoom_entropy_sum += float(output.entropy_pan_zoom.sum())
            movement_entropy_sum += float(output.entropy_movement.sum())
            commanded_translation_norm_sum += float(
                torch.linalg.vector_norm(camera_action[..., 2:4], dim=-1).sum()
            )
            agent_action_samples += output.action[..., 1].numel()
            next_observation, reward, done, info = env.step(camera_action)
            episode_returns += reward[:, 0]
            episode_lengths += 1
            graph_density_sum += float(output.graph_density.mean())
            graph_density_steps += 1

            done_rows = done[:, 0].bool()
            for row in done_rows.nonzero(as_tuple=False).flatten().tolist():
                records.append(
                    {
                        'return': float(episode_returns[row]),
                        'length': float(episode_lengths[row]),
                        'collision': float(info['collision'][row]),
                        'collision_obstacle': float(info['collision_obstacle'][row]),
                        'collision_inter_uav': float(info['collision_inter_uav'][row]),
                        'collision_boundary': float(info['collision_boundary'][row]),
                        'coverage_rate': float(info['coverage_rate'][row]),
                        'success_rate': float(info['success_rate'][row]),
                        'tracking_tasks_attempted': float(info['tracking_tasks_attempted'][row]),
                        'tracking_tasks_succeeded': float(info['tracking_tasks_succeeded'][row]),
                    }
                )
                episode_returns[row] = 0.0
                episode_lengths[row] = 0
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

    metrics = {
        'eval_seed': float(seed),
        'eval_episodes': float(len(records)),
        'eval_mean_return': mean('return'),
        'eval_mean_length': mean('length'),
        'eval_collision_rate': mean('collision'),
        'eval_obstacle_collision_rate': mean('collision_obstacle'),
        'eval_inter_uav_collision_rate': mean('collision_inter_uav'),
        'eval_boundary_collision_rate': mean('collision_boundary'),
        'eval_coverage_rate': mean('coverage_rate'),
        'eval_success_rate': mean('success_rate'),
        'eval_tracking_tasks_attempted': mean('tracking_tasks_attempted'),
        'eval_tracking_tasks_succeeded': mean('tracking_tasks_succeeded'),
        'eval_graph_density': graph_density_sum / max(graph_density_steps, 1),
        'eval_pan_zoom_entropy': pan_zoom_entropy_sum / max(agent_action_samples, 1),
        'eval_movement_entropy': movement_entropy_sum / max(agent_action_samples, 1),
        'eval_movement_zero_rate': float(
            movement_action_counts[12] / max(agent_action_samples, 1)
        ),
        'eval_movement_active_rate': float(
            1.0 - movement_action_counts[12] / max(agent_action_samples, 1)
        ),
        'eval_movement_mode_share': float(
            movement_action_counts.max() / max(agent_action_samples, 1)
        ),
        'eval_pan_zoom_mode_share': float(
            pan_zoom_action_counts.max() / max(agent_action_samples, 1)
        ),
        'eval_commanded_translation_norm_mean': commanded_translation_norm_sum
        / max(agent_action_samples, 1),
    }
    for action_index in range(25):
        metrics[f'eval_movement_action_{action_index:02d}_rate'] = float(
            movement_action_counts[action_index] / max(agent_action_samples, 1)
        )
        metrics[f'eval_pan_zoom_action_{action_index:02d}_rate'] = float(
            pan_zoom_action_counts[action_index] / max(agent_action_samples, 1)
        )
    return metrics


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


def _append_metrics_csv(path: Path, record: Dict[str, object]) -> None:
    write_header = not path.exists()
    with path.open('a', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=METRICS_CSV_COLUMNS, extrasaction='ignore')
        if write_header:
            writer.writeheader()
        writer.writerow(record)


METRICS_CSV_COLUMNS = [
    'phase', 'iteration', 'seed', 'num_envs', 'rollout_steps',
    'environment_transitions', 'agent_transitions', 'iteration_seconds',
    'entropy_coef', 'entropy_schedule_step', 'loss', 'policy_loss', 'value_loss',
    'value_explained_variance', 'value_prediction_rmse', 'value_prediction_mean',
    'value_target_mean', 'return_std', 'advantage_mean', 'advantage_std',
    'mean_reward', 'raw_env_reward_mean', 'movement_penalty_mean', 'mean_return',
    'stationary_action_rate', 'commanded_translation_norm_mean',
    'entropy', 'entropy_pan_zoom', 'entropy_movement', 'graph_density',
    'approx_kl', 'clip_fraction', 'grad_norm', 'grad_norm_observation_encoder',
    'grad_norm_gru', 'grad_norm_gat', 'grad_norm_scheduler',
    'grad_norm_message_aggregator', 'grad_norm_pan_zoom_head',
    'grad_norm_movement_head', 'grad_norm_value_head', 'completed_episodes',
    'collision_episode_rate', 'collision_count', 'obstacle_collision_episodes',
    'inter_uav_collision_episodes', 'boundary_collision_episodes',
    'mean_first_collision_step', 'completed_episode_coverage_rate',
    'completed_episode_success_rate', 'completed_episode_tracking_tasks_attempted',
    'completed_episode_tracking_tasks_succeeded',
    'completed_episode_return', 'completed_episode_length',
    'rollout_zero_movement_action_rate', 'rollout_movement_active_rate',
    'rollout_movement_mode_share', 'rollout_pan_zoom_mode_share',
    'best_eval_return', 'eval_seed', 'eval_episodes', 'eval_mean_return',
    'eval_mean_length', 'eval_collision_rate', 'eval_obstacle_collision_rate',
    'eval_inter_uav_collision_rate', 'eval_boundary_collision_rate',
    'eval_coverage_rate', 'eval_success_rate', 'eval_tracking_tasks_attempted',
    'eval_tracking_tasks_succeeded',
    'eval_graph_density', 'eval_pan_zoom_entropy', 'eval_movement_entropy',
    'eval_movement_zero_rate', 'eval_movement_active_rate',
    'eval_movement_mode_share', 'eval_pan_zoom_mode_share',
    'eval_commanded_translation_norm_mean',
] + [
    f'{prefix}_{action_index:02d}_rate'
    for prefix in (
        'rollout_movement_action', 'rollout_pan_zoom_action',
        'eval_movement_action', 'eval_pan_zoom_action',
    )
    for action_index in range(25)
]


SWANLAB_METRICS = {
    'loss', 'policy_loss', 'value_loss', 'value_explained_variance',
    'value_prediction_rmse', 'return_std', 'advantage_mean', 'advantage_std',
    'mean_reward', 'mean_return', 'raw_env_reward_mean', 'movement_penalty_mean',
    'stationary_action_rate', 'commanded_translation_norm_mean', 'entropy',
    'entropy_coef', 'entropy_pan_zoom', 'entropy_movement', 'graph_density', 'approx_kl',
    'clip_fraction', 'grad_norm', 'grad_norm_observation_encoder',
    'grad_norm_gru', 'grad_norm_gat', 'grad_norm_scheduler',
    'grad_norm_message_aggregator', 'grad_norm_pan_zoom_head',
    'grad_norm_movement_head', 'grad_norm_value_head', 'completed_episodes',
    'collision_episode_rate', 'mean_first_collision_step',
    'collision_count', 'obstacle_collision_episodes',
    'inter_uav_collision_episodes', 'boundary_collision_episodes',
    'completed_episode_coverage_rate', 'completed_episode_success_rate',
    'completed_episode_tracking_tasks_attempted',
    'completed_episode_tracking_tasks_succeeded',
    'completed_episode_return', 'completed_episode_length',
    'rollout_zero_movement_action_rate', 'rollout_movement_active_rate',
    'rollout_movement_mode_share', 'rollout_pan_zoom_mode_share',
    'best_eval_return', 'eval_mean_return', 'eval_mean_length',
    'eval_collision_rate', 'eval_obstacle_collision_rate',
    'eval_inter_uav_collision_rate', 'eval_boundary_collision_rate',
    'eval_coverage_rate', 'eval_success_rate', 'eval_tracking_tasks_attempted',
    'eval_tracking_tasks_succeeded',
    'eval_graph_density', 'eval_pan_zoom_entropy', 'eval_movement_entropy',
    'eval_movement_zero_rate', 'eval_movement_active_rate',
    'eval_movement_mode_share', 'eval_pan_zoom_mode_share',
    'eval_commanded_translation_norm_mean', 'iteration_seconds',
}


def _swanlab_payload(record: Dict[str, object]) -> Dict[str, float]:
    """Convert one training record to SwanLab scalar metrics.

    SwanLab's normal training-time interface accepts a mapping of scalar values
    and an explicit step.  The JSONL/CSV files remain the complete local record;
    the cloud run receives the finite numeric diagnostics that are useful as
    curves.  Iteration metadata is represented by the ``step`` argument.
    """

    payload: Dict[str, float] = {}
    for key, value in record.items():
        if key not in SWANLAB_METRICS:
            continue
        if key in {
            'iteration', 'seed', 'num_envs', 'rollout_steps',
            'environment_transitions', 'agent_transitions',
            'best_eval_iteration', 'eval_seed', 'eval_episodes',
        }:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        numeric = float(value)
        if math.isfinite(numeric):
            payload[key] = numeric
    payload['is_evaluation'] = 0.0 if record.get('phase') == 'train' else 1.0
    return payload


def _init_swanlab(
    *,
    enabled: bool,
    project: str,
    workspace: Optional[str],
    experiment_name: str,
    mode: str,
    config: Dict[str, object],
) -> Optional[Any]:
    """Initialize the standard SwanLab SDK run when requested."""

    if not enabled:
        return None
    try:
        import swanlab
    except ImportError as exc:
        raise RuntimeError(
            'SwanLab tracking was requested, but the SDK is not installed. '
            'Install it with `python -m pip install swanlab`.'
        ) from exc
    init_signature = inspect.signature(swanlab.init)
    init_parameters = init_signature.parameters
    init_kwargs: Dict[str, object] = {
        'project': project,
        'config': config,
    }
    if workspace:
        init_kwargs['workspace'] = workspace
    if 'name' in init_parameters:
        init_kwargs['name'] = experiment_name
    else:
        init_kwargs['experiment_name'] = experiment_name

    if 'mode' in init_parameters:
        mode_parameter = init_parameters['mode']
        mode_choices = getattr(mode_parameter.annotation, '__args__', ())
        resolved_mode = mode
        if mode == 'online' and 'cloud' in mode_choices and 'online' not in mode_choices:
            resolved_mode = 'cloud'
        init_kwargs['mode'] = resolved_mode
    if 'on_online_error' in init_parameters:
        init_kwargs['on_online_error'] = 'raise'
    swanlab.init(**init_kwargs)
    return swanlab


def _log_swanlab(swanlab: Optional[Any], record: Dict[str, object]) -> None:
    if swanlab is None:
        return
    payload = _swanlab_payload(record)
    if payload:
        swanlab.log(payload, step=int(record['iteration']))


def main() -> None:
    parser = argparse.ArgumentParser(description='Train the MATE communication policy with PPO.')
    parser.add_argument('--config', default='MATE-4v8-9.yaml')
    parser.add_argument('--num-envs', type=int, default=32)
    parser.add_argument('--steps', type=int, default=600, help='environment steps per rollout')
    parser.add_argument('--iterations', type=int, default=1)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--ppo-epochs', type=int, default=3)
    parser.add_argument('--value-coef', type=float, default=0.5)
    parser.add_argument('--zero-movement-penalty', type=float, default=0.0)
    parser.add_argument(
        '--detach-gap',
        type=int,
        default=600,
        help='detach recurrent hidden state every N steps during PPO re-evaluation; 600 matches the default rollout length.',
    )
    parser.add_argument('--entropy-coef-start', type=float)
    parser.add_argument('--entropy-coef-end', type=float)
    parser.add_argument('--entropy-decay-iterations', type=int)
    parser.add_argument('--eval-every', type=int, default=25)
    parser.add_argument('--eval-episodes', type=int, default=16)
    parser.add_argument('--eval-envs', type=int, default=4)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument(
        '--reset-optimizer',
        action='store_true',
        help='load policy weights and RNG from --resume, but start with a fresh Adam optimizer.',
    )
    parser.add_argument(
        '--swanlab',
        action='store_true',
        help='log metrics directly to SwanLab during training.',
    )
    parser.add_argument('--swanlab-project', default='MultiTargetTracking')
    parser.add_argument('--swanlab-workspace', default='AXia_Boy')
    parser.add_argument('--swanlab-name')
    parser.add_argument(
        '--swanlab-mode',
        choices=('online', 'offline', 'local'),
        default='online',
        help='SwanLab SDK mode used when --swanlab is enabled.',
    )
    args = parser.parse_args()

    if min(args.num_envs, args.steps, args.iterations, args.ppo_epochs) <= 0:
        parser.error('num-envs, steps, iterations, and ppo-epochs must be positive.')
    if args.eval_every < 0 or args.eval_episodes <= 0 or args.eval_envs <= 0:
        parser.error('eval-every must be nonnegative; eval-episodes and eval-envs must be positive.')
    if args.zero_movement_penalty < 0:
        parser.error('zero-movement-penalty must be non-negative.')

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

    env = TorchMultiCamera(args.config, num_envs=args.num_envs, device=device, seed=args.seed)
    policy = CommunicationPolicy(
        env.observation_dim, hidden_dim=128, gat_dim=256, action_dim=25
    ).to(device)
    trainer = PPOTrainer(
        policy,
        env,
        learning_rate=args.learning_rate,
        value_coef=args.value_coef,
        ppo_epochs=args.ppo_epochs,
        entropy_coef=0.0,
        detach_gap=args.detach_gap,
        zero_movement_penalty=args.zero_movement_penalty,
    )

    start_iteration = 0
    entropy_schedule_step = 0
    best_eval_return = float('-inf')
    best_eval_key = None
    best_eval_iteration = None
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        policy.load_state_dict(checkpoint['policy'])
        if not args.reset_optimizer and 'optimizer' in checkpoint:
            trainer.optimizer.load_state_dict(checkpoint['optimizer'])
        start_iteration = int(checkpoint['iteration'])
        entropy_schedule_step = int(checkpoint.get('entropy_schedule_step', 0))
        best_eval_return = float(checkpoint.get('best_eval_return', best_eval_return))
        best_eval_key = checkpoint.get('best_eval_key')
        best_eval_iteration = checkpoint.get('best_eval_iteration')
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
    config_record['initialization'] = 'fresh_random_initialization' if args.resume is None else 'resume_checkpoint'
    config_record['fixed_eval_seed'] = args.seed + 100_000
    config_record['metrics'] = {
        'per_update': 'metrics.jsonl and metrics.csv',
        'evaluation_every_iterations': args.eval_every,
        'evaluation_episodes': args.eval_episodes,
        'evaluation_seed_fixed': True,
        'checkpoint_latest_every_iteration': True,
        'collapse_diagnostics': [
            'task_reward_and_movement_penalty', 'movement_action_distribution_and_displacement',
            'coverage_detection_and_collision_types', 'policy_entropy_and_graph_density',
            'PPO_KL_clip_fraction_gradient_norms', 'critic_explained_variance_and_value_error',
        ],
    }
    config_path = output_dir / 'run_config.json'
    if not config_path.exists():
        config_path.write_text(json.dumps(config_record, indent=2), encoding='utf-8')

    swanlab = _init_swanlab(
        enabled=args.swanlab,
        project=args.swanlab_project,
        workspace=args.swanlab_workspace,
        experiment_name=args.swanlab_name or output_dir.name,
        mode=args.swanlab_mode,
        config=config_record,
    )

    initial_eval = evaluate_policy(
        policy,
        args.config,
        episodes=args.eval_episodes,
        num_envs=args.eval_envs,
        device=device,
        seed=args.seed + 100_000,
    )
    if best_eval_key is None:
        best_eval_key = (
            initial_eval['eval_mean_return'],
            -initial_eval['eval_collision_rate'],
            initial_eval['eval_coverage_rate'],
        )
        best_eval_return = initial_eval['eval_mean_return']
        best_eval_iteration = start_iteration
    initial_record: Dict[str, object] = {
        'phase': 'initial_evaluation',
        'iteration': start_iteration,
        'seed': args.seed,
        'num_envs': args.num_envs,
        'rollout_steps': args.steps,
        'environment_transitions': 0,
        'agent_transitions': 0,
        'best_eval_return': best_eval_return,
        'best_eval_iteration': best_eval_iteration,
        **initial_eval,
    }
    if start_iteration == 0 and not metrics_path.exists():
        with metrics_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(initial_record, ensure_ascii=False) + '\n')
        _append_metrics_csv(output_dir / 'metrics.csv', initial_record)
        payload: Dict[str, object] = {
            'iteration': start_iteration,
            'entropy_schedule_step': entropy_schedule_step,
            'entropy_schedule': {
                'start': args.entropy_coef_start,
                'end': args.entropy_coef_end,
                'iterations': args.entropy_decay_iterations,
            },
            'policy': policy.state_dict(),
            'optimizer': trainer.optimizer.state_dict(),
            'best_eval_return': best_eval_return,
            'best_eval_key': best_eval_key,
            'best_eval_iteration': best_eval_iteration,
            'arguments': config_record,
            'environment_rng_state': env.env._generator.get_state(),
            'torch_rng_state': torch.get_rng_state(),
            'cuda_rng_state': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
        }
        _save_checkpoint(output_dir / 'checkpoint_latest.pt', payload)
        _save_checkpoint(output_dir / 'checkpoint_best.pt', payload)
    print(
        json.dumps(
            {
                key: initial_record.get(key)
                for key in (
                    'phase', 'iteration', 'eval_seed', 'eval_mean_return',
                    'eval_mean_length', 'eval_collision_rate',
                    'eval_obstacle_collision_rate', 'eval_boundary_collision_rate',
                    'eval_coverage_rate', 'eval_success_rate',
                    'eval_movement_zero_rate', 'eval_commanded_translation_norm_mean',
                )
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    _log_swanlab(swanlab, initial_record)

    last_eval_record = initial_record
    for iteration in range(start_iteration + 1, start_iteration + args.iterations + 1):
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
            'phase': 'train',
            'iteration': iteration,
            'seed': args.seed,
            'num_envs': args.num_envs,
            'rollout_steps': args.steps,
            'environment_transitions': args.num_envs * args.steps,
            'agent_transitions': args.num_envs * args.steps * env.num_cameras,
            'detach_gap': args.detach_gap,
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
                seed=args.seed + 100_000,
            )
            record.update(evaluation)
            last_eval_record = {
                'phase': 'periodic_evaluation',
                'iteration': iteration,
                'seed': args.seed,
                **evaluation,
            }
            eval_key = (
                evaluation['eval_mean_return'],
                -evaluation['eval_collision_rate'],
                evaluation['eval_coverage_rate'],
            )
            if best_eval_key is None or eval_key > tuple(best_eval_key):
                best_eval_key = eval_key
                best_eval_return = evaluation['eval_mean_return']
                best_eval_iteration = iteration

        record['best_eval_return'] = best_eval_return if math.isfinite(best_eval_return) else None
        record['best_eval_iteration'] = best_eval_iteration
        record['phase'] = 'train_and_eval' if 'eval_mean_return' in record else 'train'
        record['iteration_seconds'] = time.perf_counter() - start_time
        with metrics_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            stream.flush()
        _append_metrics_csv(output_dir / 'metrics.csv', record)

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
            'best_eval_return': best_eval_return,
            'best_eval_key': best_eval_key,
            'best_eval_iteration': best_eval_iteration,
            'arguments': config_record,
            'environment_rng_state': env.env._generator.get_state(),
            'torch_rng_state': torch.get_rng_state(),
            'cuda_rng_state': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
        }
        _save_checkpoint(output_dir / 'checkpoint_latest.pt', payload)
        if (
            'eval_mean_return' in record
            and best_eval_iteration == iteration
        ):
            _save_checkpoint(output_dir / 'checkpoint_best.pt', payload)
        progress_keys = (
            'phase', 'iteration', 'iteration_seconds', 'mean_reward',
            'raw_env_reward_mean', 'movement_penalty_mean',
            'rollout_zero_movement_action_rate', 'commanded_translation_norm_mean',
            'entropy_pan_zoom', 'entropy_movement', 'value_loss',
            'value_explained_variance', 'value_prediction_rmse', 'approx_kl',
            'clip_fraction', 'grad_norm', 'collision_episode_rate',
            'mean_first_collision_step', 'completed_episode_coverage_rate',
            'completed_episode_success_rate', 'eval_mean_return', 'eval_collision_rate',
            'eval_coverage_rate', 'eval_success_rate', 'eval_movement_zero_rate',
            'best_eval_iteration',
        )
        print(
            json.dumps(
                {key: record.get(key) for key in progress_keys if key in record},
                ensure_ascii=False,
            ),
            flush=True,
        )
        _log_swanlab(swanlab, record)

    run_summary = {
        'output_dir': str(output_dir.resolve()),
        'iterations_completed': start_iteration + args.iterations,
        'last_evaluation': last_eval_record,
        'best_eval_return': best_eval_return,
        'best_eval_iteration': best_eval_iteration,
        'best_eval_key': best_eval_key,
        'metrics_files': ['metrics.jsonl', 'metrics.csv'],
        'latest_checkpoint': 'checkpoint_latest.pt',
        'best_checkpoint': 'checkpoint_best.pt',
    }
    (output_dir / 'run_summary.json').write_text(
        json.dumps(run_summary, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    if swanlab is not None:
        swanlab.finish()
    print(f'Artifacts saved in: {output_dir.resolve()}')


if __name__ == '__main__':
    main()
