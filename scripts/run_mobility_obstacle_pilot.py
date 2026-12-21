from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compare_optimization_settings import policy_stats
from mate.algorithms.model import CommunicationPolicy
from mate.algorithms.ppo import PPOTrainer
from mate.algorithms.train import evaluate_policy
from mate.multicamera import TorchMultiCamera


ARMS = (
    {'name': 'baseline', 'obstacles': False, 'penalty': 0.0},
    {'name': 'stationary_penalty', 'obstacles': False, 'penalty': 0.02},
    {'name': 'larger_obstacles', 'obstacles': True, 'penalty': 0.0},
    {'name': 'combined', 'obstacles': True, 'penalty': 0.02},
)


def atomic_save(path: Path, payload: Dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def run_arm(args, arm: Dict[str, object], seed: int, checkpoint, device, root: Path):
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    config = args.obstacle_config if arm['obstacles'] else args.base_config
    env = TorchMultiCamera(config, num_envs=args.num_envs, device=device, seed=seed)
    policy = CommunicationPolicy(env.observation_dim, hidden_dim=128, gat_dim=256, action_dim=25)
    policy = policy.to(device)
    policy.load_state_dict(checkpoint['policy'])
    trainer = PPOTrainer(
        policy,
        env,
        learning_rate=3e-4,
        value_coef=0.5,
        entropy_coef=args.entropy_start,
        ppo_epochs=3,
        detach_gap=600,
        zero_movement_penalty=float(arm['penalty']),
    )
    run_dir = root / f"seed-{seed}-{arm['name']}"
    run_dir.mkdir(parents=True, exist_ok=False)
    metrics_path = run_dir / 'metrics.jsonl'
    initial = evaluate_policy(
        policy,
        config,
        episodes=args.eval_episodes,
        num_envs=min(args.eval_envs, args.eval_episodes),
        device=device,
        seed=seed + 100_000,
    )

    final_stats = {}
    for iteration in range(1, args.iterations + 1):
        trainer.entropy_coef = args.entropy_start + (args.entropy_end - args.entropy_start) * min(
            (iteration - 1) / args.entropy_decay_iterations, 1.0
        )
        rollout = trainer.collect_rollout(args.steps)
        before = policy_stats(policy, rollout, trainer)
        update_stats = trainer.update(rollout)
        after = policy_stats(policy, rollout, trainer)
        record: Dict[str, object] = {
            'seed': seed,
            'arm': arm['name'],
            'obstacle_radius_range': [35.0, 115.0] if arm['obstacles'] else [25.0, 100.0],
            'zero_movement_penalty': arm['penalty'],
            'learning_rate': 3e-4,
            'ppo_epochs': 3,
            'value_coef': 0.5,
            'entropy_coef': trainer.entropy_coef,
            'detach_gap': 600,
            'iteration': iteration,
            'num_envs': args.num_envs,
            'rollout_steps': args.steps,
            'rollout_batch_transitions': args.num_envs * args.steps,
            'before_update_policy': before,
            'after_update_policy': after,
            **update_stats,
        }
        if iteration == args.iterations:
            record.update(
                evaluate_policy(
                    policy,
                    config,
                    episodes=args.eval_episodes,
                    num_envs=min(args.eval_envs, args.eval_episodes),
                    device=device,
                    seed=seed + 100_000 + iteration,
                )
            )
        with metrics_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        atomic_save(
            run_dir / 'checkpoint_latest.pt',
            {
                'iteration': iteration,
                'policy': policy.state_dict(),
                'optimizer': trainer.optimizer.state_dict(),
                'seed': seed,
                'arm': arm['name'],
            },
        )
        final_stats = record
        print(json.dumps(record, ensure_ascii=False), flush=True)

    summary = {
        'seed': seed,
        'arm': arm['name'],
        'obstacles': arm['obstacles'],
        'zero_movement_penalty': arm['penalty'],
        'iterations': args.iterations,
        'initial_eval': initial,
        'final_eval': {key: value for key, value in final_stats.items() if key.startswith('eval_')},
        'final_policy': final_stats['after_update_policy'],
        'final_grad_norm_pre_clip': final_stats['grad_norm'],
        'final_approx_kl_pre_step': final_stats['approx_kl'],
        'final_clip_fraction_pre_step': final_stats['clip_fraction'],
    }
    (run_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    del trainer, policy, env
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return summary


def main():
    parser = argparse.ArgumentParser(description='Short matched-seed mobility and obstacle ablation.')
    parser.add_argument('--checkpoint', type=Path, default=Path('runs/mate4v8-9-20261103-165600/checkpoint_best.pt'))
    parser.add_argument('--base-config', default='MATE-4v8-9.yaml')
    parser.add_argument('--obstacle-config', default='MATE-4v8-9-obstacles-moderate.yaml')
    parser.add_argument('--output-dir', type=Path, default=Path('runs/mobility-obstacle-pilot-20261124'))
    parser.add_argument('--seeds', type=int, nargs='+', default=[20261124, 20261125, 20261126])
    parser.add_argument('--num-envs', type=int, default=4)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--iterations', type=int, default=5)
    parser.add_argument('--eval-episodes', type=int, default=4)
    parser.add_argument('--eval-envs', type=int, default=4)
    parser.add_argument('--entropy-start', type=float, default=0.01)
    parser.add_argument('--entropy-end', type=float, default=0.001)
    parser.add_argument('--entropy-decay-iterations', type=int, default=60)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f'checkpoint not found: {args.checkpoint}')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f'output directory is not empty: {args.output_dir}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = (
        torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if args.device == 'auto'
        else torch.device(args.device)
    )
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    summaries: List[Dict[str, object]] = []
    for seed in args.seeds:
        for arm in ARMS:
            summaries.append(run_arm(args, arm, seed, checkpoint, device, args.output_dir))
    protocol = {
        'checkpoint': str(args.checkpoint),
        'checkpoint_iteration': int(checkpoint.get('iteration', -1)),
        'base_config': args.base_config,
        'obstacle_config': args.obstacle_config,
        'seeds': args.seeds,
        'matched_seed_pairs': True,
        'num_envs': args.num_envs,
        'rollout_steps': args.steps,
        'rollout_batch_transitions': args.num_envs * args.steps,
        'iterations_per_arm_seed': args.iterations,
        'optimizer': {
            'learning_rate': 3e-4,
            'ppo_epochs': 3,
            'value_coef': 0.5,
            'entropy_schedule': [args.entropy_start, args.entropy_end, args.entropy_decay_iterations],
            'detach_gap': 600,
        },
        'arms': list(ARMS),
        'device': str(device),
        'summaries': summaries,
    }
    (args.output_dir / 'summary.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    print(f'Pilot results saved in {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
