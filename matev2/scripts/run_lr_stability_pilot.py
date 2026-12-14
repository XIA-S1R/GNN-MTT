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


def seed_everything(seed: int, device: torch.device) -> None:
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)


def atomic_save(path: Path, payload: Dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def run_arm(
    *,
    arm: str,
    learning_rate: float,
    entropy_coef: float,
    ppo_epochs: int,
    seed: int,
    args,
    checkpoint: Dict[str, object],
    device: torch.device,
    output_root: Path,
) -> Dict[str, object]:
    seed_everything(seed, device)
    env = TorchMultiCamera(args.config, num_envs=args.num_envs, device=device, seed=seed)
    policy = CommunicationPolicy(env.observation_dim, hidden_dim=128, gat_dim=256, action_dim=25)
    policy = policy.to(device)
    policy.load_state_dict(checkpoint['policy'])
    trainer = PPOTrainer(
        policy,
        env,
        learning_rate=learning_rate,
        value_coef=0.5,
        entropy_coef=entropy_coef,
        ppo_epochs=ppo_epochs,
        detach_gap=600,
    )

    run_dir = output_root / f'seed-{seed}-{arm}'
    run_dir.mkdir(parents=True, exist_ok=False)
    metrics_path = run_dir / 'metrics.jsonl'
    evaluation_rows: List[Dict[str, float]] = []

    def evaluate(iteration: int) -> Dict[str, float]:
        metrics = evaluate_policy(
            policy,
            args.config,
            episodes=args.eval_episodes,
            num_envs=min(args.eval_envs, args.eval_episodes),
            device=device,
            seed=seed + 100_000 + iteration,
        )
        metrics['iteration'] = float(iteration)
        evaluation_rows.append(metrics)
        return metrics

    initial_eval = evaluate(0)
    print(json.dumps({'seed': seed, 'arm': arm, 'evaluation': initial_eval}), flush=True)

    for iteration in range(1, args.iterations + 1):
        rollout = trainer.collect_rollout(args.steps)
        before = policy_stats(policy, rollout, trainer)
        update_stats = trainer.update(rollout)
        after = policy_stats(policy, rollout, trainer)
        record: Dict[str, object] = {
            'seed': seed,
            'arm': arm,
            'learning_rate': learning_rate,
            'entropy_coef': entropy_coef,
            'ppo_epochs': ppo_epochs,
            'iteration': iteration,
            'num_envs': args.num_envs,
            'rollout_steps': args.steps,
            'environment_transitions': args.num_envs * args.steps,
            'before_update_policy': before,
            'after_update_policy': after,
            **update_stats,
        }
        if iteration % args.eval_every == 0 or iteration == args.iterations:
            record.update(evaluate(iteration))
        with metrics_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            stream.flush()

        atomic_save(
            run_dir / 'checkpoint_latest.pt',
            {
                'iteration': iteration,
                'policy': policy.state_dict(),
                'optimizer': trainer.optimizer.state_dict(),
                'seed': seed,
                'arm': arm,
                'learning_rate': learning_rate,
                'entropy_coef': entropy_coef,
                'ppo_epochs': ppo_epochs,
                'torch_rng_state': torch.get_rng_state(),
                'cuda_rng_state': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
                'environment_rng_state': env.env._generator.get_state(),
            },
        )
        print(json.dumps(record, ensure_ascii=False), flush=True)

    final_eval = evaluation_rows[-1]
    summary = {
        'seed': seed,
        'arm': arm,
        'learning_rate': learning_rate,
        'entropy_coef': entropy_coef,
        'ppo_epochs': ppo_epochs,
        'iterations': args.iterations,
        'initial_eval': initial_eval,
        'final_eval': final_eval,
        'final_policy_entropy': after,
        'final_grad_norm_pre_clip': update_stats['grad_norm'],
        'final_approx_kl_pre_step': update_stats['approx_kl'],
        'final_clip_fraction_pre_step': update_stats['clip_fraction'],
    }
    (run_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    del trainer, policy, env
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return summary


def resume_arm(*, run_dir: Path, args, checkpoint: Dict[str, object], device: torch.device):
    saved = torch.load(run_dir / 'checkpoint_latest.pt', map_location=device, weights_only=False)
    start_iteration = int(saved['iteration'])
    if start_iteration >= args.iterations:
        raise ValueError(f'{run_dir} is already complete at iteration {start_iteration}.')
    seed = int(saved['seed'])
    arm = str(saved['arm'])
    learning_rate = float(saved['learning_rate'])
    entropy_coef = float(saved.get('entropy_coef', 0.0))
    ppo_epochs = int(saved.get('ppo_epochs', 5))

    env = TorchMultiCamera(args.config, num_envs=args.num_envs, device=device, seed=seed)
    policy = CommunicationPolicy(env.observation_dim, hidden_dim=128, gat_dim=256, action_dim=25)
    policy = policy.to(device)
    policy.load_state_dict(saved['policy'])
    trainer = PPOTrainer(
        policy,
        env,
        learning_rate=learning_rate,
        value_coef=0.5,
        entropy_coef=entropy_coef,
        ppo_epochs=ppo_epochs,
        detach_gap=600,
    )
    trainer.optimizer.load_state_dict(saved['optimizer'])
    env.env._generator.set_state(saved['environment_rng_state'].cpu())

    initial_policy = CommunicationPolicy(
        env.observation_dim, hidden_dim=128, gat_dim=256, action_dim=25
    ).to(device)
    initial_policy.load_state_dict(checkpoint['policy'])
    initial_eval = evaluate_policy(
        initial_policy,
        args.config,
        episodes=args.eval_episodes,
        num_envs=min(args.eval_envs, args.eval_episodes),
        device=device,
        seed=seed + 100_000,
    )
    initial_eval['iteration'] = 0.0
    del initial_policy

    torch.set_rng_state(saved['torch_rng_state'].cpu())
    if device.type == 'cuda' and saved.get('cuda_rng_state') is not None:
        torch.cuda.set_rng_state_all([state.cpu() for state in saved['cuda_rng_state']])

    metrics_path = run_dir / 'metrics.jsonl'
    previous_rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    if len(previous_rows) != start_iteration:
        raise ValueError(
            f'{run_dir} has {len(previous_rows)} metric rows but checkpoint iteration '
            f'{start_iteration}; refusing a mismatched resume.'
        )
    evaluation_rows: List[Dict[str, float]] = [initial_eval]
    evaluation_rows.extend(
        {key: value for key, value in row.items() if key.startswith('eval_') or key == 'iteration'}
        for row in previous_rows
        if 'eval_episodes' in row
    )

    for iteration in range(start_iteration + 1, args.iterations + 1):
        rollout = trainer.collect_rollout(args.steps)
        before = policy_stats(policy, rollout, trainer)
        update_stats = trainer.update(rollout)
        after = policy_stats(policy, rollout, trainer)
        record: Dict[str, object] = {
            'seed': seed,
            'arm': arm,
            'learning_rate': learning_rate,
            'entropy_coef': entropy_coef,
            'ppo_epochs': ppo_epochs,
            'iteration': iteration,
            'num_envs': args.num_envs,
            'rollout_steps': args.steps,
            'environment_transitions': args.num_envs * args.steps,
            'before_update_policy': before,
            'after_update_policy': after,
            **update_stats,
        }
        if iteration % args.eval_every == 0 or iteration == args.iterations:
            evaluation = evaluate_policy(
                policy,
                args.config,
                episodes=args.eval_episodes,
                num_envs=min(args.eval_envs, args.eval_episodes),
                device=device,
                seed=seed + 100_000 + iteration,
            )
            evaluation['iteration'] = float(iteration)
            evaluation_rows.append(evaluation)
            record.update(evaluation)
        with metrics_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            stream.flush()
        saved.update(
            {
                'iteration': iteration,
                'policy': policy.state_dict(),
                'optimizer': trainer.optimizer.state_dict(),
                'torch_rng_state': torch.get_rng_state(),
                'cuda_rng_state': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
                'environment_rng_state': env.env._generator.get_state(),
            }
        )
        atomic_save(run_dir / 'checkpoint_latest.pt', saved)
        print(json.dumps(record, ensure_ascii=False), flush=True)

    summary = {
        'seed': seed,
        'arm': arm,
        'learning_rate': learning_rate,
        'entropy_coef': entropy_coef,
        'ppo_epochs': ppo_epochs,
        'iterations': args.iterations,
        'initial_eval': initial_eval,
        'final_eval': evaluation_rows[-1],
        'final_policy_entropy': after,
        'final_grad_norm_pre_clip': update_stats['grad_norm'],
        'final_approx_kl_pre_step': update_stats['approx_kl'],
        'final_clip_fraction_pre_step': update_stats['clip_fraction'],
    }
    (run_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    del trainer, policy, env
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Matched-seed short PPO comparison varying one optimizer setting.'
    )
    parser.add_argument(
        '--checkpoint',
        type=Path,
        default=Path('runs/mate4v8-9-20261103-165600/checkpoint_best.pt'),
    )
    parser.add_argument('--config', default='MATE-4v8-9.yaml')
    parser.add_argument('--num-envs', type=int, default=4)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--seeds', type=int, nargs='+', default=[20261110, 20261111, 20261112])
    parser.add_argument('--eval-every', type=int, default=5)
    parser.add_argument('--eval-episodes', type=int, default=4)
    parser.add_argument('--eval-envs', type=int, default=4)
    parser.add_argument('--device', default='auto')
    parser.add_argument(
        '--vary', choices=['learning-rate', 'entropy-coef', 'ppo-epochs'],
        default='learning-rate',
    )
    parser.add_argument('--values', type=float, nargs='+')
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--entropy-coef', type=float, default=0.0)
    parser.add_argument('--ppo-epochs', type=int, default=5)
    parser.add_argument('--resume-run-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()

    default_values = {
        'learning-rate': [5e-3, 3e-4],
        'entropy-coef': [0.0, 0.01],
        'ppo-epochs': [3, 5],
    }
    values = args.values if args.values is not None else default_values[args.vary]
    if args.vary == 'ppo-epochs':
        values = [int(value) for value in values]
    if args.vary == 'learning-rate' and any(value <= 0 for value in values):
        parser.error('learning-rate values must be positive.')
    if args.vary == 'entropy-coef' and any(value < 0 for value in values):
        parser.error('entropy-coef values must be non-negative.')
    if args.vary == 'ppo-epochs' and any(value <= 0 for value in values):
        parser.error('ppo-epochs values must be positive integers.')
    args.output_dir = args.output_dir or Path(
        f"runs/{args.vary}-pilot-20261110"
    )

    if not args.checkpoint.exists():
        parser.error(f'checkpoint not found: {args.checkpoint}')
    if min(args.num_envs, args.steps, args.iterations, args.eval_every, args.eval_episodes) <= 0:
        parser.error('environment count, steps, iterations, and evaluation settings must be positive.')
    if args.resume_run_dir is None and args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f'output directory is not empty: {args.output_dir}')
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        'cuda' if args.device == 'auto' and torch.cuda.is_available()
        else 'cpu' if args.device == 'auto'
        else args.device
    )
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    checkpoint_iteration = int(checkpoint.get('iteration', -1))
    if args.resume_run_dir is not None:
        resume_arm(
            run_dir=args.resume_run_dir,
            args=args,
            checkpoint=checkpoint,
            device=device,
        )
        run_summaries = [
            json.loads(path.read_text(encoding='utf-8'))
            for path in sorted(args.output_dir.glob('seed-*/summary.json'))
        ]
        payload = {
            'protocol': {
                'checkpoint': str(args.checkpoint),
                'checkpoint_iteration': checkpoint_iteration,
                'config': args.config,
                'seeds': args.seeds,
                'num_envs': args.num_envs,
                'rollout_steps': args.steps,
                'iterations_per_arm_seed': args.iterations,
                'matched_seed_pairs': True,
                'only_changed_parameter': args.vary,
                'values': values,
                'base_settings': {
                    'learning_rate': args.learning_rate,
                    'entropy_coef': args.entropy_coef,
                    'ppo_epochs': args.ppo_epochs,
                    'value_coef': 0.5,
                    'detach_gap': 600,
                },
                'device': str(device),
            },
            'summaries': run_summaries,
        }
        (args.output_dir / 'summary.json').write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8'
        )
        print(f'Pilot artifacts saved in: {args.output_dir.resolve()}')
        return

    summaries = []
    for seed in args.seeds:
        for value in values:
            learning_rate = value if args.vary == 'learning-rate' else args.learning_rate
            entropy_coef = value if args.vary == 'entropy-coef' else args.entropy_coef
            ppo_epochs = int(value) if args.vary == 'ppo-epochs' else args.ppo_epochs
            arm = f'{args.vary}-{value:g}'
            summaries.append(
                run_arm(
                    arm=arm,
                    learning_rate=learning_rate,
                    entropy_coef=entropy_coef,
                    ppo_epochs=ppo_epochs,
                    seed=seed,
                    args=args,
                    checkpoint=checkpoint,
                    device=device,
                    output_root=args.output_dir,
                )
            )
    payload = {
        'protocol': {
            'checkpoint': str(args.checkpoint),
            'checkpoint_iteration': checkpoint_iteration,
            'config': args.config,
            'seeds': args.seeds,
            'num_envs': args.num_envs,
            'rollout_steps': args.steps,
            'iterations_per_arm_seed': args.iterations,
            'matched_seed_pairs': True,
            'only_changed_parameter': args.vary,
            'values': values,
            'base_settings': {
                'learning_rate': args.learning_rate,
                'entropy_coef': args.entropy_coef,
                'ppo_epochs': args.ppo_epochs,
                'value_coef': 0.5,
                'detach_gap': 600,
            },
            'device': str(device),
        },
        'summaries': summaries,
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    print(f'Pilot artifacts saved in: {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
