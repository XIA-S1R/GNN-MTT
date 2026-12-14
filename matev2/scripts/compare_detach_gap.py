from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mate.algorithms.model import CommunicationPolicy
from mate.algorithms.ppo import PPOTrainer
from mate.multicamera import TorchMultiCamera


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Compare recurrent gradient truncation on one fixed PPO rollout.'
    )
    parser.add_argument(
        '--checkpoint',
        type=Path,
        default=Path('runs/mate4v8-9-20261103-165600/checkpoint_best.pt'),
    )
    parser.add_argument('--config', default='MATE-4v8-9.yaml')
    parser.add_argument('--num-envs', type=int, default=4)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--seed', type=int, default=20261109)
    parser.add_argument(
        '--output',
        type=Path,
        default=Path('runs/detach-gap-comparison-20261109/results.json'),
    )
    args = parser.parse_args()

    if args.num_envs <= 0 or args.steps <= 0:
        parser.error('--num-envs and --steps must be positive.')
    if not args.checkpoint.exists():
        parser.error(f'checkpoint not found: {args.checkpoint}')

    device = torch.device(
        'cuda' if args.device == 'auto' and torch.cuda.is_available()
        else 'cpu' if args.device == 'auto'
        else args.device
    )
    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    env = TorchMultiCamera(
        args.config, num_envs=args.num_envs, device=device, seed=args.seed
    )
    base_policy = CommunicationPolicy(env.observation_dim).to(device)
    base_policy.load_state_dict(checkpoint['policy'])

    collector = PPOTrainer(
        base_policy,
        env,
        learning_rate=3e-4,
        ppo_epochs=1,
        entropy_coef=0.0,
        detach_gap=600,
    )
    rollout = collector.collect_rollout(args.steps)

    results = []
    for gap in (20, 50, 100, 600, None):
        policy = CommunicationPolicy(env.observation_dim).to(device)
        policy.load_state_dict(checkpoint['policy'])
        trainer = PPOTrainer(
            policy,
            env,
            learning_rate=3e-4,
            ppo_epochs=1,
            entropy_coef=0.0,
            detach_gap=gap,
        )
        before = {name: parameter.detach().clone() for name, parameter in policy.named_parameters()}
        stats = trainer.update(rollout)
        delta_sq = torch.zeros((), device=device)
        with torch.no_grad():
            for name, parameter in policy.named_parameters():
                delta_sq += (parameter - before[name]).square().sum()
        results.append(
            {
                'detach_gap': gap,
                'loss': stats['loss'],
                'policy_loss': stats['policy_loss'],
                'value_loss': stats['value_loss'],
                'grad_norm_pre_clip': stats['grad_norm'],
                'parameter_delta_l2': float(delta_sq.sqrt()),
                'approx_kl_before_step': stats['approx_kl'],
                'clip_fraction_before_step': stats['clip_fraction'],
                **{
                    key: value
                    for key, value in stats.items()
                    if key.startswith('grad_norm_')
                },
            }
        )

    payload: Dict[str, object] = {
        'protocol': {
            'checkpoint': str(args.checkpoint),
            'checkpoint_iteration': int(checkpoint.get('iteration', -1)),
            'config': args.config,
            'seed': args.seed,
            'num_envs': args.num_envs,
            'rollout_steps': args.steps,
            'ppo_epochs': 1,
            'learning_rate': 3e-4,
            'entropy_coef': 0.0,
            'same_rollout_for_all_gaps': True,
            'fresh_adam_per_gap': True,
            'device': str(device),
        },
        'results': results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(json.dumps(payload, indent=2))
    print(f'Results saved to: {args.output.resolve()}')


if __name__ == '__main__':
    main()
