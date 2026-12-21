from __future__ import annotations

import argparse
import math
from typing import Dict

import torch

from mate.algorithms.model import CommunicationPolicy
from mate.algorithms.ppo import PPOTrainer
from mate.multicamera import TorchMultiCamera


def run_smoke(
    *, num_envs: int = 2, steps: int = 8, device: str = 'cpu', seed: int = 0
) -> Dict[str, float]:
    torch.manual_seed(seed)
    env = TorchMultiCamera(
        'MATE-4v8-9.yaml', num_envs=num_envs, device=device, seed=seed
    )
    policy = CommunicationPolicy(
        env.observation_dim,
        hidden_dim=256,
        gat_dim=256,
        action_dim=25,
        entity_layout=(env.num_cameras, env.env.num_targets, env.env.num_obstacles),
    ).to(env.device)
    trainer = PPOTrainer(policy, env)
    stats = trainer.train_iteration(steps)
    non_finite = [key for key, value in stats.items() if not math.isfinite(value)]
    if non_finite:
        raise RuntimeError(f'Smoke run produced non-finite metrics: {non_finite}.')
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description='Run one short 4-UAV PPO smoke update.')
    parser.add_argument('--num-envs', type=int, default=2)
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.num_envs <= 0 or args.steps <= 0:
        parser.error('--num-envs and --steps must be positive.')
    stats = run_smoke(
        num_envs=args.num_envs, steps=args.steps, device=args.device, seed=args.seed
    )
    print('4-UAV PPO smoke update:')
    for key in sorted(stats):
        print(f'  {key}: {stats[key]:.6g}')


if __name__ == '__main__':
    main()
