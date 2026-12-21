from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mate.algorithms.model import CommunicationPolicy
from mate.algorithms.ppo import PPOTrainer
from mate.multicamera import TorchMultiCamera


def _device(value: str) -> torch.device:
    if value == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(value)


@torch.no_grad()
def policy_stats(policy: CommunicationPolicy, rollout, trainer: PPOTrainer) -> Dict[str, float]:
    hidden = rollout.initial_hidden
    previous_done = torch.zeros(
        rollout.observations.size(1), device=rollout.observations.device, dtype=torch.bool
    )
    pan_entropies, movement_entropies = [], []
    pan_modes, movement_modes = [], []
    pan_actions, movement_actions = [], []
    for timestep in range(rollout.observations.size(0)):
        output = policy.evaluate_actions(
            rollout.observations[timestep], rollout.actions[timestep], hidden,
            reset_mask=previous_done, gumbel_noise=rollout.gumbel_noise[timestep],
        )
        pan_distribution = torch.distributions.Categorical(logits=output.logits[..., 0, :])
        movement_distribution = torch.distributions.Categorical(logits=output.logits[..., 1, :])
        pan_entropies.append(pan_distribution.entropy())
        movement_entropies.append(movement_distribution.entropy())
        pan_modes.append(output.logits[..., 0, :].argmax(dim=-1).flatten().cpu())
        movement_modes.append(output.logits[..., 1, :].argmax(dim=-1).flatten().cpu())
        pan_actions.append(rollout.actions[timestep, ..., 0].flatten().cpu())
        movement_actions.append(rollout.actions[timestep, ..., 1].flatten().cpu())
        hidden = output.next_hidden
        if trainer.detach_gap is not None and (timestep + 1) % trainer.detach_gap == 0:
            hidden = hidden.detach()
        previous_done = rollout.dones[timestep].any(dim=-1)

    def concentration(values: Iterable[torch.Tensor]) -> float:
        counts = Counter(torch.cat(list(values)).tolist())
        total = sum(counts.values())
        return max(counts.values()) / total if total else 0.0

    return {
        'pan_zoom_entropy': float(torch.cat([x.reshape(-1) for x in pan_entropies]).mean()),
        'movement_entropy': float(torch.cat([x.reshape(-1) for x in movement_entropies]).mean()),
        'pan_zoom_mode_share': concentration(pan_modes),
        'movement_mode_share': concentration(movement_modes),
        'rollout_pan_zoom_action_mode_share': concentration(pan_actions),
        'rollout_movement_action_mode_share': concentration(movement_actions),
        'rollout_zero_movement_action_rate': float((torch.cat(movement_actions) == 12).float().mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Compare PPO settings on one fixed rollout.')
    parser.add_argument('--checkpoint', type=Path, default=Path('runs/mate4v8-9-20261103-165600/checkpoint_best.pt'))
    parser.add_argument('--config', default='MATE-4v8-9.yaml')
    parser.add_argument('--num-envs', type=int, default=4)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--seed', type=int, default=20261110)
    parser.add_argument('--output', type=Path, default=Path('runs/optimization-settings-comparison-20261110/results.json'))
    args = parser.parse_args()
    if not args.checkpoint.exists():
        parser.error(f'checkpoint not found: {args.checkpoint}')

    device = _device(args.device)
    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    env = TorchMultiCamera(args.config, num_envs=args.num_envs, device=device, seed=args.seed)
    base_policy = CommunicationPolicy(env.observation_dim).to(device)
    base_policy.load_state_dict(checkpoint['policy'])
    collector = PPOTrainer(
        base_policy, env, learning_rate=3e-4, ppo_epochs=1,
        entropy_coef=0.01, value_coef=0.05, detach_gap=100,
    )
    rollout = collector.collect_rollout(args.steps)
    settings = [
        {'name': 'current', 'learning_rate': 5e-3, 'value_coef': 0.5, 'ppo_epochs': 5, 'entropy_coef': 0.0, 'detach_gap': 600},
        {'name': 'lower_lr', 'learning_rate': 3e-4, 'value_coef': 0.5, 'ppo_epochs': 5, 'entropy_coef': 0.0, 'detach_gap': 600},
        {'name': 'lower_value_coef', 'learning_rate': 5e-3, 'value_coef': 0.05, 'ppo_epochs': 5, 'entropy_coef': 0.0, 'detach_gap': 600},
        {'name': 'stable_candidate', 'learning_rate': 3e-4, 'value_coef': 0.05, 'ppo_epochs': 3, 'entropy_coef': 0.01, 'detach_gap': 100},
        {'name': 'low_value_candidate', 'learning_rate': 3e-4, 'value_coef': 0.01, 'ppo_epochs': 3, 'entropy_coef': 0.01, 'detach_gap': 100},
        {'name': 'entropy_only', 'learning_rate': 5e-3, 'value_coef': 0.5, 'ppo_epochs': 5, 'entropy_coef': 0.01, 'detach_gap': 600},
    ]
    results = []
    for setting in settings:
        policy = CommunicationPolicy(env.observation_dim).to(device)
        policy.load_state_dict(checkpoint['policy'])
        trainer = PPOTrainer(policy, env, **{k: v for k, v in setting.items() if k != 'name'})
        before = policy_stats(policy, rollout, trainer)
        stats = trainer.update(rollout)
        after = policy_stats(policy, rollout, trainer)
        result = {
            **setting, 'before': before, 'after': after,
            'loss': stats['loss'], 'policy_loss': stats['policy_loss'],
            'value_loss': stats['value_loss'], 'grad_norm_pre_clip': stats['grad_norm'],
            'approx_kl_before_step': stats['approx_kl'],
            'clip_fraction_before_step': stats['clip_fraction'],
            **{k: v for k, v in stats.items() if k.startswith('grad_norm_')},
        }
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)

    payload = {
        'protocol': {
            'checkpoint': str(args.checkpoint),
            'checkpoint_iteration': int(checkpoint.get('iteration', -1)),
            'config': args.config, 'seed': args.seed,
            'num_envs': args.num_envs, 'rollout_steps': args.steps,
            'same_rollout_for_all_settings': True, 'fresh_adam_per_setting': True,
            'device': str(device),
        },
        'rollout_summary': {
            'mean_reward': float(rollout.rewards.mean()),
            'mean_return': float(rollout.returns.mean()),
            'collision_rate': float(rollout.collisions.float().mean()),
        },
        'results': results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'Results saved to: {args.output.resolve()}')


if __name__ == '__main__':
    main()
