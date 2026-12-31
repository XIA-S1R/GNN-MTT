from __future__ import annotations

import argparse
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
        include_state=False,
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
    # Only inter-agent contacts keep an episode-level flag: they are rare enough for
    # "touched at least once" to stay informative, unlike the obstacle / boundary flags
    # which saturate at 1.0 for any non-trivial policy and were removed.
    episode_inter_uav = torch.zeros(num_envs, device=device, dtype=torch.bool)
    episode_contact_steps = torch.zeros(num_envs, device=device, dtype=torch.int64)
    # Per-agent obstacle touches summed over the episode. The episode-level flag is
    # "any agent touched once", which hides progress on obstacle avoidance; this counts
    # (agent, step) pairs instead.
    episode_obstacle_agent_steps = torch.zeros(
        num_envs, device=device, dtype=torch.int64
    )
    episode_inter_uav_agent_steps = torch.zeros(
        num_envs, device=device, dtype=torch.int64
    )
    # Rising-edge obstacle contacts per agent: separates "leaned on one obstacle for 300
    # steps" from "bounced into 20 different obstacles".
    episode_obstacle_agent_hits = torch.zeros(num_envs, device=device, dtype=torch.int64)
    records: List[Dict[str, float]] = []
    graph_density_sum = torch.zeros((), device=device, dtype=torch.float64)
    expected_density_sum = torch.zeros((), device=device, dtype=torch.float64)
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
                validate=False,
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
            episode_contact_steps += info['collision'].to(torch.int64)
            episode_obstacle_agent_steps += info['agent_collision_obstacle'].to(torch.int64).sum(dim=-1)
            episode_inter_uav_agent_steps += info['agent_collision_inter_uav'].to(torch.int64).sum(dim=-1)
            episode_obstacle_agent_hits += info['agent_obstacle_hit'].to(torch.int64).sum(dim=-1)
            episode_inter_uav |= info['collision_inter_uav']
            graph_density_sum += output.graph_density.mean().to(torch.float64)
            expected_density_sum += output.edge_prob_mean.mean().to(torch.float64)
            graph_density_steps += 1

            if 'done_indices' in info:
                for row in info['done_indices'].tolist():
                    records.append(
                        {
                            'return': float(episode_returns[row]),
                            'task_return': float(episode_task_returns[row]),
                            'safety_cost': float(episode_safety_costs[row]),
                            'hit_cost': float(episode_hit_costs[row]),
                            'clearance_cost': float(episode_clearance_costs[row]),
                            'boundary_cost': float(episode_boundary_costs[row]),
                            'collision_inter_uav': float(episode_inter_uav[row]),
                            'contact_steps': float(episode_contact_steps[row]),
                            'agent_obstacle_step_rate': float(
                                episode_obstacle_agent_steps[row]
                            )
                            / max(float(episode_lengths[row]) * env.num_cameras, 1.0),
                            'agent_inter_uav_step_rate': float(
                                episode_inter_uav_agent_steps[row]
                            )
                            / max(float(episode_lengths[row]) * env.num_cameras, 1.0),
                            'agent_obstacle_hits': float(episode_obstacle_agent_hits[row])
                            / float(env.num_cameras),
                            'mean_coverage_rate': float(info['mean_coverage_rate'][row]),
                            'success_rate': float(info['success_rate'][row]),
                            'raw_success_rate': float(
                                info.get('raw_success_rate', info['success_rate'])[row]
                            ),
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
                    episode_inter_uav[row] = False
                    episode_contact_steps[row] = 0
                    episode_obstacle_agent_steps[row] = 0
                    episode_inter_uav_agent_steps[row] = 0
                    episode_obstacle_agent_hits[row] = 0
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

    graph_density_mean = float(graph_density_sum) / max(graph_density_steps, 1)
    expected_density_mean = float(expected_density_sum) / max(graph_density_steps, 1)
    return {
        'eval_episodes': float(len(records)),
        'eval_mean_return': mean('return'),
        'eval_mean_task_return': mean('task_return'),
        'eval_mean_safety_cost': mean('safety_cost'),
        'eval_mean_hit_cost': mean('hit_cost'),
        'eval_mean_clearance_cost': mean('clearance_cost'),
        'eval_mean_boundary_cost': mean('boundary_cost'),
        'eval_agent_obstacle_step_rate': mean('agent_obstacle_step_rate'),
        'eval_agent_inter_uav_step_rate': mean('agent_inter_uav_step_rate'),
        'eval_agent_obstacle_hits': mean('agent_obstacle_hits'),
        'eval_inter_uav_collision_rate': mean('collision_inter_uav'),
        'eval_contact_steps': mean('contact_steps'),
        'eval_mean_coverage_rate': mean('mean_coverage_rate'),
        'eval_success_rate': mean('success_rate'),
        'eval_raw_success_rate': mean('raw_success_rate'),
        'eval_tracking_progress': mean('tracking_progress'),
        'eval_graph_density': graph_density_mean,
        'eval_expected_density': expected_density_mean,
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


_SWANLAB_SKIP = {
    'iteration', 'seed', 'num_envs', 'rollout_steps', 'environment_transitions',
    'agent_transitions', 'entropy_schedule_step', 'best_eval_iteration',
    'eval_seed', 'eval_episodes',
}


def _swanlab_payload(record: Dict[str, object]) -> Dict[str, float]:
    """Finite scalar fields of one training record as SwanLab metrics (step = iteration)."""

    payload: Dict[str, float] = {}
    for key, value in record.items():
        if key in _SWANLAB_SKIP:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        numeric = float(value)
        if math.isfinite(numeric):
            payload[key] = numeric
    payload['is_evaluation'] = 1.0 if 'eval_success_rate' in record else 0.0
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
    init_parameters = inspect.signature(swanlab.init).parameters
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
        mode_choices = getattr(init_parameters['mode'].annotation, '__args__', ())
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
    parser.add_argument('--learning-rate', type=float, default=5e-3)
    parser.add_argument(
        '--scheduler-lr',
        type=float,
        default=2e-4,
        help='separate Adam learning rate for policy.scheduler (edge_mlp) to prevent single-update collapse',
    )
    parser.add_argument(
        '--scheduler-weight-decay',
        type=float,
        default=1e-4,
        help='AdamW decoupled weight decay applied to policy.scheduler to prevent logit drift into saturation',
    )
    parser.add_argument(
        '--scheduler-init-open-bias',
        type=float,
        default=None,
        help='optional initial [0.0, b] bias on GraphScheduler.edge_mlp[-1] (e.g. 0.8 -> p0 ~ 0.69 on unfreeze)',
    )
    parser.add_argument(
        '--graph-grad-mode',
        choices=('st', 'st_epoch0', 'ppo'),
        default='st',
        help='graph scheduler gradient estimator: legacy ST, locked-graph Epoch-0 ST, or Discrete-Graph PPO',
    )
    parser.add_argument(
        '--num-minibatches',
        type=int,
        default=4,
        help='number of environment-dimension minibatches per PPO epoch (keeps sequences intact)',
    )
    parser.add_argument(
        '--lr-end',
        type=float,
        default=None,
        help='optional final actor learning rate for annealing; None keeps learning rates constant',
    )
    parser.add_argument(
        '--lr-decay-iterations',
        type=int,
        default=None,
        help='iterations over which learning rates anneal to --lr-end; defaults to --iterations',
    )
    parser.add_argument(
        '--lr-schedule',
        choices=('cosine', 'linear'),
        default='cosine',
        help='learning rate annealing curve when --lr-end is set',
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
        help='optional epoch-mean Schulman k3 KL threshold checked at the end of each PPO epoch (stops remaining actor epochs only); None disables',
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
        '--task-completion-bonus',
        type=float,
        default=TASK_COMPLETION_BONUS,
        help='team reward bonus awarded once when a target reaches checking_step (Psi_m)',
    )
    parser.add_argument(
        '--tracking-base-reward',
        type=float,
        default=TRACKING_BASE_REWARD,
        help='baseline per-step tracking reward w_0 in (w_0 + w_2 * rho^2) * exp(-eps*(N-1))',
    )
    parser.add_argument(
        '--tracking-progress-reward',
        type=float,
        default=TRACKING_PROGRESS_REWARD,
        help='quadratic progress reward weight w_2 in (w_0 + w_2 * rho^2) * exp(-eps*(N-1))',
    )
    parser.add_argument(
        '--task-local-weight',
        type=float,
        default=TASK_LOCAL_WEIGHT,
        help='blend weight alpha in [0, 1] for per-agent conserved task attribution (0=pure team, 1=pure local)',
    )
    parser.add_argument(
        '--hide-obs-progress',
        action='store_true',
        default=HIDE_OBS_PROGRESS,
        help='mask cumulative tracking progress (Psi/Psi_m) in actor camera observations while keeping it in critic state()',
    )
    parser.add_argument(
        '--action-head-mode',
        choices=('factorized', 'joint'),
        default='factorized',
        help='actor discrete head parameterisation: 4x5 factorized heads or legacy 25+25 joint heads',
    )
    parser.add_argument(
        '--pbrs-reward',
        action='store_true',
        default=PBRS_REWARD,
        help='use PBRS task reward B * delta_succ + gamma * Phi(s_{t+1}) - Phi(s_t) without abnormal delivery penalty',
    )
    parser.add_argument(
        '--pbrs-bonus',
        type=float,
        default=PBRS_BONUS,
        help='PBRS completion scale B (total discounted task return per completed attempt)',
    )
    parser.add_argument(
        '--pbrs-alpha',
        type=float,
        default=PBRS_ALPHA,
        help='PBRS potential scale alpha in Phi(s) = sum alpha * B * rho_k',
    )
    parser.add_argument(
        '--pbrs-gamma',
        type=float,
        default=PBRS_GAMMA,
        help='discount factor gamma used inside PBRS shaping gamma * Phi(s_{t+1}) - Phi(s_t)',
    )
    parser.add_argument(
        '--pbrs-anneal-start',
        type=int,
        default=0,
        help='iteration at which linear annealing from dense task reward (beta=0) to PBRS (beta=1) begins',
    )
    parser.add_argument(
        '--pbrs-anneal-end',
        type=int,
        default=0,
        help='iteration at which linear annealing reaches pure PBRS (beta=1.0); 0 disables annealing',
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
    parser.add_argument('--eval-envs', type=int, default=8)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument(
        '--init-weights',
        type=Path,
        default=None,
        help='load only actor (policy) weights from checkpoint for clean fine-tuning from iteration 0',
    )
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
    parser.add_argument(
        '--graph-mode',
        choices=('learned', 'full', 'zero', 'knn', 'random'),
        default='learned',
        help='communication topology mode: learned Gumbel scheduler, full graph, zero-comm, static knn, or random graph',
    )
    parser.add_argument(
        '--fixed-graph-density',
        type=float,
        default=0.33,
        help='target density in [0, 1] when --graph-mode is knn or random',
    )
    parser.add_argument(
        '--critic-mode',
        choices=('centralized', 'local'),
        default='centralized',
        help='task critic mode: centralized V_task(s, o_i) (CTDE) or local V_task(o_i) (IPPO)',
    )
    parser.add_argument(
        '--comm-agg',
        choices=('attention', 'mean'),
        default='attention',
        help='message aggregation mode: 4-head masked attention or uniform off-diagonal mean (CommNet)',
    )
    parser.add_argument(
        '--no-edge-geo',
        action='store_true',
        help='disable 5D relative edge geometry features e_ij in MaskedSelfAttention and GraphScheduler',
    )
    parser.add_argument(
        '--fusion-mode',
        choices=('rezero', 'legacy'),
        default='rezero',
        help='post-comm fusion mode: isomorphic self residual + LN-aligned ReZero gate or legacy residual MLP',
    )
    parser.add_argument(
        '--use-comm-memory',
        action='store_true',
        help='enable receiver-side Pulse-and-Hold cross-step message memory with learnable decay',
    )
    parser.add_argument(
        '--comm-x-norm-mode',
        choices=('soft_rms', 'layernorm'),
        default='soft_rms',
        help='normalization applied to aggregated/held message before comm_fusion (soft_rms breaks Euler zero-sum cancellation)',
    )
    parser.add_argument(
        '--encoder-type',
        choices=('entity', 'mlp'),
        default='entity',
        help='observation encoder architecture: permutation-invariant masked cross-attention or flat 2-layer MLP',
    )
    parser.add_argument(
        '--hidden-dim',
        type=int,
        default=256,
        help='Actor GRU hidden dimension and communication message dimension',
    )
    parser.add_argument(
        '--critic-task-hidden-dim',
        type=int,
        default=256,
        help='CentralizedCritic V_task 2-layer MLP and task_gru hidden dimension',
    )
    parser.add_argument(
        '--critic-cost-hidden-dim',
        type=int,
        default=128,
        help='CentralizedCritic V_cost encoder and cost_gru hidden dimension',
    )
    parser.add_argument(
        '--safety-budget',
        type=float,
        default=None,
        help='target per-agent obstacle collision step rate for PID-Lagrangian safety constraint; None disables PID and keeps fixed --cost-advantage-weight',
    )
    parser.add_argument('--safety-pid-kp', type=float, default=2.0)
    parser.add_argument('--safety-pid-ki', type=float, default=0.2)
    parser.add_argument('--safety-pid-kd', type=float, default=2.0)
    parser.add_argument('--safety-pid-ema', type=float, default=0.8)
    parser.add_argument('--safety-lambda-init', type=float, default=1.0)
    parser.add_argument(
        '--safety-lambda-min',
        type=float,
        default=0.0,
        help='lower floor on PID-Lagrangian safety multiplier lambda',
    )
    parser.add_argument('--safety-lambda-max', type=float, default=10.0)
    parser.add_argument('--safety-warmup-iterations', type=int, default=0)
    parser.add_argument('--soft-cost-weight', type=float, default=1.0)
    parser.add_argument(
        '--clearance-cost-weight-end',
        type=float,
        default=None,
        help='optional final clearance_cost_weight after linear annealing; None keeps constant',
    )
    parser.add_argument(
        '--clearance-decay-iterations',
        type=int,
        default=None,
        help='iterations over which clearance_cost_weight anneals to --clearance-cost-weight-end; defaults to --iterations',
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
    if min(args.hidden_dim, args.critic_task_hidden_dim, args.critic_cost_hidden_dim) <= 0:
        parser.error('hidden-dim, critic-task-hidden-dim, and critic-cost-hidden-dim must be positive.')
    if args.eval_every < 0 or args.eval_episodes <= 0 or args.eval_envs <= 0:
        parser.error('eval-every must be nonnegative; eval-episodes and eval-envs must be positive.')
    if args.comm_budget is not None and not 0.0 <= args.comm_budget <= 1.0:
        parser.error('comm-budget must be a density in [0, 1].')
    if not 0.0 <= args.fixed_graph_density <= 1.0:
        parser.error('fixed-graph-density must be a density in [0, 1].')
    if args.comm_lambda_lr < 0 or args.comm_lambda_max < 0 or args.comm_warmup_iterations < 0:
        parser.error('comm-lambda-lr, comm-lambda-max, and comm-warmup-iterations must be nonnegative.')
    if args.scheduler_lr < 0:
        parser.error('scheduler-lr must be nonnegative.')
    if args.scheduler_weight_decay < 0:
        parser.error('scheduler-weight-decay must be nonnegative.')
    if args.scheduler_init_open_bias is not None and not math.isfinite(args.scheduler_init_open_bias):
        parser.error('scheduler-init-open-bias must be finite when set.')
    if args.num_minibatches <= 0:
        parser.error('num-minibatches must be positive.')
    if args.lr_end is not None and args.lr_end < 0:
        parser.error('lr-end must be nonnegative.')
    if args.lr_decay_iterations is not None and args.lr_decay_iterations <= 0:
        parser.error('lr-decay-iterations must be positive.')
    if args.cost_advantage_weight < 0:
        parser.error('cost-advantage-weight must be nonnegative.')
    if args.target_kl is not None and args.target_kl <= 0:
        parser.error('target-kl must be positive when set.')
    if args.safety_budget is not None and not 0.0 <= args.safety_budget <= 1.0:
        parser.error('safety-budget must be in [0, 1].')
    if min(args.safety_pid_kp, args.safety_pid_ki, args.safety_pid_kd, args.safety_lambda_init, args.safety_lambda_min, args.safety_lambda_max, args.soft_cost_weight) < 0:
        parser.error('PID safety parameters and soft-cost-weight must be nonnegative.')
    if args.safety_lambda_min > args.safety_lambda_max:
        parser.error('safety-lambda-min must be <= safety-lambda-max.')
    if not 0.0 <= args.safety_pid_ema < 1.0:
        parser.error('safety-pid-ema must be in [0, 1).')
    if args.safety_warmup_iterations < 0:
        parser.error('safety-warmup-iterations must be nonnegative.')
    if args.clearance_cost_weight_end is not None and args.clearance_cost_weight_end < 0:
        parser.error('clearance-cost-weight-end must be nonnegative.')
    if args.clearance_decay_iterations is not None and args.clearance_decay_iterations <= 0:
        parser.error('clearance-decay-iterations must be positive.')
    # One dict, used for the training env, every evaluation env and the checkpoint record, so
    # the reward the policy is trained on and the reward it is scored on cannot drift apart.
    if args.resume is not None and args.init_weights is not None:
        parser.error('--resume and --init-weights are mutually exclusive.')
    safety_kwargs = {
        'collision_hit_cost': args.collision_hit_cost,
        'collision_stick_cost': args.collision_stick_cost,
        'clearance_cost_weight': args.clearance_cost_weight,
        'clearance_safe_margin': args.clearance_safe_margin,
        'boundary_overflow_cost': args.boundary_overflow_cost,
        'boundary_clearance_weight': args.boundary_clearance_weight,
        'boundary_safe_margin': args.boundary_safe_margin,
        'task_completion_bonus': args.task_completion_bonus,
        'tracking_base_reward': args.tracking_base_reward,
        'tracking_progress_reward': args.tracking_progress_reward,
        'pbrs_reward': bool(args.pbrs_reward),
        'pbrs_bonus': args.pbrs_bonus,
        'pbrs_alpha': args.pbrs_alpha,
        'pbrs_gamma': args.pbrs_gamma,
        'pbrs_blend': PBRS_BLEND,
        'task_local_weight': args.task_local_weight,
        'hide_obs_progress': bool(args.hide_obs_progress),
    }
    if not 0.0 <= args.task_local_weight <= 1.0:
        parser.error('task-local-weight must be in [0, 1].')
    if not 0.0 <= args.pbrs_gamma <= 1.0:
        parser.error('pbrs-gamma must be in [0, 1].')
    if args.pbrs_anneal_start < 0 or args.pbrs_anneal_end < 0:
        parser.error('pbrs-anneal-start and pbrs-anneal-end must be nonnegative.')
    if args.pbrs_anneal_end > 0:
        if not args.pbrs_reward:
            parser.error('--pbrs-anneal-end requires --pbrs-reward.')
        if args.pbrs_anneal_end <= args.pbrs_anneal_start:
            parser.error('--pbrs-anneal-end must be greater than --pbrs-anneal-start.')
    elif args.pbrs_anneal_start > 0:
        parser.error('--pbrs-anneal-start requires --pbrs-anneal-end > --pbrs-anneal-start.')
    if any(value < 0 for value in safety_kwargs.values() if not isinstance(value, bool)):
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
    entity_layout = (
        (env.num_cameras, env.env.num_targets, env.env.num_obstacles)
        if args.encoder_type == 'entity'
        else None
    )
    policy = CommunicationPolicy(
        env.observation_dim,
        hidden_dim=args.hidden_dim,
        gat_dim=256,
        action_dim=25,
        entity_layout=entity_layout,
        factorized_actions=(args.action_head_mode == 'factorized'),
        comm_agg=args.comm_agg,
        use_edge_geo=(not args.no_edge_geo),
        fusion_mode=args.fusion_mode,
        use_comm_memory=args.use_comm_memory,
        comm_x_norm_mode=args.comm_x_norm_mode,
        scheduler_init_open_bias=args.scheduler_init_open_bias,
        terrain_size=env.env.terrain_size,
    ).to(device)
    trainer = PPOTrainer(
        policy,
        env,
        learning_rate=args.learning_rate,
        scheduler_lr=args.scheduler_lr,
        scheduler_weight_decay=args.scheduler_weight_decay,
        graph_grad_mode=args.graph_grad_mode,
        num_minibatches=args.num_minibatches,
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
        critic_task_hidden_dim=args.critic_task_hidden_dim,
        critic_cost_hidden_dim=args.critic_cost_hidden_dim,
        critic_mode=args.critic_mode,
        value_normalization=not args.no_value_normalization,
        safety_budget=args.safety_budget,
        safety_pid_kp=args.safety_pid_kp,
        safety_pid_ki=args.safety_pid_ki,
        safety_pid_kd=args.safety_pid_kd,
        safety_pid_ema=args.safety_pid_ema,
        safety_lambda_init=args.safety_lambda_init,
        safety_lambda_min=args.safety_lambda_min,
        safety_lambda_max=args.safety_lambda_max,
        safety_warmup_iterations=args.safety_warmup_iterations,
        soft_cost_weight=args.soft_cost_weight,
    )

    start_iteration = 0
    entropy_schedule_step = 0
    best_eval_return = float('-inf')
    if args.init_weights is not None:
        init_ckpt = torch.load(args.init_weights, map_location=device, weights_only=False)
        policy.load_state_dict(init_ckpt['policy'])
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
        if 'safety_pid' in checkpoint and trainer.safety_pid is not None and checkpoint['safety_pid'] is not None:
            trainer.safety_pid.load_state_dict(checkpoint['safety_pid'])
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
    config_record['init_weights'] = str(args.init_weights) if args.init_weights else None
    config_record['resolved_device'] = str(device)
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

    base_actor_lrs = (
        [args.learning_rate, args.scheduler_lr]
        if len(trainer.optimizer.param_groups) == 2
        else [args.learning_rate]
    )
    base_critic_lr = args.learning_rate if args.critic_lr is None else float(args.critic_lr)
    lr_decay_iters = (
        args.lr_decay_iterations if args.lr_decay_iterations is not None else args.iterations
    )
    lr_end_ratio = (
        (args.lr_end / args.learning_rate)
        if args.lr_end is not None and args.learning_rate > 0.0
        else 1.0
    )

    clearance_decay_iters = (
        args.clearance_decay_iterations
        if args.clearance_decay_iterations is not None
        else args.iterations
    )
    base_clearance_weight = float(args.clearance_cost_weight)

    for iteration in range(start_iteration + 1, start_iteration + args.iterations + 1):
        if args.graph_mode == 'zero':
            policy.scheduler.force_zero_graph = True
            policy.scheduler.freeze_full_graph = False
            policy.scheduler.static_mode = None
        elif args.graph_mode == 'full':
            policy.scheduler.force_zero_graph = False
            policy.scheduler.freeze_full_graph = True
            policy.scheduler.static_mode = None
        elif args.graph_mode in ('knn', 'random'):
            policy.scheduler.force_zero_graph = False
            policy.scheduler.freeze_full_graph = False
            policy.scheduler.static_mode = args.graph_mode
            policy.scheduler.static_density = float(args.fixed_graph_density)
        else:
            # ``iteration`` is absolute, so a resumed run unfreezes at the same point.
            policy.scheduler.force_zero_graph = False
            policy.scheduler.freeze_full_graph = iteration <= args.freeze_graph_iterations
            policy.scheduler.static_mode = None
        if args.lr_end is not None:
            lr_progress = min((iteration - 1) / max(lr_decay_iters - 1, 1), 1.0)
            if args.lr_schedule == 'cosine':
                decay = 0.5 * (1.0 + math.cos(math.pi * lr_progress))
            else:
                decay = 1.0 - lr_progress
            lr_factor = lr_end_ratio + (1.0 - lr_end_ratio) * decay
            for group, base_lr in zip(trainer.optimizer.param_groups, base_actor_lrs):
                group['lr'] = base_lr * lr_factor
            if trainer.critic_optimizer is not None:
                for group in trainer.critic_optimizer.param_groups:
                    group['lr'] = base_critic_lr * lr_factor
        if args.clearance_cost_weight_end is not None:
            clr_progress = min((iteration - 1) / max(clearance_decay_iters - 1, 1), 1.0)
            env.env.clearance_cost_weight = base_clearance_weight + clr_progress * (
                args.clearance_cost_weight_end - base_clearance_weight
            )
        if args.pbrs_reward and args.pbrs_anneal_end > args.pbrs_anneal_start:
            env.env.pbrs_blend = min(
                max(
                    (iteration - args.pbrs_anneal_start)
                    / float(args.pbrs_anneal_end - args.pbrs_anneal_start),
                    0.0,
                ),
                1.0,
            )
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
            'learning_rate': float(trainer.optimizer.param_groups[0]['lr']),
            'entropy_coef': trainer.entropy_coef,
            'entropy_schedule_step': entropy_schedule_step,
            'clearance_cost_weight': float(env.env.clearance_cost_weight),
            **stats,
        }
        if trainer.critic_optimizer is not None:
            record['critic_learning_rate'] = float(trainer.critic_optimizer.param_groups[0]['lr'])
        if args.pbrs_reward:
            record['pbrs_blend'] = float(env.env.pbrs_blend)

        if args.eval_every and iteration % args.eval_every == 0:
            eval_safety_kwargs = {
                **safety_kwargs,
                'clearance_cost_weight': float(env.env.clearance_cost_weight),
            }
            if args.pbrs_reward:
                eval_safety_kwargs['pbrs_blend'] = 1.0
            evaluation = evaluate_policy(
                policy,
                args.config,
                episodes=args.eval_episodes,
                num_envs=args.eval_envs,
                device=device,
                seed=args.seed + 100_000 + iteration,
                safety_kwargs=eval_safety_kwargs,
            )
            record.update(evaluation)
            if evaluation['eval_mean_return'] > best_eval_return:
                best_eval_return = evaluation['eval_mean_return']

        record['best_eval_return'] = best_eval_return if math.isfinite(best_eval_return) else None
        record['iteration_seconds'] = time.perf_counter() - start_time
        with metrics_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            stream.flush()
        _log_swanlab(swanlab, record)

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
            'safety_pid': trainer.safety_pid.state_dict() if trainer.safety_pid is not None else None,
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

    if swanlab is not None:
        swanlab.finish()
    print(f'Artifacts saved in: {output_dir.resolve()}')


if __name__ == '__main__':
    main()
