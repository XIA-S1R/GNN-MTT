from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

import torch

from mate.config import MateConfig
from mate.env import TorchMultiAgentTracking
from mate.greedy import TorchGreedyTargetPolicy
from mate.wrappers import AuxiliaryCameraRewards, ObservationPipeline, StatePipeline

__all__ = ['TorchMultiCamera']

DEFAULT_COEFFICIENTS = {'raw_reward': 1.0}


class TorchMultiCamera:


    def __init__(
        self,
        config: Union[MateConfig, Dict[str, Any], str, None] = None,
        num_envs: int = 1,
        device: Union[str, torch.device] = 'cuda' if torch.cuda.is_available() else 'cpu',
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
        coefficients: Optional[Dict[str, float]] = None,
        reduction: str = 'mean',
        target_noise_scale: float = 0.5,
        include_state: bool = True,
        **kwargs,
    ) -> None:
        if 'levels' in kwargs:
            raise TypeError(
                '`levels` was removed: Camera actions are now four-dimensional and continuous.'
            )
        kwargs.setdefault('compute_target_obs', False)
        self.include_state = bool(include_state)
        self.env = TorchMultiAgentTracking(
            config, num_envs=num_envs, device=device, dtype=dtype, seed=seed, auto_reset=True,
            **kwargs,
        )
        self.num_envs = self.env.num_envs
        self.num_cameras = self.env.num_cameras
        self.device = self.env.device
        self.dtype = self.env.dtype

        self.action_dim = self.env.camera_action_dim
        self.action_low = self.env.camera_action_low
        self.action_high = self.env.camera_action_high
        self.opponent = TorchGreedyTargetPolicy(self.env, noise_scale=target_noise_scale)
        self.observation_pipeline = ObservationPipeline(
            'camera',
            self.env.num_cameras,
            self.env.num_targets,
            self.env.num_obstacles,
            device=self.device,
            dtype=self.dtype,
            terrain_size=self.env.terrain_size,
        )
        self.auxiliary_rewards = AuxiliaryCameraRewards(
            DEFAULT_COEFFICIENTS if coefficients is None else coefficients, reduction=reduction
        )
        self.observation_dim = self.env.camera_observation_dim
        # Centralised training sees the full world state; it is normalised here (absolute
        # frame, no re-centring) so the critic receives O(1) inputs like the actor does.
        self.state_pipeline = StatePipeline(
            self.env.num_cameras,
            self.env.num_targets,
            self.env.num_obstacles,
            device=self.device,
            dtype=self.dtype,
            terrain_size=self.env.terrain_size,
        )
        self.state_dim = self.env.state_dim

    def seed(self, seed: int) -> int:
        return self.env.seed(seed)

    def reset(self) -> torch.Tensor:

        camera_obs, _ = self.env.reset()
        self.opponent.reset()
        return self.observation_pipeline(camera_obs)

    def state(self) -> torch.Tensor:
        """Normalised global state for the centralised critic (training only)."""

        return self.state_pipeline(self.env.state())

    def step(
        self, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:

        camera_action = torch.as_tensor(action, device=self.device)
        if not camera_action.dtype.is_floating_point:
            raise TypeError(
                f'Camera actions must be floating-point values; got {camera_action.dtype}.'
            )
        expected_shape = (self.num_envs, self.num_cameras, self.action_dim)
        if tuple(camera_action.shape) != expected_shape:
            raise ValueError(
                f'Camera actions must have shape {expected_shape}; '
                f'got {tuple(camera_action.shape)}.'
            )
        camera_action = camera_action.to(dtype=self.dtype)

        target_action = self.opponent.act()
        (camera_obs, _), _, done, info = self.env.step((camera_action, target_action))

        if 'done_indices' in info:
            self.opponent.reset(info['done_indices'])
            final_camera, final_target = info['final_observation']
            info['final_observation'] = (
                self.observation_pipeline(final_camera),
                final_target,
            )
            if 'final_state' in info:
                info['final_state'] = self.state_pipeline(info['final_state'])

        observations = self.observation_pipeline(camera_obs)
        # The shared task reward is the only thing that goes through the auxiliary shaper, and
        # it keeps its team-wide reduction: coverage / success are genuinely team-level. The
        # safety cost is *not* shaped or reduced here -- it stays per agent, so one agent's
        # contact cannot be averaged into everybody's reward.
        task_rewards = self.auxiliary_rewards(info['task_reward'], self.num_cameras, info)
        if 'agent_task_reward' in info:
            task_rewards = task_rewards + (
                info['agent_task_reward'] - info['task_reward'].unsqueeze(-1)
            )
        safety_costs = info.get('agent_safety_cost')
        if safety_costs is None:
            safety_costs = torch.zeros_like(task_rewards)
        rewards = task_rewards - safety_costs
        info['task_rewards'] = task_rewards
        info['agent_safety_cost'] = safety_costs
        info['reward'] = rewards
        dones = done.unsqueeze(-1).expand(-1, self.num_cameras)
        # Post-step (and post-auto-reset) global state, i.e. s_{t+1}. Kept in ``info`` so the
        # trainer can build its state buffer without re-reading env internals.
        if self.include_state:
            info['state'] = self.state()
        return observations, rewards, dones, info

    def __str__(self) -> str:
        return f'{self.__class__.__name__}({self.env})'
