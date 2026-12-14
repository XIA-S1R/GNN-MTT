from __future__ import annotations

import unittest

import torch
from torch import nn

from mate.algorithms.model import PolicyOutput
from mate.algorithms.ppo import PPOTrainer
from mate.multicamera import TorchMultiCamera


class FixedMovementPolicy(nn.Module):
    """Test policy that sends every camera one grid step in +x."""

    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def initial_hidden(self, batch_size, agents, *, device=None, dtype=None):
        return torch.zeros(batch_size, agents, 128, device=device, dtype=dtype)

    def forward(
        self,
        observation,
        hidden=None,
        *,
        reset_mask=None,
        deterministic=False,
        gumbel_noise=None,
    ):
        batch, agents = observation.shape[:2]
        action = torch.empty(batch, agents, 2, device=observation.device, dtype=torch.int64)
        action[..., 0] = 12  # zero pan and zoom
        action[..., 1] = 14  # +camera_step_size in x, zero in y
        graph = torch.eye(agents, device=observation.device, dtype=observation.dtype)
        graph = graph.unsqueeze(0).expand(batch, -1, -1)
        if gumbel_noise is None:
            gumbel_noise = torch.zeros(
                batch, agents * (agents - 1), 2, device=observation.device
            )
        next_hidden = torch.zeros(
            batch, agents, 128, device=observation.device, dtype=observation.dtype
        ) + self.anchor * 0.0
        return PolicyOutput(
            action=action,
            log_prob=torch.zeros(batch, agents, device=observation.device) + self.anchor * 0.0,
            entropy=torch.zeros(batch, agents, device=observation.device),
            value=torch.zeros(batch, agents, 1, device=observation.device) + self.anchor * 0.0,
            next_hidden=next_hidden,
            graph=graph,
            graph_density=torch.zeros(batch, device=observation.device),
            message=torch.zeros(batch, agents, 128, device=observation.device),
            hidden=next_hidden,
            graph_features=torch.zeros(batch, agents, 256, device=observation.device),
            gumbel_noise=gumbel_noise,
            logits=torch.zeros(batch, agents, 2, 25, device=observation.device),
        )


class TrainingRewardPathTests(unittest.TestCase):
    def test_collision_penalty_reaches_rollout_and_gae(self) -> None:
        env = TorchMultiCamera(
            'MATE-4v8-9.yaml', num_envs=1, device='cpu', seed=3
        )
        original_reset = env.reset

        def reset_with_collision_geometry():
            observation = original_reset()
            base = env.env
            base.camera_location[0] = torch.tensor(
                [[0.0, 0.0], [400.0, -400.0], [-400.0, -400.0], [400.0, 400.0]],
                device=base.device,
                dtype=base.dtype,
            )
            base.obstacle_location.fill_(5000.0)
            base.obstacle_radius.zero_()
            base.obstacle_location[0, 0] = torch.tensor(
                [60.0, 0.0], device=base.device, dtype=base.dtype
            )
            base.obstacle_radius[0, 0] = 10.0
            base._compute_view_masks()
            camera_observation, _ = base._observe(None)
            return env.observation_pipeline(camera_observation)

        env.reset = reset_with_collision_geometry
        trainer = PPOTrainer(FixedMovementPolicy(), env)
        rollout = trainer.collect_rollout(steps=1)

        self.assertTrue(bool(rollout.collisions[0, 0]))
        self.assertTrue(bool(rollout.obstacle_collisions[0, 0]))
        self.assertTrue(bool(rollout.dones[0, 0].all()))
        self.assertTrue(torch.equal(rollout.rewards[0, 0], torch.full((4,), -10.0)))
        self.assertTrue(torch.equal(rollout.advantages[0, 0], torch.full((4,), -10.0)))
        self.assertTrue(torch.equal(rollout.returns[0, 0], torch.full((4,), -10.0)))


if __name__ == '__main__':
    unittest.main()
