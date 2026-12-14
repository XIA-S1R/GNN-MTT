from __future__ import annotations

import unittest

import torch

from mate.algorithms.actions import discrete_camera_actions
from mate.algorithms.model import CommunicationPolicy
from mate.algorithms.ppo import compute_gae
from mate.constants import TERRAIN_SIZE
from mate.env import TorchMultiAgentTracking
from mate.geometry import clip_norm


def make_env(num_envs: int = 1, *, auto_reset: bool = False) -> TorchMultiAgentTracking:
    env = TorchMultiAgentTracking(
        'MATE-4v8-9.yaml', num_envs=num_envs, device='cpu', seed=17, auto_reset=auto_reset
    )
    env.reset()
    env.obstacle_location.fill_(5000.0)
    env.obstacle_radius.zero_()
    return env


def set_camera_positions(env: TorchMultiAgentTracking, positions: torch.Tensor) -> None:
    env.camera_location.copy_(positions.to(dtype=env.dtype, device=env.device))


class ActionAndPolicyTests(unittest.TestCase):
    def test_two_discrete_heads_map_to_four_dimensional_action(self) -> None:
        camera = torch.tensor([0, 12, 24])
        movement = torch.tensor([0, 12, 24])
        action = discrete_camera_actions(
            camera,
            rotation_step=20.0,
            zooming_step=2.5,
            movement_actions=movement,
            camera_step_size=20.0,
        )
        self.assertEqual(tuple(action.shape), (3, 4))
        self.assertTrue(torch.allclose(action[0], torch.tensor([-20.0, -2.5, -20.0, -20.0])))
        self.assertTrue(torch.allclose(action[1], torch.zeros(4)))
        self.assertTrue(torch.allclose(action[2], torch.tensor([20.0, 2.5, 20.0, 20.0])))
        bounded = clip_norm(action[:, 2:], torch.full((3,), 20.0))
        self.assertTrue(bool((torch.linalg.vector_norm(bounded, dim=-1) <= 20.0 + 1e-6).all()))

        legacy_action = discrete_camera_actions(camera, 20.0, 2.5)
        self.assertTrue(torch.equal(legacy_action[:, 2:], torch.zeros(3, 2)))

    def test_policy_joint_action_log_probability_and_gradients(self) -> None:
        torch.manual_seed(5)
        policy = CommunicationPolicy(12, hidden_dim=32, gat_dim=32, key_dim=16)
        observation = torch.randn(2, 4, 12)
        sampled = policy(observation)
        self.assertEqual(tuple(sampled.action.shape), (2, 4, 2))
        self.assertEqual(tuple(sampled.logits.shape), (2, 4, 2, 25))
        self.assertEqual(tuple(sampled.log_prob.shape), (2, 4))

        reevaluated = policy.evaluate_actions(
            observation, sampled.action, gumbel_noise=sampled.gumbel_noise
        )
        self.assertTrue(torch.allclose(sampled.log_prob, reevaluated.log_prob, atol=1e-6))
        ratio = torch.exp(reevaluated.log_prob - sampled.log_prob)
        self.assertTrue(torch.allclose(ratio, torch.ones_like(ratio), atol=1e-6))

        loss = -reevaluated.log_prob.mean() + 0.5 * reevaluated.value.square().mean()
        loss.backward()
        self.assertIsNotNone(policy.scheduler.edge_mlp[0].weight.grad)
        self.assertGreater(float(policy.scheduler.edge_mlp[0].weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(policy.policy_head.weight.grad)
        self.assertIsNotNone(policy.movement_head.weight.grad)

    def test_gae_does_not_bootstrap_after_collision_done(self) -> None:
        rewards = torch.tensor([[[1.0]], [[2.0]]])
        values = torch.zeros_like(rewards)
        dones = torch.tensor([[[False]], [[True]]])
        last_values = torch.tensor([[100.0]])
        advantages, returns = compute_gae(
            rewards, values, dones, last_values, gamma=1.0, gae_lambda=1.0
        )
        self.assertTrue(torch.equal(advantages, torch.tensor([[[3.0]], [[2.0]]])))
        self.assertTrue(torch.equal(returns, advantages))


class SweptCollisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.env = make_env()

    def positions(self) -> torch.Tensor:
        return torch.tensor(
            [[[-500.0, -500.0], [500.0, -500.0], [-500.0, 500.0], [500.0, 500.0]]]
        )

    def test_segment_crossing_circle_is_detected_even_when_endpoints_are_clear(self) -> None:
        relative_start = torch.tensor([[[-2.0, 0.0]]])
        relative_step = torch.tensor([[[4.0, 0.0]]])
        radii = torch.tensor([[1.0]])
        entry = TorchMultiAgentTracking._swept_circle_entry_time(
            relative_start, relative_step, radii
        )
        self.assertAlmostEqual(float(entry.item()), 0.25, places=6)

    def test_obstacle_contact_stops_all_cameras_at_first_impact(self) -> None:
        positions = self.positions()
        positions[0, 0] = torch.tensor([0.0, 0.0])
        set_camera_positions(self.env, positions)
        self.env.obstacle_location[0, 0] = torch.tensor([60.0, 0.0])
        self.env.obstacle_radius[0, 0] = 10.0
        steps = torch.zeros_like(self.env.camera_location)
        steps[0, 0] = torch.tensor([20.0, 0.0])

        result = self.env._move_cameras(steps)
        self.assertTrue(bool(result['collision'][0]))
        self.assertTrue(bool(result['collision_obstacle'][0]))
        self.assertAlmostEqual(float(result['collision_time'][0]), 0.5, places=5)
        self.assertTrue(torch.allclose(self.env.camera_location[0, 0], torch.tensor([10.0, 0.0])))
        self.assertTrue(torch.allclose(self.env.camera_location[0, 1:], positions[0, 1:]))

    def test_pairwise_crossing_is_simultaneous_and_order_independent(self) -> None:
        positions = torch.tensor(
            [[[-100.0, 0.0], [0.0, 0.0], [500.0, 500.0], [-500.0, 500.0]]]
        )
        steps = torch.zeros_like(positions)
        steps[0, 0] = torch.tensor([20.0, 0.0])
        steps[0, 1] = torch.tensor([-20.0, 0.0])

        set_camera_positions(self.env, positions)
        result = self.env._move_cameras(steps)
        self.assertTrue(bool(result['collision_inter_uav'][0]))
        self.assertEqual(int(result['collision_count'][0]), 1)
        self.assertAlmostEqual(float(result['collision_time'][0]), 0.5, places=5)
        self.assertAlmostEqual(
            float(torch.linalg.vector_norm(self.env.camera_location[0, 0] - self.env.camera_location[0, 1])),
            2.0 * self.env.config.camera_radius,
            places=4,
        )

        permutation = torch.tensor([2, 0, 3, 1])
        permuted_env = make_env()
        set_camera_positions(permuted_env, positions[:, permutation])
        permuted_result = permuted_env._move_cameras(steps[:, permutation])
        self.assertTrue(bool(permuted_result['collision_inter_uav'][0]))
        self.assertAlmostEqual(
            float(permuted_result['collision_time'][0]), float(result['collision_time'][0]), places=6
        )
        inverse = torch.argsort(permutation)
        self.assertTrue(
            torch.allclose(permuted_env.camera_location[:, inverse], self.env.camera_location)
        )

    def test_boundary_crossing_is_collision_and_target_overlap_is_not(self) -> None:
        boundary = TERRAIN_SIZE - self.env.config.camera_radius
        positions = self.positions()
        positions[0, 0] = torch.tensor([boundary - 10.0, 0.0])
        set_camera_positions(self.env, positions)
        steps = torch.zeros_like(positions)
        steps[0, 0, 0] = 20.0
        result = self.env._move_cameras(steps)
        self.assertTrue(bool(result['collision_boundary'][0]))
        self.assertAlmostEqual(float(self.env.camera_location[0, 0, 0]), boundary, places=4)

        positions = self.positions()
        positions[0, 0] = torch.tensor([0.0, 0.0])
        set_camera_positions(self.env, positions)
        self.env.obstacle_location.fill_(5000.0)
        self.env.target_location[0, 0] = torch.tensor([10.0, 0.0])
        steps.zero_()
        steps[0, 0] = torch.tensor([20.0, 0.0])
        result = self.env._move_cameras(steps)
        self.assertFalse(bool(result['collision'][0]))
        self.assertTrue(torch.allclose(self.env.camera_location[0, 0], torch.tensor([20.0, 0.0])))

    def test_collision_terminates_only_affected_parallel_environment(self) -> None:
        env = make_env(num_envs=2, auto_reset=True)
        positions = self.positions().expand(2, -1, -1).clone()
        positions[0, 0] = torch.tensor([0.0, 0.0])
        set_camera_positions(env, positions)
        env.obstacle_location.fill_(5000.0)
        env.obstacle_radius.zero_()
        env.obstacle_location[0, 0] = torch.tensor([60.0, 0.0])
        env.obstacle_radius[0, 0] = 10.0
        camera_action = torch.zeros(2, 4, 4)
        camera_action[0, 0, 2] = 20.0
        target_action = torch.zeros(2, env.num_targets, 2)

        _, (team_reward, _), done, info = env.step((camera_action, target_action))
        self.assertTrue(bool(done[0]))
        self.assertFalse(bool(done[1]))
        self.assertTrue(bool(info['collision'][0]))
        self.assertFalse(bool(info['collision'][1]))
        self.assertEqual(float(info['collision_penalty'][0]), -10.0)
        self.assertEqual(float(info['collision_penalty'][1]), 0.0)
        self.assertTrue(torch.allclose(team_reward - info['task_reward'], info['collision_penalty']))
        self.assertIn('final_observation', info)
        self.assertEqual(int(info['collision_step'][0]), 1)


if __name__ == '__main__':
    unittest.main()
