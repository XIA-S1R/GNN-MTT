from __future__ import annotations

import unittest

import torch

from mate.algorithms.actions import discrete_camera_actions
from mate.algorithms.model import CommunicationPolicy
from mate.algorithms.ppo import ReturnScaler, compute_gae
from mate.constants import TERRAIN_SIZE
from mate.env import TorchMultiAgentTracking
from mate.geometry import _obstruct_steps_sequential, clip_norm, obstruct_steps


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

        # The actor owns no value head any more: the whole backward pass comes from the
        # policy gradient, and it must still reach the scheduler.
        self.assertIsNone(reevaluated.value)
        loss = -reevaluated.log_prob.mean()
        loss.backward()
        self.assertIsNotNone(policy.scheduler.edge_mlp[0].weight.grad)
        self.assertGreater(float(policy.scheduler.edge_mlp[0].weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(policy.policy_head.weight.grad)
        self.assertIsNotNone(policy.movement_head.weight.grad)

    def test_gae_does_not_bootstrap_after_termination(self) -> None:
        rewards = torch.tensor([[[1.0]], [[2.0]]])
        values = torch.zeros_like(rewards)
        terminations = torch.tensor([[[False]], [[True]]])
        last_values = torch.tensor([[100.0]])
        advantages, returns = compute_gae(
            rewards, values, terminations, last_values, gamma=1.0, gae_lambda=1.0
        )
        self.assertTrue(torch.equal(advantages, torch.tensor([[[3.0]], [[2.0]]])))
        self.assertTrue(torch.equal(returns, advantages))

    def test_gae_bootstraps_time_limit_truncation_with_final_value(self) -> None:
        rewards = torch.tensor([[[1.0]]])
        values = torch.zeros_like(rewards)
        terminations = torch.tensor([[[False]]])
        truncations = torch.tensor([[[True]]])
        bootstrap_values = torch.tensor([[10.0]])
        # The post-reset value stored in ``last_values`` must be ignored: the truncated
        # step bootstraps from the final observation value instead.
        last_values = torch.tensor([[999.0]])
        advantages, _ = compute_gae(
            rewards,
            values,
            terminations,
            last_values,
            gamma=1.0,
            gae_lambda=1.0,
            truncations=truncations,
            bootstrap_values=bootstrap_values,
        )
        self.assertTrue(torch.equal(advantages, torch.tensor([[[11.0]]])))

    def test_gae_broadcasts_per_environment_flags_to_agents(self) -> None:
        # Episode boundaries are per environment, rewards are per agent: the env hands out
        # (steps, envs) flags and the rollout is (steps, envs, agents).
        rewards = torch.tensor([[[1.0, 1.0]], [[2.0, 2.0]]])
        values = torch.zeros_like(rewards)
        terminations = torch.tensor([[False], [True]])
        advantages, _ = compute_gae(
            rewards,
            values,
            terminations,
            torch.full((1, 2), 100.0),
            gamma=1.0,
            gae_lambda=1.0,
        )
        self.assertTrue(torch.allclose(advantages[1], torch.full((1, 2), 2.0)))
        self.assertTrue(torch.allclose(advantages[0], torch.full((1, 2), 3.0)))


class ReturnScalerTests(unittest.TestCase):
    def test_incremental_welford_matches_the_batch_standard_deviation(self) -> None:
        scaler = ReturnScaler()
        sample = torch.tensor([100.0, 200.0, 300.0, 600.0])
        expected_std = float(sample.std(unbiased=False))
        scaler.update(sample[:2])
        scaler.update(sample[2:])
        self.assertAlmostEqual(scaler.std, expected_std, places=4)
        self.assertAlmostEqual(scaler.scale(), 1.0 / expected_std, places=6)
        self.assertAlmostEqual(scaler.mean, float(sample.mean()), places=9)

        restored = ReturnScaler()
        restored.load_state_dict(scaler.state_dict())
        self.assertAlmostEqual(restored.scale(), scaler.scale(), places=12)
        self.assertAlmostEqual(restored.mean, scaler.mean, places=9)

    def test_scale_is_bounded_before_any_episode_finishes(self) -> None:
        scaler = ReturnScaler()
        self.assertEqual(scaler.scale(), 1.0)
        scaler.update(torch.empty(0))
        self.assertEqual(scaler.count, 0)
        scaler.update(torch.tensor([5.0, 5.0, 5.0]))
        self.assertEqual(scaler.std, 0.0)
        self.assertEqual(scaler.scale(), 1.0)  # floored by min_std, never amplified


class TrackingProgressTests(unittest.TestCase):
    def test_psi_m_is_the_paper_value(self) -> None:
        self.assertEqual(make_env().checking_step_threshold, 40)

    def test_short_attempt_is_judged_against_the_budget_it_had(self) -> None:
        env = make_env()
        # One finished attempt that only existed for 20 steps and tracked 12 of them.
        env.total_tracked_steps[0, 0] = 12
        env.attempt_budget_steps[0] = 20
        # The in-flight attempt: 5 steps old, covered in 3 of them.
        env.active_tracking_tasks[0, 0] = True
        env.current_tracked_steps[0, 0] = 3
        env.task_elapsed_steps[0, 0] = 5
        env._update_tracking_progress()
        self.assertAlmostEqual(float(env.tracking_progress[0]), 15.0 / 25.0, places=6)

    def test_fully_tracked_short_attempt_reaches_one(self) -> None:
        env = make_env()
        # 8 steps of exposure, all tracked, then the transport ended the attempt.
        env.total_tracked_steps[0, 0] = 8
        env.attempt_budget_steps[0] = 8
        env._update_tracking_progress()
        self.assertAlmostEqual(float(env.tracking_progress[0]), 1.0, places=6)
        # The old ``attempts * Psi_m`` denominator would have reported 8 / 40 here.
        self.assertGreater(float(env.tracking_progress[0]), 8.0 / 40.0)

    def test_attempt_budget_is_capped_at_psi_m(self) -> None:
        env = make_env()
        env.total_tracked_steps[0, 0] = 40
        env.attempt_budget_steps[0] = 40
        env.active_tracking_tasks[0, 0] = True
        env.current_tracked_steps[0, 0] = 5
        env.task_elapsed_steps[0, 0] = 90  # an active task can outlive Psi_m
        env._update_tracking_progress()
        self.assertAlmostEqual(float(env.tracking_progress[0]), 45.0 / 80.0, places=6)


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

    def test_obstacle_contact_stops_only_the_contacting_camera(self) -> None:
        positions = self.positions()
        positions[0, 0] = torch.tensor([0.0, 0.0])
        set_camera_positions(self.env, positions)
        self.env.obstacle_location[0, 0] = torch.tensor([60.0, 0.0])
        self.env.obstacle_radius[0, 0] = 10.0
        steps = torch.zeros_like(self.env.camera_location)
        steps[0, 0] = torch.tensor([20.0, 0.0])
        # Camera 1 is commanded a full step and must not be frozen by camera 0's contact.
        steps[0, 1] = torch.tensor([20.0, 0.0])

        result = self.env._move_cameras(steps)
        self.assertTrue(bool(result['collision'][0]))
        self.assertTrue(bool(result['collision_obstacle'][0]))
        self.assertAlmostEqual(float(result['collision_time'][0]), 0.5, places=5)
        self.assertTrue(torch.allclose(self.env.camera_location[0, 0], torch.tensor([10.0, 0.0])))
        self.assertTrue(
            torch.allclose(
                self.env.camera_location[0, 1], positions[0, 1] + torch.tensor([20.0, 0.0])
            )
        )
        self.assertTrue(torch.allclose(self.env.camera_location[0, 2:], positions[0, 2:]))
        self.assertTrue(bool(result['agent_collision'][0, 0]))
        self.assertFalse(bool(result['agent_collision'][0, 1]))

    def test_moving_camera_is_stopped_by_an_already_halted_teammate(self) -> None:
        positions = self.positions()
        positions[0, 0] = torch.tensor([0.0, 0.0])
        # Approach from the perpendicular axis so camera 1 cannot reach the obstacle itself.
        positions[0, 1] = torch.tensor([10.0, 150.0])
        set_camera_positions(self.env, positions)
        self.env.obstacle_location[0, 0] = torch.tensor([60.0, 0.0])
        self.env.obstacle_radius[0, 0] = 10.0
        steps = torch.zeros_like(self.env.camera_location)
        steps[0, 0] = torch.tensor([100.0, 0.0])
        steps[0, 1] = torch.tensor([0.0, -100.0])

        result = self.env._move_cameras(steps)
        # Camera 0 halts on the obstacle at t = 0.1 (surface contact at x = 10), then camera 1,
        # still moving, runs into the halted camera at t = 0.7.
        self.assertAlmostEqual(float(result['collision_time'][0]), 0.1, places=5)
        self.assertTrue(bool(result['agent_collision'][0, 0]))
        self.assertTrue(bool(result['agent_collision'][0, 1]))
        self.assertEqual(int(result['collision_count'][0]), 2)
        self.assertTrue(torch.allclose(self.env.camera_location[0, 0], torch.tensor([10.0, 0.0])))
        self.assertTrue(
            torch.allclose(self.env.camera_location[0, 1], torch.tensor([10.0, 80.0]), atol=1e-4)
        )

        permutation = torch.tensor([2, 0, 3, 1])
        permuted_env = make_env()
        set_camera_positions(permuted_env, positions[:, permutation])
        permuted_env.obstacle_location[0, 0] = torch.tensor([60.0, 0.0])
        permuted_env.obstacle_radius[0, 0] = 10.0
        permuted = permuted_env._move_cameras(steps[:, permutation])
        self.assertAlmostEqual(
            float(permuted['collision_time'][0]), float(result['collision_time'][0]), places=6
        )
        self.assertEqual(int(permuted['collision_count'][0]), int(result['collision_count'][0]))
        inverse = torch.argsort(permutation)
        self.assertTrue(
            torch.allclose(permuted_env.camera_location[:, inverse], self.env.camera_location)
        )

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

    def test_boundary_crossing_clamps_without_contact(self) -> None:
        boundary = TERRAIN_SIZE - self.env.config.camera_radius
        positions = self.positions()
        positions[0, 0] = torch.tensor([boundary - 10.0, 0.0])
        set_camera_positions(self.env, positions)
        steps = torch.zeros_like(positions)
        steps[0, 0, 0] = 20.0
        result = self.env._move_cameras(steps)
        self.assertTrue(bool(result['boundary_crossing'][0]))
        self.assertFalse(bool(result['collision'][0]))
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

    def test_obstacle_contact_allows_outward_escape_but_blocks_inward_or_stuck(self) -> None:
        self.env.obstacle_location.fill_(5000.0)
        self.env.obstacle_radius.zero_()
        self.env.obstacle_location[0, 0] = torch.tensor([0.0, 0.0])
        self.env.obstacle_radius[0, 0] = 96.0
        contact_radius = 96.0 + float(self.env.config.camera_radius)

        # Diagonal approach stops cleanly on the obstacle surface.
        positions = self.positions()
        diag = (contact_radius + 8.0) / (2.0 ** 0.5)
        positions[0, 0] = torch.tensor([-diag, -diag])
        set_camera_positions(self.env, positions)
        steps = torch.zeros_like(positions)
        steps[0, 0] = torch.tensor([10.0, 10.0])
        hit = self.env._move_cameras(steps)
        self.assertTrue(bool(hit['agent_collision_obstacle'][0, 0]))

        # Explicitly simulate float32 micro-overlap (constant ~ -0.004 < -1e-7).
        overlap_r = contact_radius - 1.5e-5
        positions[0, 0] = torch.tensor([-overlap_r, 0.0])
        set_camera_positions(self.env, positions)

        # Moving inward while overlapping remains blocked.
        steps.zero_()
        steps[0, 0] = torch.tensor([10.0, 0.0])
        inward = self.env._move_cameras(steps)
        self.assertTrue(bool(inward['agent_collision_obstacle'][0, 0]))
        self.assertTrue(torch.allclose(self.env.camera_location[0, 0], positions[0, 0]))

        # Standing still while overlapping remains blocked.
        steps.zero_()
        still = self.env._move_cameras(steps)
        self.assertTrue(bool(still['agent_collision_obstacle'][0, 0]))
        self.assertTrue(torch.allclose(self.env.camera_location[0, 0], positions[0, 0]))

        # Moving outward escapes cleanly by the full commanded step.
        steps.zero_()
        steps[0, 0] = torch.tensor([-10.0, 0.0])
        escape = self.env._move_cameras(steps)
        self.assertFalse(bool(escape['agent_collision_obstacle'][0, 0]))
        expected = positions[0, 0] + torch.tensor([-10.0, 0.0])
        self.assertTrue(torch.allclose(self.env.camera_location[0, 0], expected, atol=1e-4))
        self.assertGreater(float(torch.linalg.vector_norm(self.env.camera_location[0, 0])) - contact_radius, 9.9)

    def test_boundary_clamp_does_not_push_camera_into_near_wall_obstacle(self) -> None:
        boundary = TERRAIN_SIZE - float(self.env.config.camera_radius)
        obs_center = torch.tensor([-900.0, -270.0])
        obs_radius = 95.0
        contact_radius = obs_radius + float(self.env.config.camera_radius)

        self.env.obstacle_location.fill_(5000.0)
        self.env.obstacle_radius.zero_()
        self.env.obstacle_location[0, 0] = obs_center
        self.env.obstacle_radius[0, 0] = obs_radius

        positions = self.positions()
        positions[0, 0] = torch.tensor([-boundary, -148.0])
        set_camera_positions(self.env, positions)

        steps = torch.zeros_like(positions)
        steps[0, 0] = torch.tensor([-16.0, -10.0])
        hit = self.env._move_cameras(steps)
        self.assertTrue(bool(hit['boundary_crossing'][0]))
        self.assertTrue(bool(hit['agent_collision_obstacle'][0, 0]))
        dist = float(torch.linalg.vector_norm(self.env.camera_location[0, 0] - obs_center))
        self.assertGreaterEqual(dist, contact_radius - 1e-3)

        # Next step commanding away from both the obstacle and wall escapes cleanly.
        steps.zero_()
        steps[0, 0] = torch.tensor([10.0, 10.0])
        escape = self.env._move_cameras(steps)
        self.assertFalse(bool(escape['agent_collision_obstacle'][0, 0]))

    def test_target_passes_under_camera_without_obstruction(self) -> None:
        positions = self.positions()
        positions[0, 0] = torch.tensor([0.0, 0.0])
        set_camera_positions(self.env, positions)
        self.env.obstacle_location.fill_(5000.0)
        self.env.obstacle_radius.zero_()
        self.env.obstacle_location[0, 0] = torch.tensor([0.0, 200.0])
        self.env.obstacle_radius[0, 0] = 40.0

        self.env.target_location[0, 0] = torch.tensor([-50.0, 0.0])
        self.env.target_location[0, 1] = torch.tensor([10.0, 0.0])
        self.env.target_location[0, 2] = torch.tensor([-50.0, 200.0])

        camera_action = torch.zeros(1, self.env.num_cameras, 4)
        target_action = torch.zeros(1, self.env.num_targets, 2)
        target_action[0, 0] = torch.tensor([20.0, 0.0])
        target_action[0, 1] = torch.tensor([20.0, 0.0])
        target_action[0, 2] = torch.tensor([20.0, 0.0])

        self.env._simulate(camera_action, target_action)
        # Approaching target and target inside camera_radius both move straight under the UAV.
        self.assertTrue(torch.allclose(self.env.target_location[0, 0], torch.tensor([-30.0, 0.0])))
        self.assertTrue(torch.allclose(self.env.target_location[0, 1], torch.tensor([30.0, 0.0])))
        # Static ground obstacle still obstructs target motion.
        self.assertLess(float(self.env.target_location[0, 2, 0]), -30.0)

    def test_contact_penalises_without_terminating_the_episode(self) -> None:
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
        self.assertFalse(bool(done[0]))
        self.assertFalse(bool(info['terminated'][0]))
        self.assertFalse(bool(info['truncated'][0]))
        self.assertTrue(bool(info['collision'][0]))
        self.assertFalse(bool(info['collision'][1]))
        # The contact is charged to camera 0 only. It halts on the obstacle surface, so the
        # clearance well is saturated as well.
        self.assertAlmostEqual(
            float(info['agent_hit_cost'][0, 0]), env.collision_hit_cost, places=6
        )
        self.assertAlmostEqual(
            float(info['agent_clearance_cost'][0, 0]), env.clearance_cost_weight, places=6
        )
        self.assertTrue(torch.allclose(info['agent_safety_cost'][0, 1:], torch.zeros(3)))
        self.assertAlmostEqual(
            float(info['collision_penalty'][0]),
            -float(info['agent_safety_cost'][0].mean()),
            places=6,
        )
        self.assertEqual(float(info['collision_penalty'][1]), 0.0)
        self.assertTrue(torch.allclose(team_reward - info['task_reward'], info['collision_penalty']))
        self.assertNotIn('final_observation', info)
        self.assertEqual(int(info['collision_step'][0]), 1)


class SafetyCostTests(unittest.TestCase):
    def setUp(self) -> None:
        self.env = make_env()
        self.no_collision = torch.zeros(1, 4, dtype=torch.bool)
        self.no_overflow = torch.zeros(1, 4)

    def _costs(self):
        return self.env._compute_safety_costs(
            {'agent_collision': self.no_collision, 'agent_boundary_overflow': self.no_overflow}
        )

    def test_first_contact_pulses_and_sticking_is_cheaper(self) -> None:
        collision = torch.zeros(1, 4, dtype=torch.bool)
        collision[0, 0] = True
        info = {'agent_collision': collision, 'agent_boundary_overflow': self.no_overflow}

        first = self.env._compute_safety_costs(info)
        self.assertAlmostEqual(
            float(first['agent_hit_cost'][0, 0]), self.env.collision_hit_cost, places=6
        )
        self.assertEqual(float(first['agent_hit_cost'][0, 1]), 0.0)

        second = self.env._compute_safety_costs(info)
        self.assertAlmostEqual(
            float(second['agent_hit_cost'][0, 0]), self.env.collision_stick_cost, places=6
        )

        # A fresh episode must not inherit the previous contact state.
        self.env._reset_rows(torch.tensor([0]))
        again = self.env._compute_safety_costs(info)
        self.assertAlmostEqual(
            float(again['agent_hit_cost'][0, 0]), self.env.collision_hit_cost, places=6
        )

    def test_clearance_cost_is_a_bounded_well(self) -> None:
        margin = self.env.clearance_safe_margin
        weight = self.env.clearance_cost_weight
        radius = self.env.config.camera_radius
        positions = torch.tensor(
            [[[-500.0, -500.0], [500.0, -500.0], [-500.0, 500.0], [500.0, 500.0]]]
        )
        self.env.obstacle_location[0, 0] = torch.tensor([0.0, 0.0])
        self.env.obstacle_radius[0, 0] = 10.0

        def clearance(gap: float) -> float:
            positions[0, 0] = torch.tensor([-(radius + 10.0 + gap), 0.0])
            set_camera_positions(self.env, positions)
            return float(self._costs()['agent_clearance_cost'][0, 0])

        self.assertEqual(clearance(margin), 0.0)
        self.assertEqual(clearance(margin + 25.0), 0.0)
        self.assertAlmostEqual(clearance(margin / 2.0), weight * 0.25, places=6)
        # Contact: the well saturates instead of exploding with the numerical error.
        self.assertAlmostEqual(clearance(0.0), weight, places=6)
        # Strictly monotone inside the band, and it never leaves [0, w_clear].
        values = [clearance(gap) for gap in (5.0, 15.0, 30.0, 35.0)]
        self.assertEqual(values, sorted(values, reverse=True))
        for value in values:
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, weight + 1e-6)

    def test_boundary_clearance_is_a_bounded_well(self) -> None:
        margin = self.env.boundary_safe_margin
        weight = self.env.boundary_clearance_weight
        radius = float(self.env.config.camera_radius)
        boundary = float(TERRAIN_SIZE) - radius  # 960 for the default config
        positions = torch.tensor(
            [[[0.0, 0.0], [100.0, 0.0], [200.0, 0.0], [300.0, 0.0]]]
        )

        def boundary_cost(x: float, overflow: float = 0.0) -> float:
            positions[0, 0] = torch.tensor([x, 0.0])
            set_camera_positions(self.env, positions)
            self.no_overflow[0, 0] = overflow
            return float(self._costs()['agent_boundary_cost'][0, 0])

        # On the wall, with zero overflow: the well alone must price the parking spot.
        self.assertAlmostEqual(boundary_cost(boundary), weight, places=6)
        self.assertEqual(boundary_cost(boundary - margin), 0.0)
        self.assertEqual(boundary_cost(boundary - margin - 25.0), 0.0)
        self.assertAlmostEqual(boundary_cost(boundary - margin / 2.0), weight * 0.25, places=6)
        # Overflow is additive on top of the potential, never a substitute for it.
        self.assertAlmostEqual(
            boundary_cost(boundary, overflow=0.5),
            weight + 0.5 * self.env.boundary_overflow_cost,
            places=6,
        )
        self.no_overflow[0, 0] = 0.0


class SuccessRateAndBonusTests(unittest.TestCase):
    def test_success_rate_excludes_short_tail_attempts(self) -> None:
        env = make_env()
        env.total_task_attempts[0] = 4
        env.successful_task_count[0] = 2
        # One active attempt with < Psi_m elapsed steps (physically impossible to finish yet),
        # and one active attempt with >= Psi_m elapsed steps (had a full budget).
        env.active_tracking_tasks[0, 0] = True
        env.task_elapsed_steps[0, 0] = env.checking_step_threshold - 1
        env.active_tracking_tasks[0, 1] = True
        env.task_elapsed_steps[0, 1] = env.checking_step_threshold

        env._observe(None)
        self.assertAlmostEqual(float(env.raw_success_rate[0]), 2.0 / 4.0, places=6)
        self.assertAlmostEqual(float(env.success_rate[0]), 2.0 / 3.0, places=6)

        # If every attempt so far is an ineligible short tail, success_rate stays 0.0.
        env.total_task_attempts[0] = 1
        env.successful_task_count[0] = 0
        env.active_tracking_tasks[0].zero_()
        env.active_tracking_tasks[0, 0] = True
        env.task_elapsed_steps[0, 0] = 5
        env._observe(None)
        self.assertEqual(float(env.raw_success_rate[0]), 0.0)
        self.assertEqual(float(env.success_rate[0]), 0.0)

    def test_task_completion_bonus_fires_once_on_threshold_reached(self) -> None:
        env = TorchMultiAgentTracking(
            'MATE-4v8-9.yaml', num_envs=1, device='cpu', seed=17, auto_reset=False,
            task_completion_bonus=3.0,
        )
        env.reset()
        env.active_tracking_tasks[0].zero_()
        env.active_tracking_tasks[0, 0] = True
        env.consecutive_tracked_steps[0, 0] = env.checking_step_threshold - 2
        env.camera_target_view_mask[0].zero_()
        env.camera_target_view_mask[0, 0, 0] = True
        env.tracked_bits[0].zero_()
        env.tracked_bits[0, 0] = True

        # Step Psi_m - 1: dense coverage reward (= 1.0) only, no completion bonus yet.
        r_before = env._apply_tracking_side_effects()
        self.assertAlmostEqual(float(r_before[0]), 1.0, places=6)
        self.assertEqual(int(env.successful_task_count[0]), 0)

        # Step Psi_m: dense coverage reward (= 1.0) + completion bonus (= 3.0).
        r_complete = env._apply_tracking_side_effects()
        self.assertAlmostEqual(float(r_complete[0]), 4.0, places=6)
        self.assertEqual(int(env.successful_task_count[0]), 1)
        self.assertFalse(bool(env.active_tracking_tasks[0, 0]))

        # Subsequent step: task is already inactive, so neither tracking reward nor bonus fires.
        r_after = env._apply_tracking_side_effects()
        self.assertEqual(float(r_after[0]), 0.0)

    def test_harvest_progress_quadratic_reward_and_clamping(self) -> None:
        env = TorchMultiAgentTracking(
            'MATE-4v8-9.yaml', num_envs=1, device='cpu', seed=19, auto_reset=False,
            tracking_base_reward=0.8, tracking_progress_reward=0.8, task_completion_bonus=15.0,
        )
        env.reset()
        psi_m = int(env.checking_step_threshold)
        env.active_tracking_tasks[0].zero_()
        env.active_tracking_tasks[0, 0] = True
        env.camera_target_view_mask[0].zero_()
        env.camera_target_view_mask[0, 0, 0] = True
        env.tracked_bits[0].zero_()
        env.tracked_bits[0, 0] = True

        # Step 1 (Psi becomes 1): 0.8 + 0.8 * (1 / psi_m)^2.
        env.consecutive_tracked_steps[0, 0] = 0
        r1 = float(env._apply_tracking_side_effects()[0])
        self.assertAlmostEqual(r1, 0.8 + 0.8 * (1.0 / psi_m) ** 2, places=6)

        # Mid-progress (Psi becomes psi_m // 2): 0.8 + 0.8 * 0.5^2 = 1.0 when psi_m is even.
        half = psi_m // 2
        env.consecutive_tracked_steps[0, 0] = half - 1
        rm = float(env._apply_tracking_side_effects()[0])
        self.assertAlmostEqual(rm, 0.8 + 0.8 * (half / float(psi_m)) ** 2, places=6)

        # Completion step (Psi becomes psi_m): 0.8 + 0.8 * 1.0^2 + 15.0 = 16.6.
        env.consecutive_tracked_steps[0, 0] = psi_m - 1
        rc = float(env._apply_tracking_side_effects()[0])
        self.assertAlmostEqual(rc, 0.8 + 0.8 + 15.0, places=6)
        self.assertFalse(bool(env.active_tracking_tasks[0, 0]))

    def test_pbrs_reward_telescopes_for_completion_and_cancels_failed_delivery(self) -> None:
        gamma = 0.99
        env = TorchMultiAgentTracking(
            'MATE-4v8-9.yaml', num_envs=1, device='cpu', seed=21, auto_reset=False,
            pbrs_reward=True, pbrs_bonus=40.0, pbrs_alpha=0.5, pbrs_gamma=gamma,
        )
        env.reset()
        psi_m = int(env.checking_step_threshold)
        env.obstacle_location.fill_(5000.0)
        env.obstacle_radius.zero_()
        env.camera_location[0] = torch.tensor(
            [[0.0, 0.0], [-800.0, -800.0], [800.0, -800.0], [-800.0, 800.0]]
        )
        env.camera_orientation[0].fill_(0.0)
        env.camera_viewing_angle[0].fill_(90.0)
        env.camera_sight_range[0].fill_(600.0)

        # Case 1: complete target 0 in exactly psi_m=40 steps.
        env.active_tracking_tasks[0].zero_()
        env.consecutive_tracked_steps[0].zero_()
        env.active_tracking_tasks[0, 0] = True
        env.target_location[0].fill_(-900.0)
        env.target_location[0, 0] = torch.tensor([200.0, 0.0])
        env.target_goals[0].fill_(-1)
        env.target_goal_bits[0].zero_()

        cam_act = torch.zeros(1, 4, 4)
        tgt_act = torch.zeros(1, env.num_targets, 2)
        discounted_sum = 0.0
        step_rewards = []
        for t in range(psi_m):
            _, _, _, info = env.step((cam_act, tgt_act))
            r_t = float(info['task_reward'][0])
            step_rewards.append(r_t)
            discounted_sum += (gamma ** t) * r_t

        self.assertAlmostEqual(step_rewards[0], gamma * 0.5, places=5)
        self.assertAlmostEqual(step_rewards[-1], 40.0 - 0.5 * (psi_m - 1), places=5)
        self.assertAlmostEqual(discounted_sum, (gamma ** (psi_m - 1)) * 40.0, places=4)
        self.assertEqual(int(env.successful_task_count[0]), 1)

        # Case 2: track target 1 for 35 steps, then lose sight and let it deliver at warehouse -> 0 discounted net.
        env.active_tracking_tasks[0].zero_()
        env.consecutive_tracked_steps[0].zero_()
        env.active_tracking_tasks[0, 1] = True
        env.target_location[0].fill_(-900.0)
        env.target_location[0, 1] = torch.tensor([200.0, 0.0])
        env.target_goals[0, 1] = 0
        env.target_goal_bits[0, 1].zero_()
        env.target_goal_bits[0, 1, 0] = 1

        fail_discounted = 0.0
        for t in range(35):
            _, _, _, info = env.step((cam_act, tgt_act))
            fail_discounted += (gamma ** t) * float(info['task_reward'][0])

        # Move target 1 out of view straight onto warehouse 0 (without abnormal -10 penalty).
        env.target_location[0, 1] = env.warehouses[0].clone()
        _, _, _, info = env.step((cam_act, tgt_act))
        clawback = float(info['task_reward'][0])
        fail_discounted += (gamma ** 35) * clawback
        self.assertAlmostEqual(clawback, -17.5, places=5)
        self.assertAlmostEqual(fail_discounted, 0.0, places=4)

    def test_pbrs_truncation_uses_pre_reset_potential_with_auto_reset(self) -> None:
        gamma = 0.99
        env = TorchMultiAgentTracking(
            'MATE-4v8-9.yaml', num_envs=1, device='cpu', seed=5,
            auto_reset=True, max_episode_steps=3,
            pbrs_reward=True, pbrs_bonus=40.0, pbrs_alpha=0.5, pbrs_gamma=gamma,
        )
        env.reset()
        env.obstacle_location.fill_(5000.0)
        env.obstacle_radius.zero_()
        env.camera_location[0] = torch.tensor(
            [[0.0, 0.0], [-800.0, -800.0], [800.0, -800.0], [-800.0, 800.0]]
        )
        env.camera_orientation[0].fill_(0.0)
        env.camera_viewing_angle[0].fill_(90.0)
        env.camera_sight_range[0].fill_(600.0)
        env.active_tracking_tasks[0].zero_()
        env.consecutive_tracked_steps[0].zero_()
        env.active_tracking_tasks[0, 0] = True
        env.target_location[0].fill_(-900.0)
        env.target_location[0, 0] = torch.tensor([200.0, 0.0])
        env.target_goals[0].fill_(-1)
        env.target_goal_bits[0].zero_()

        cam_act = torch.zeros(1, 4, 4)
        tgt_act = torch.zeros(1, env.num_targets, 2)
        for _ in range(2):
            _, _, done, _ = env.step((cam_act, tgt_act))
            self.assertFalse(bool(done[0]))
        _, _, done, info = env.step((cam_act, tgt_act))
        self.assertTrue(bool(done[0]))
        self.assertTrue(bool(info['truncated'][0]))
        # Pre-reset Phi(s_3) = 1.5 and Phi(s_2) = 1.0 -> 0.99 * 1.5 - 1.0 = +0.485.
        self.assertAlmostEqual(float(info['task_reward'][0]), gamma * 1.5 - 1.0, places=5)

    def test_pbrs_blend_interpolates_dense_and_pbrs_rewards(self) -> None:
        common = dict(
            num_envs=1,
            device='cpu',
            seed=31,
            auto_reset=False,
            tracking_base_reward=0.8,
            tracking_progress_reward=0.8,
            task_completion_bonus=15.0,
        )
        envs = {
            'dense': TorchMultiAgentTracking('MATE-4v8-9.yaml', pbrs_reward=False, **common),
            'blend0': TorchMultiAgentTracking(
                'MATE-4v8-9.yaml', pbrs_reward=True, pbrs_bonus=80.0, pbrs_alpha=0.5, pbrs_gamma=0.99, pbrs_blend=0.0, **common
            ),
            'blend05': TorchMultiAgentTracking(
                'MATE-4v8-9.yaml', pbrs_reward=True, pbrs_bonus=80.0, pbrs_alpha=0.5, pbrs_gamma=0.99, pbrs_blend=0.5, **common
            ),
            'blend1': TorchMultiAgentTracking(
                'MATE-4v8-9.yaml', pbrs_reward=True, pbrs_bonus=80.0, pbrs_alpha=0.5, pbrs_gamma=0.99, pbrs_blend=1.0, **common
            ),
        }
        cam_act = torch.zeros(1, 4, 4)
        tgt_act = torch.zeros(1, 8, 2)
        rewards = {}
        for name, env in envs.items():
            env.reset()
            env.obstacle_location.fill_(5000.0)
            env.obstacle_radius.zero_()
            env.camera_location[0] = torch.tensor(
                [[0.0, 0.0], [-800.0, -800.0], [800.0, -800.0], [-800.0, 800.0]]
            )
            env.camera_orientation[0].fill_(0.0)
            env.camera_viewing_angle[0].fill_(90.0)
            env.camera_sight_range[0].fill_(600.0)
            env.active_tracking_tasks[0].zero_()
            env.consecutive_tracked_steps[0].zero_()
            env.active_tracking_tasks[0, 0] = True
            env.consecutive_tracked_steps[0, 0] = 10
            env.target_location[0].fill_(-900.0)
            env.target_location[0, 0] = torch.tensor([200.0, 0.0])
            env.target_goals[0].fill_(-1)
            env.target_goal_bits[0].zero_()
            _, _, _, info = env.step((cam_act, tgt_act))
            rewards[name] = float(info['task_reward'][0])

        self.assertAlmostEqual(rewards['blend0'], rewards['dense'], places=5)
        self.assertAlmostEqual(
            rewards['blend05'],
            0.5 * rewards['dense'] + 0.5 * rewards['blend1'],
            places=5,
        )
        # Dynamic mutation mid-episode behaves identically to constructing with pbrs_blend=0.5.
        dyn = envs['blend0']
        dyn.pbrs_blend = 0.5
        _, _, _, dyn_info = dyn.step((cam_act, tgt_act))
        expected_dense = 0.8 + 0.8 * (12.0 / 40.0) ** 2
        expected_pbrs = 0.99 * (40.0 * 12.0 / 40.0) - (40.0 * 11.0 / 40.0)
        self.assertAlmostEqual(
            float(dyn_info['task_reward'][0]),
            0.5 * expected_dense + 0.5 * expected_pbrs,
            places=5,
        )
        with self.assertRaises(ValueError):
            TorchMultiAgentTracking('MATE-4v8-9.yaml', num_envs=1, device='cpu', pbrs_blend=-0.1)
        with self.assertRaises(ValueError):
            TorchMultiAgentTracking('MATE-4v8-9.yaml', num_envs=1, device='cpu', pbrs_blend=1.1)


class OptimizationEquivalenceTests(unittest.TestCase):
    def test_obstruct_steps_vectorized_matches_sequential_including_multi_hit(self) -> None:
        torch.manual_seed(23)
        origins = torch.empty(4, 8, 2).uniform_(-800.0, 800.0)
        steps = torch.empty(4, 8, 2).uniform_(-25.0, 25.0)
        centers = torch.empty(4, 13, 2).uniform_(-800.0, 800.0)
        radii = torch.empty(4, 13).uniform_(25.0, 60.0)
        self.assertTrue(
            torch.allclose(
                obstruct_steps(origins, steps, centers, radii),
                _obstruct_steps_sequential(origins, steps, centers, radii),
                atol=1e-6,
            )
        )

        # Force multiple overlapping circles along a single step so the multi-hit fallback runs.
        multi_origins = torch.tensor([[[0.0, 0.0]]])
        multi_steps = torch.tensor([[[20.0, 0.0]]])
        multi_centers = torch.tensor([[[12.0, 0.0], [15.0, 1.0]]])
        multi_radii = torch.tensor([[5.0, 5.0]])
        self.assertTrue(
            torch.allclose(
                obstruct_steps(multi_origins, multi_steps, multi_centers, multi_radii),
                _obstruct_steps_sequential(multi_origins, multi_steps, multi_centers, multi_radii),
                atol=1e-6,
            )
        )

    def test_compute_target_obs_false_preserves_camera_obs_and_rewards(self) -> None:
        env_full = TorchMultiAgentTracking(
            'MATE-4v8-9-mobile.yaml', num_envs=2, device='cpu', seed=99, compute_target_obs=True
        )
        env_fast = TorchMultiAgentTracking(
            'MATE-4v8-9-mobile.yaml', num_envs=2, device='cpu', seed=99, compute_target_obs=False
        )
        cam_full, tgt_full = env_full.reset()
        cam_fast, tgt_fast = env_fast.reset()
        self.assertTrue(torch.equal(cam_full, cam_fast))
        self.assertGreater(tgt_full.shape[-1], 0)
        self.assertEqual(tgt_fast.shape[-1], 0)

        torch.manual_seed(101)
        for _ in range(20):
            cam_act = torch.empty(2, env_full.num_cameras, 4).uniform_(-10.0, 10.0)
            tgt_act = torch.empty(2, env_full.num_targets, 2).uniform_(-5.0, 5.0)
            (obs_a, _), (rew_a, _), done_a, info_a = env_full.step((cam_act, tgt_act))
            (obs_b, tgt_b), (rew_b, _), done_b, info_b = env_fast.step((cam_act, tgt_act))
            self.assertEqual(tgt_b.shape[-1], 0)
            self.assertTrue(torch.equal(obs_a, obs_b))
            self.assertTrue(torch.equal(rew_a, rew_b))
            self.assertTrue(torch.equal(done_a, done_b))
            self.assertTrue(torch.equal(info_a['agent_safety_cost'], info_b['agent_safety_cost']))
            self.assertTrue(torch.equal(info_a['success_rate'], info_b['success_rate']))
            self.assertTrue(torch.equal(info_a['mean_coverage_rate'], info_b['mean_coverage_rate']))

    def test_target_public_tracking_progress_clamped_and_zeroed_on_completion(self) -> None:
        from mate import constants as consts

        self.assertEqual(consts.TARGET_STATE_DIM_PUBLIC, 6)
        env = TorchMultiAgentTracking(
            'MATE-4v8-9.yaml', num_envs=1, device='cpu', seed=17, auto_reset=False
        )
        env.reset()
        env.active_tracking_tasks[0].zero_()
        env.active_tracking_tasks[0, 0] = True
        env.consecutive_tracked_steps[0, 0] = env.checking_step_threshold // 2
        env.active_tracking_tasks[0, 1] = False
        # Simulate completed task before warehouse handover: consecutive_tracked_steps is still >= Psi_m,
        # but active_tracking_tasks is False, so public progress must be 0.0 (never stale 1.0).
        env.consecutive_tracked_steps[0, 1] = env.checking_step_threshold

        pub = env._target_states_public(lambda t: t)
        self.assertEqual(pub.shape[-1], 6)
        self.assertAlmostEqual(float(pub[0, 0, -1]), 0.5, places=6)
        self.assertEqual(float(pub[0, 1, -1]), 0.0)

    def test_task_local_weight_conserves_team_mean_and_credits_coverers(self) -> None:
        env_team = TorchMultiAgentTracking(
            'MATE-4v8-9-mobile.yaml', num_envs=1, device='cpu', seed=23, auto_reset=False,
            task_local_weight=0.0, tracking_base_reward=0.8, tracking_progress_reward=0.8,
            task_completion_bonus=15.0,
        )
        env_local = TorchMultiAgentTracking(
            'MATE-4v8-9-mobile.yaml', num_envs=1, device='cpu', seed=23, auto_reset=False,
            task_local_weight=0.7, tracking_base_reward=0.8, tracking_progress_reward=0.8,
            task_completion_bonus=15.0,
        )
        for env in (env_team, env_local):
            env.reset()
            env.obstacle_location.fill_(5000.0)
            env.obstacle_radius.zero_()
            env.camera_location[0] = torch.tensor(
                [[0.0, 0.0], [400.0, 0.0], [400.0, 40.0], [-700.0, -700.0]]
            )
            env.camera_orientation[0] = torch.tensor([0.0, 0.0, 0.0, 180.0])
            env.camera_viewing_angle[0].fill_(45.0)
            env.camera_sight_range[0].fill_(650.0)
            env.target_location[0].fill_(-900.0)
            env.target_location[0, 0] = torch.tensor([200.0, 0.0])  # covered by UAV 0 alone
            env.target_location[0, 1] = torch.tensor([600.0, 0.0])  # covered by UAV 1 & UAV 2
            env.active_tracking_tasks[0].zero_()
            env.active_tracking_tasks[0, :2] = True
            env.consecutive_tracked_steps[0].zero_()

        zero_cam = torch.zeros(1, 4, 4)
        zero_tgt = torch.zeros(1, 8, 2)
        _, _, _, info_team = env_team.step((zero_cam, zero_tgt))
        _, _, _, info_local = env_local.step((zero_cam, zero_tgt))

        # Exact equivalence when task_local_weight=0.0
        at_team = info_team['agent_task_reward'][0]
        self.assertTrue(torch.allclose(at_team, info_team['task_reward'][0].expand(4)))

        # Exact team-mean conservation when task_local_weight=0.7
        at_local = info_local['agent_task_reward'][0]
        self.assertAlmostEqual(float(at_local.mean()), float(info_local['task_reward'][0]), places=5)
        self.assertAlmostEqual(float(info_local['task_reward'][0]), float(info_team['task_reward'][0]), places=5)
        # Solo coverer (UAV 0) > shared coverers (UAV 1 == UAV 2) > idle (UAV 3)
        self.assertGreater(float(at_local[0]), float(at_local[1]))
        self.assertAlmostEqual(float(at_local[1]), float(at_local[2]), places=6)
        self.assertGreater(float(at_local[1]), float(at_local[3]))


if __name__ == '__main__':
    unittest.main()
