from __future__ import annotations

import unittest

import torch
from torch import nn

from mate.algorithms.actions import discrete_camera_actions
from mate.algorithms.model import (
    CentralizedCritic,
    CommunicationPolicy,
    CriticOutput,
    FullGraphAttention,
    GraphScheduler,
    MaskedSelfAttention,
    PolicyOutput,
)
from mate.algorithms.ppo import PIDLagrangian, PPOTrainer, RolloutBuffer, ValueNorm
from mate.config import load_config
from mate.multicamera import TorchMultiCamera


class ZeroCritic(nn.Module):
    """Critic stub returning V = 0, so advantage arithmetic stays analytically checkable."""

    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def initial_hidden(self, batch_size, agents, *, device=None, dtype=None):
        return None

    def forward(self, state, observation, hidden=None, *, reset_mask=None):
        batch, agents = observation.shape[:2]
        value = torch.zeros(
            batch, agents, 2, device=observation.device, dtype=observation.dtype
        ) + self.anchor  # keeps a grad_fn so the critic loss can still backprop
        return CriticOutput(value=value, next_hidden=None)


class FixedMovementPolicy(nn.Module):
    """Test policy that sends every camera one grid step in +x."""

    def __init__(self, edge_prob_value: float = 0.0) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.edge_prob_value = float(edge_prob_value)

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
        # No self-loop: GraphScheduler emits a strictly off-diagonal adjacency matrix.
        graph = torch.zeros(
            batch, agents, agents, device=observation.device, dtype=observation.dtype
        )
        if gumbel_noise is None:
            gumbel_noise = torch.zeros(
                batch, agents * (agents - 1), 2, device=observation.device
            )
        next_hidden = torch.zeros(
            batch, agents, 128, device=observation.device, dtype=observation.dtype
        ) + self.anchor * 0.0
        log_prob = torch.zeros(batch, agents, device=observation.device) + self.anchor * 0.0
        return PolicyOutput(
            action=action,
            log_prob=log_prob,
            log_prob_pan_zoom=log_prob * 0.5,
            log_prob_movement=log_prob * 0.5,
            entropy=torch.zeros(batch, agents, device=observation.device),
            entropy_pan_zoom=torch.zeros(batch, agents, device=observation.device),
            entropy_movement=torch.zeros(batch, agents, device=observation.device),
            value=torch.zeros(batch, agents, 2, device=observation.device) + self.anchor * 0.0,
            next_hidden=next_hidden,
            graph=graph,
            graph_density=torch.zeros(batch, device=observation.device),
            message=torch.zeros(batch, agents, 128, device=observation.device),
            hidden=next_hidden,
            graph_features=torch.zeros(batch, agents, 256, device=observation.device),
            gumbel_noise=gumbel_noise,
            logits=torch.zeros(batch, agents, 2, 25, device=observation.device),
            edge_prob_mean=torch.full(
                (batch,), self.edge_prob_value, device=observation.device
            ),
        )


    def evaluate_actions(
        self,
        observation,
        actions,
        hidden=None,
        *,
        reset_mask=None,
        gumbel_noise=None,
    ):
        """Deterministic re-evaluation used by the PPO update; log-probs are constant."""

        return self.forward(
            observation,
            hidden,
            reset_mask=reset_mask,
            deterministic=True,
            gumbel_noise=gumbel_noise,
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
        captured = {}
        original_step = env.step

        def recording_step(action):
            result = original_step(action)
            captured['info'] = result[3]
            return result

        env.step = recording_step
        trainer = PPOTrainer(FixedMovementPolicy(), env, critic=ZeroCritic())
        rollout = trainer.collect_rollout(steps=1)

        info = captured['info']
        w_hit = env.env.collision_hit_cost
        w_clear = env.env.clearance_cost_weight
        self.assertTrue(bool(rollout.collisions[0, 0]))
        self.assertTrue(bool(rollout.obstacle_collisions[0, 0]))
        # Contacts no longer end the episode: the step is a dense penalty inside it.
        self.assertFalse(bool(rollout.dones[0, 0].any()))
        self.assertFalse(bool(rollout.terminations[0, 0]))
        self.assertFalse(bool(rollout.truncations[0, 0]))
        # The contact is charged to the agent that made it and to nobody else. It halts on the
        # obstacle surface, so it also saturates the clearance well (gap = 0 -> w_clear).
        safety = rollout.safety_costs[0, 0]
        self.assertAlmostEqual(float(safety[0]), w_hit + w_clear, places=6)
        self.assertTrue(torch.allclose(safety[1:], torch.zeros(3)))
        self.assertAlmostEqual(float(info['agent_hit_cost'][0, 0]), w_hit, places=6)
        self.assertAlmostEqual(float(info['agent_clearance_cost'][0, 0]), w_clear, places=6)
        self.assertTrue(torch.allclose(info['agent_safety_cost'][0, 1:], torch.zeros(3)))
        # The legacy team-level penalty is just the mean of the per-agent cost.
        self.assertAlmostEqual(
            float(info['collision_penalty'][0]),
            -float(info['agent_safety_cost'][0].mean()),
            places=6,
        )
        scale = rollout.reward_scale
        self.assertEqual(float(scale), 1.0)  # no episode finished yet
        self.assertTrue(
            torch.allclose(rollout.task_rewards[0, 0], info['task_rewards'][0] * scale)
        )
        self.assertTrue(torch.allclose(rollout.safety_costs[0, 0], info['agent_safety_cost'][0]))
        self.assertTrue(
            torch.allclose(
                rollout.rewards[0, 0],
                rollout.task_rewards[0, 0] - rollout.safety_costs[0, 0],
            )
        )
        # This stub critic returns V = 0 and the step is non-terminal, so each channel's
        # advantage equals its own scaled signal of that single step.
        self.assertTrue(torch.allclose(rollout.task_advantages[0, 0], rollout.task_rewards[0, 0]))
        self.assertTrue(torch.allclose(rollout.cost_advantages[0, 0], rollout.safety_costs[0, 0]))
        self.assertTrue(torch.allclose(rollout.returns[0, 0], rollout.rewards[0, 0]))
        # Only the contacting agent's movement advantage is pushed down; the teammates keep the
        # task advantage because their cost advantage is zero.
        adv_mov = (
            rollout.task_advantages[0, 0]
            - trainer.cost_advantage_weight * rollout.cost_advantages[0, 0]
        )
        self.assertLess(float(adv_mov[0]), float(adv_mov[1]))


class ReturnNormalizationTests(unittest.TestCase):
    def test_rewards_are_scaled_and_stats_stay_in_raw_units(self) -> None:
        # Two-step episodes keep the test cheap while still producing completed returns.
        config = load_config('MATE-4v8-9.yaml', max_episode_steps=2)
        env = TorchMultiCamera(config, num_envs=4, device='cpu', seed=11)
        raw_net, raw_task, raw_cost = [], [], []
        original_step = env.step

        def recording_step(action):
            result = original_step(action)
            info = result[3]
            raw_net.append(result[1].mean(dim=-1).clone())
            raw_task.append(info['task_rewards'].mean(dim=-1).clone())
            raw_cost.append(info['agent_safety_cost'].mean(dim=-1).clone())
            return result

        env.step = recording_step
        trainer = PPOTrainer(FixedMovementPolicy(), env, critic=ZeroCritic())
        rollout = trainer.collect_rollout(steps=2)
        stats = trainer.update(rollout)

        net = torch.stack(raw_net)
        task = torch.stack(raw_task)
        cost = torch.stack(raw_cost)
        scale = rollout.reward_scale
        self.assertEqual(float(scale), 1.0)  # raw physical units; reward scaling is retired
        self.assertEqual(trainer.return_scaler.count, 4)  # four finished episodes
        self.assertAlmostEqual(float(stats['reward_scale']), 1.0, places=12)
        # The task signal stays team-shared; the safety cost is the only per-agent component.
        self.assertTrue(
            torch.allclose(rollout.task_rewards, rollout.task_rewards[..., :1].expand_as(rollout.task_rewards))
        )
        self.assertTrue(torch.allclose(rollout.task_rewards.mean(dim=-1), task * scale, atol=1e-6))
        self.assertTrue(torch.allclose(rollout.safety_costs.mean(dim=-1), cost * scale, atol=1e-6))
        self.assertTrue(torch.allclose(rollout.rewards.mean(dim=-1), net * scale, atol=1e-6))
        # ``mean_reward`` and channel totals are divided back into raw units for logging and swanlab,
        # while the cost breakdowns are already stored in raw units.
        self.assertAlmostEqual(stats['mean_reward'], float(net.mean()), places=4)
        self.assertAlmostEqual(stats['mean_task_reward'], float(task.mean()), places=4)
        self.assertAlmostEqual(stats['mean_safety_cost'], float(cost.mean()), places=4)
        self.assertAlmostEqual(
            stats['mean_hit_cost'] + stats['mean_clearance_cost'] + stats['mean_boundary_cost'],
            stats['mean_safety_cost'],
            places=5,
        )
        self.assertGreaterEqual(stats['return_std'], 0.0)


class CommunicationBudgetTests(unittest.TestCase):
    """Dual ascent on the expected off-diagonal graph density."""

    def _trainer(
        self,
        edge_prob_value: float,
        *,
        budget: float,
        lr: float = 0.1,
        max_lambda: float = 5.0,
        warmup: int = 0,
    ) -> PPOTrainer:
        config = load_config('MATE-4v8-9.yaml', max_episode_steps=2)
        env = TorchMultiCamera(config, num_envs=2, device='cpu', seed=7)
        return PPOTrainer(
            FixedMovementPolicy(edge_prob_value=edge_prob_value),
            env,
            comm_budget=budget,
            comm_lambda_lr=lr,
            comm_lambda_max=max_lambda,
            comm_warmup_iterations=warmup,
        )

    def test_lambda_rises_when_density_exceeds_budget(self) -> None:
        trainer = self._trainer(1.0, budget=0.5)
        stats = trainer.update(trainer.collect_rollout(steps=2))
        self.assertAlmostEqual(trainer.comm_lambda, 0.05, places=6)
        self.assertAlmostEqual(stats['comm_violation'], 0.5, places=6)
        self.assertAlmostEqual(stats['expected_density'], 1.0, places=6)
        self.assertAlmostEqual(stats['rollout_expected_density'], 1.0, places=6)

    def test_lambda_is_clipped_at_zero_below_budget(self) -> None:
        trainer = self._trainer(0.1, budget=0.5)
        trainer.update(trainer.collect_rollout(steps=2))
        self.assertEqual(trainer.comm_lambda, 0.0)

    def test_lambda_saturates_and_waits_for_warmup(self) -> None:
        trainer = self._trainer(1.0, budget=0.0, lr=10.0, max_lambda=0.5, warmup=2)
        for _ in range(2):
            trainer.update(trainer.collect_rollout(steps=2))
            self.assertEqual(trainer.comm_lambda, 0.0)  # warmup holds lambda at zero
        trainer.update(trainer.collect_rollout(steps=2))
        self.assertAlmostEqual(trainer.comm_lambda, 0.5, places=6)

    def test_budget_term_is_disabled_by_default(self) -> None:
        config = load_config('MATE-4v8-9.yaml', max_episode_steps=2)
        env = TorchMultiCamera(config, num_envs=2, device='cpu', seed=7)
        trainer = PPOTrainer(FixedMovementPolicy(), env, critic=ZeroCritic())
        self.assertIsNone(trainer.comm_budget)
        trainer.update(trainer.collect_rollout(steps=2))
        self.assertEqual(trainer.comm_lambda, 0.0)

    def test_comm_loss_brakes_at_zero_when_density_is_within_budget(self) -> None:
        trainer_ok = self._trainer(0.2, budget=0.5)
        trainer_ok.comm_lambda = 1.0
        stats_ok = trainer_ok.update(trainer_ok.collect_rollout(steps=2))
        self.assertEqual(stats_ok['comm_loss'], 0.0)

        trainer_over = self._trainer(0.8, budget=0.5)
        trainer_over.comm_lambda = 1.0
        stats_over = trainer_over.update(trainer_over.collect_rollout(steps=2))
        self.assertAlmostEqual(stats_over['comm_loss'], 0.3, places=6)

    def test_scheduler_uses_separate_lower_learning_rate(self) -> None:
        config = load_config('MATE-4v8-9.yaml', max_episode_steps=2)
        env = TorchMultiCamera(config, num_envs=2, device='cpu', seed=7)
        policy = CommunicationPolicy(env.observation_dim, hidden_dim=16, gat_dim=16, action_dim=25)
        trainer = PPOTrainer(policy, env, learning_rate=5e-3, scheduler_lr=2e-4)
        self.assertEqual(len(trainer.optimizer.param_groups), 2)
        self.assertAlmostEqual(trainer.optimizer.param_groups[0]['lr'], 5e-3)
        self.assertAlmostEqual(trainer.optimizer.param_groups[1]['lr'], 2e-4)
        self.assertEqual(
            [id(p) for p in trainer.optimizer.param_groups[1]['params']],
            [id(p) for p in policy.scheduler.parameters()],
        )

    def test_expected_density_gradient_only_reaches_the_edge_scorer(self) -> None:
        scheduler = GraphScheduler(node_features=8, hidden_features=16)
        features = torch.randn(2, 4, 8, requires_grad=True)
        _, _, edge_prob_mean = scheduler(features, deterministic=True)
        edge_prob_mean.mean().backward()
        self.assertIsNone(features.grad)
        for parameter in scheduler.edge_mlp.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(float(parameter.grad.abs().sum()), 0.0)

    def test_expected_density_is_a_probability_in_unit_interval(self) -> None:
        scheduler = GraphScheduler(node_features=8, hidden_features=16)
        features = torch.randn(3, 4, 8)
        graph, _, edge_prob_mean = scheduler(features)
        self.assertEqual(tuple(edge_prob_mean.shape), (3,))
        self.assertTrue(bool((edge_prob_mean >= 0.0).all()))
        self.assertTrue(bool((edge_prob_mean <= 1.0).all()))
        # The hard density of a single draw cannot exceed one either.
        off = graph * (1.0 - torch.eye(4))
        self.assertTrue(bool((off.sum(dim=(-1, -2)) / 12.0 <= 1.0).all()))


class G2ANetAggregationTests(unittest.TestCase):
    """Masked aggregation: no self-loop, no renormalisation, no exploding / dead edge gradient."""

    def _aggregator(self) -> MaskedSelfAttention:
        torch.manual_seed(0)
        return MaskedSelfAttention(16, key_features=16)

    def test_scheduler_never_emits_a_self_loop(self) -> None:
        scheduler = GraphScheduler(node_features=8, hidden_features=16)
        graph, _, _ = scheduler(torch.randn(2, 4, 8), deterministic=True)
        diagonal = torch.diagonal(graph, dim1=-2, dim2=-1)
        self.assertTrue(torch.allclose(diagonal, torch.zeros_like(diagonal)))

    def test_isolated_agent_gets_a_zero_message_and_a_bounded_edge_gradient(self) -> None:
        aggregator = self._aggregator()
        hidden = torch.randn(2, 4, 16, requires_grad=True)
        graph = torch.zeros(2, 4, 4, requires_grad=True)
        message = aggregator(hidden, graph)
        # Disconnected means "no teammate information", not "a renormalised self message".
        self.assertTrue(torch.allclose(message, torch.zeros_like(message)))
        message.sum().backward()
        self.assertIsNotNone(graph.grad)
        # The old ``/ normalizer.clamp_min(1e-8)`` produced ~1e8 here; the plain product stays
        # proportional to the attention coefficients.
        self.assertLess(float(graph.grad.abs().max()), 1e2)
        self.assertGreater(float(graph.grad.abs().sum()), 0.0)

    def test_single_neighbour_keeps_query_and_key_gradients(self) -> None:
        aggregator = self._aggregator()
        hidden = torch.randn(1, 4, 16)
        graph = torch.zeros(1, 4, 4)
        graph[0, 0, 1] = 1.0
        message = aggregator(hidden, graph)
        # A single incoming edge must not be renormalised to a constant weight of 1.
        self.assertGreater(float(message.abs().sum()), 0.0)
        message.sum().backward()
        self.assertIsNotNone(aggregator.query.weight.grad)
        self.assertGreater(float(aggregator.query.weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(aggregator.key.weight.grad)
        self.assertGreater(float(aggregator.key.weight.grad.abs().sum()), 0.0)

    def test_multihead_masked_self_attention_properties(self) -> None:
        torch.manual_seed(7)
        aggregator = MaskedSelfAttention(16, key_features=16, num_heads=4)
        self.assertEqual(aggregator.num_heads, 4)
        self.assertIsNone(aggregator.out_proj.bias)

        # Isolated agent receives exact zero message and bounded non-zero edge gradient.
        hidden = torch.randn(2, 4, 16, requires_grad=True)
        graph_zero = torch.zeros(2, 4, 4, requires_grad=True)
        msg_zero = aggregator(hidden, graph_zero)
        self.assertTrue(torch.allclose(msg_zero, torch.zeros_like(msg_zero)))
        msg_zero.sum().backward()
        self.assertIsNotNone(graph_zero.grad)
        self.assertLess(float(graph_zero.grad.abs().max()), 1e2)
        self.assertGreater(float(graph_zero.grad.abs().sum()), 0.0)

        # Single incoming edge keeps non-zero gradients across q/k/v/out_proj.
        aggregator.zero_grad()
        graph_one = torch.zeros(2, 4, 4)
        graph_one[:, 0, 1] = 1.0
        msg_one = aggregator(hidden.detach(), graph_one)
        self.assertGreater(float(msg_one.abs().sum()), 0.0)
        msg_one.sum().backward()
        for layer in (aggregator.query, aggregator.key, aggregator.value, aggregator.out_proj):
            self.assertIsNotNone(layer.weight.grad)
            self.assertGreater(float(layer.weight.grad.abs().sum()), 0.0)

        # Scale invariance across different agent counts (agents=6).
        msg_6 = aggregator(torch.randn(1, 6, 16), torch.ones(1, 6, 6) - torch.eye(6).unsqueeze(0))
        self.assertEqual(tuple(msg_6.shape), (1, 6, 16))
        self.assertTrue(torch.isfinite(msg_6).all())


class SplitHeadTests(unittest.TestCase):
    """The two policy heads and the two critic outputs are credited independently."""

    def test_policy_heads_are_credit_isolated(self) -> None:
        torch.manual_seed(3)
        policy = CommunicationPolicy(12, hidden_dim=16, gat_dim=16, key_dim=16)
        observation = torch.randn(1, 4, 12)
        output = policy(observation)

        def total_grad(parameter) -> float:
            # ``logits`` is a stack of the two heads, so the other head receives a structurally
            # zero gradient rather than ``None``; either way nothing must flow into it.
            return 0.0 if parameter.grad is None else float(parameter.grad.abs().sum())

        (-output.log_prob_pan_zoom.mean()).backward()
        self.assertGreater(total_grad(policy.policy_head.weight), 0.0)
        self.assertEqual(total_grad(policy.movement_head.weight), 0.0)

        policy.zero_grad(set_to_none=True)
        output = policy(observation)
        (-output.log_prob_movement.mean()).backward()
        self.assertGreater(total_grad(policy.movement_head.weight), 0.0)
        self.assertEqual(total_grad(policy.policy_head.weight), 0.0)

    def test_centralized_critic_separates_task_and_cost_gradients(self) -> None:
        torch.manual_seed(3)
        critic = CentralizedCritic(state_dim=20, observation_dim=12, hidden_dim=16)
        state = torch.randn(2, 20)
        observation = torch.randn(2, 4, 12)

        def total_grad(parameter) -> float:
            return 0.0 if parameter.grad is None else float(parameter.grad.abs().sum())

        output = critic(state, observation)
        self.assertEqual(tuple(output.value.shape), (2, 4, 2))
        output.value[..., 0].sum().backward()
        self.assertGreater(total_grad(critic.task_head.weight), 0.0)
        self.assertEqual(total_grad(critic.cost_head.weight), 0.0)
        # V_task(s, o_i) is agent-conditioned (Plan A) while remaining gradient-isolated from V_cost.
        task_values = output.value[..., 0]
        self.assertFalse(
            torch.allclose(task_values, task_values.mean(dim=-1, keepdim=True).expand_as(task_values))
        )

        critic.zero_grad(set_to_none=True)
        output = critic(state, observation)
        output.value[..., 1].sum().backward()
        self.assertGreater(total_grad(critic.cost_head.weight), 0.0)
        self.assertEqual(total_grad(critic.task_head.weight), 0.0)

    def test_critic_gradients_never_reach_the_actor(self) -> None:
        torch.manual_seed(5)
        policy = CommunicationPolicy(12, hidden_dim=16, gat_dim=16, key_dim=16)
        critic = CentralizedCritic(state_dim=20, observation_dim=12, hidden_dim=16)
        state = torch.randn(2, 20)
        observation = torch.randn(2, 4, 12)
        critic(state, observation).value.pow(2).mean().backward()
        for parameter in policy.parameters():
            self.assertIsNone(parameter.grad)

    def test_value_norm_survives_near_zero_variance(self) -> None:
        norm = ValueNorm(decay=0.0, min_std=0.1)
        norm.update(torch.zeros(16))
        targets = norm.normalize(torch.zeros(4))
        # Without the min_std floor a 1e-7 residue would be blown up to O(1).
        self.assertTrue(torch.isfinite(targets).all())
        self.assertLessEqual(float(targets.abs().max()), 1e-3)

    def test_critic_evaluate_sequence_matches_step_by_step(self) -> None:
        torch.manual_seed(17)
        critic = CentralizedCritic(state_dim=20, observation_dim=12, hidden_dim=16)
        steps, batch, agents = 5, 3, 4
        states = torch.randn(steps, batch, 20)
        observations = torch.randn(steps, batch, agents, 12)
        dones = torch.zeros(steps, batch, dtype=torch.bool)
        dones[1, 0] = True
        dones[3, 2] = True

        hidden = critic.initial_hidden(batch, agents)
        previous_done = torch.zeros(batch, dtype=torch.bool)
        step_values = []
        for timestep in range(steps):
            out = critic(states[timestep], observations[timestep], hidden, reset_mask=previous_done)
            step_values.append(out.value)
            hidden = out.next_hidden
            previous_done = dones[timestep]
        ref_values = torch.stack(step_values)

        critic.zero_grad(set_to_none=True)
        ref_values.pow(2).mean().backward()
        ref_grads = [p.grad.detach().clone() for p in critic.parameters()]

        seq_out = critic.evaluate_sequence(states, observations, dones=dones)
        self.assertTrue(torch.allclose(seq_out.value, ref_values, atol=1e-5, rtol=1e-5))

        critic.zero_grad(set_to_none=True)
        seq_out.value.pow(2).mean().backward()
        for param, ref_grad in zip(critic.parameters(), ref_grads):
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.allclose(param.grad, ref_grad, atol=1e-5, rtol=1e-5))

    def test_state_pipeline_bounds_and_final_state_before_reset(self) -> None:
        config = load_config('MATE-4v8-9-mobile.yaml', max_episode_steps=1)
        env = TorchMultiCamera(config, num_envs=2, device='cpu', seed=3)
        env.reset()
        state = env.state()
        self.assertEqual(tuple(state.shape), (2, env.state_dim))
        pipeline = env.state_pipeline
        bounded = pipeline.full_scale
        self.assertGreater(int(bounded.sum()), 0)
        self.assertLessEqual(float(state[:, bounded].abs().max()), 1.0 + 1e-4)

        action = torch.zeros(2, env.num_cameras, env.action_dim)
        _, _, done, info = env.step(action)
        self.assertTrue(bool(done.all()))  # max_episode_steps = 1 -> truncated immediately
        self.assertIn('final_state', info)
        # The snapshot must be the episode's last state, not the freshly reset s_0.
        self.assertFalse(torch.allclose(info['final_state'], info['state']))

    def test_communication_policy_deploys_without_critic(self) -> None:
        policy = CommunicationPolicy(12, hidden_dim=16, gat_dim=16, key_dim=16)
        policy.eval()
        observation = torch.randn(2, 4, 12)
        with torch.no_grad():
            output = policy(observation, deterministic=True)
        self.assertIsNone(output.value)
        self.assertEqual(tuple(output.action.shape), (2, 4, 2))
        # Deploying only the actor must be enough: no critic keys are involved.
        clone = CommunicationPolicy(12, hidden_dim=16, gat_dim=16, key_dim=16)
        clone.load_state_dict(policy.state_dict())
        with torch.no_grad():
            deployed = clone(observation, deterministic=True)
        self.assertTrue(torch.equal(deployed.action, output.action))

    def test_gatv2_does_not_collapse_and_separates_edge_probabilities(self) -> None:
        torch.manual_seed(7)
        gat = FullGraphAttention(128, 64)
        hidden = torch.randn(2, 4, 128)
        out = gat(hidden)
        self.assertEqual(tuple(out.shape), (2, 4, 64))

        def dispersion(x: torch.Tensor) -> float:
            centred = x - x.mean(dim=1, keepdim=True)
            return float(centred.norm(dim=-1).mean() / x.norm(dim=-1, keepdim=True).mean())

        # GATv1 collapsed this to ~9e-4, which is why the scheduler degenerated into a
        # global on/off switch.
        self.assertGreater(dispersion(out), 0.1)

        scheduler = GraphScheduler(node_features=64, hidden_features=32)
        agents = out.size(1)
        receiver = out.unsqueeze(2).expand(-1, -1, agents, -1)
        sender = out.unsqueeze(1).expand(-1, agents, -1, -1)
        pair = torch.cat((receiver, sender), dim=-1)
        off_diagonal = ~torch.eye(agents, dtype=torch.bool)
        logits = scheduler.edge_mlp(pair[:, off_diagonal])
        edge_prob = torch.softmax(logits, dim=-1)[..., 1]
        self.assertGreater(float(edge_prob.std()), 1e-3)

    def test_value_norm_unbiased_ema_and_round_trip(self) -> None:
        norm = ValueNorm(decay=0.99, min_std=1e-2)
        # Before the first update, ValueNorm acts as an identity transform.
        self.assertEqual(norm.mean, 0.0)
        self.assertEqual(norm.std, 1.0)
        sample1 = torch.tensor([10.0, 20.0, 30.0, 40.0])
        norm.update(sample1)
        self.assertAlmostEqual(norm.mean, float(sample1.mean()), places=6)
        self.assertAlmostEqual(norm.std, float(sample1.std(unbiased=False)), places=6)

        # Adding a shifted batch captures both within-batch and between-batch variance, while
        # keeping ~99% retention on the earlier estimate (not dropping 99% of history).
        sample2 = torch.tensor([110.0, 120.0, 130.0, 140.0])
        norm.update(sample2)
        expected_mean = (
            (0.99 * 0.01 * float(sample1.mean()) + 0.01 * float(sample2.mean()))
            / (1.0 - 0.99 ** 2)
        )
        expected_sq = (
            (0.99 * 0.01 * float(sample1.pow(2).mean()) + 0.01 * float(sample2.pow(2).mean()))
            / (1.0 - 0.99 ** 2)
        )
        expected_std = (expected_sq - expected_mean ** 2) ** 0.5
        self.assertAlmostEqual(norm.mean, expected_mean, places=5)
        self.assertAlmostEqual(norm.std, expected_std, places=5)

        restored = ValueNorm()
        restored.load_state_dict(norm.state_dict())
        self.assertAlmostEqual(restored.mean, norm.mean, places=10)
        self.assertAlmostEqual(restored.std, norm.std, places=10)

    def test_update_logs_expected_density_without_budget_and_handles_missing_critic(self) -> None:
        config = load_config('MATE-4v8-9.yaml', max_episode_steps=2)
        env = TorchMultiCamera(config, num_envs=2, device='cpu', seed=7)
        policy = CommunicationPolicy(env.observation_dim, hidden_dim=16, gat_dim=16, action_dim=25)
        trainer = PPOTrainer(policy, env)
        rollout = trainer.collect_rollout(steps=2)
        self.assertFalse(trainer.critic.training)
        stats = trainer.update(rollout)
        self.assertTrue(trainer.critic.training)
        self.assertGreater(stats['expected_density'], 0.0)

        # Degraded no-critic path must not crash on value_loss.
        trainer_no_critic = PPOTrainer(FixedMovementPolicy(edge_prob_value=0.4), env)
        trainer_no_critic.critic = None
        trainer_no_critic.critic_optimizer = None
        no_critic_stats = trainer_no_critic.update(trainer_no_critic.collect_rollout(steps=2))
        self.assertAlmostEqual(no_critic_stats['expected_density'], 0.4, places=6)
        self.assertEqual(no_critic_stats['value_loss'], 0.0)

    def test_evaluate_actions_sequence_matches_step_by_step(self) -> None:
        torch.manual_seed(11)
        policy = CommunicationPolicy(12, hidden_dim=16, gat_dim=16, key_dim=16, action_dim=25)
        steps, batch, agents = 5, 3, 4
        observations = torch.randn(steps, batch, agents, 12)
        actions = torch.randint(0, 25, (steps, batch, agents, 2))
        initial_hidden = torch.randn(batch, agents, 16)
        dones = torch.zeros(steps, batch, dtype=torch.bool)
        dones[1, 0] = True
        dones[3, 2] = True
        gumbel_noise = torch.randn(steps, batch, agents * (agents - 1), 2)

        hidden = initial_hidden
        previous_done = torch.zeros(batch, dtype=torch.bool)
        step_outputs = []
        for t in range(steps):
            out = policy.evaluate_actions(
                observations[t],
                actions[t],
                hidden,
                reset_mask=previous_done,
                gumbel_noise=gumbel_noise[t],
            )
            step_outputs.append(out)
            hidden = out.next_hidden
            previous_done = dones[t]

        ref_loss = (
            torch.stack([o.log_prob_pan_zoom for o in step_outputs]).mean()
            + torch.stack([o.log_prob_movement for o in step_outputs]).mean()
            + torch.stack([o.edge_prob_mean for o in step_outputs]).mean()
        )
        policy.zero_grad(set_to_none=True)
        ref_loss.backward()
        ref_grads = [p.grad.detach().clone() for p in policy.parameters()]

        seq_out = policy.evaluate_actions_sequence(
            observations,
            actions,
            initial_hidden,
            dones=dones,
            gumbel_noise=gumbel_noise,
        )
        for field in (
            'log_prob_pan_zoom',
            'log_prob_movement',
            'entropy_pan_zoom',
            'entropy_movement',
            'graph_density',
            'edge_prob_mean',
        ):
            expected = torch.stack([getattr(o, field) for o in step_outputs])
            self.assertTrue(
                torch.allclose(getattr(seq_out, field), expected, atol=1e-5, rtol=1e-5),
                f'Mismatch in {field}',
            )

        seq_loss = (
            seq_out.log_prob_pan_zoom.mean()
            + seq_out.log_prob_movement.mean()
            + seq_out.edge_prob_mean.mean()
        )
        policy.zero_grad(set_to_none=True)
        seq_loss.backward()
        for param, ref_grad in zip(policy.parameters(), ref_grads):
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.allclose(param.grad, ref_grad, atol=1e-5, rtol=1e-5))

    def test_logit_clamp_centers_before_tanh_preventing_same_sign_collapse(self) -> None:
        scheduler = GraphScheduler(node_features=8, hidden_features=16)
        neg_pair = torch.tensor([[[-26.0, -55.0]]])
        clamped_neg = scheduler._clamp_logits(neg_pair, scheduler.logit_clamp)
        self.assertAlmostEqual(float(clamped_neg[0, 0, 0]), 3.0, places=3)
        self.assertAlmostEqual(float(clamped_neg[0, 0, 1]), -3.0, places=3)
        self.assertAlmostEqual(float(clamped_neg.sum()), 0.0, places=5)
        self.assertEqual(int(clamped_neg.argmax(dim=-1).item()), 0)

        pos_pair = torch.tensor([[[26.0, 55.0]]])
        clamped_pos = scheduler._clamp_logits(pos_pair, scheduler.logit_clamp)
        self.assertAlmostEqual(float(clamped_pos[0, 0, 0]), -3.0, places=3)
        self.assertAlmostEqual(float(clamped_pos[0, 0, 1]), 3.0, places=3)
        self.assertAlmostEqual(float(clamped_pos.sum()), 0.0, places=5)
        self.assertEqual(int(clamped_pos.argmax(dim=-1).item()), 1)

    def test_env_minibatch_update_and_actor_only_kl_early_stop(self) -> None:
        config = load_config('MATE-4v8-9.yaml', max_episode_steps=2)
        env = TorchMultiCamera(config, num_envs=4, device='cpu', seed=7)
        policy = CommunicationPolicy(env.observation_dim, hidden_dim=16, gat_dim=16, action_dim=25)
        trainer = PPOTrainer(
            policy,
            env,
            ppo_epochs=3,
            num_minibatches=4,
            target_kl=1e-9,
            scheduler_weight_decay=1e-4,
        )
        self.assertAlmostEqual(trainer.optimizer.param_groups[1]['weight_decay'], 1e-4)

        counts = {'actor': 0, 'critic': 0}
        orig_actor_step = trainer.optimizer.step
        orig_critic_step = trainer.critic_optimizer.step

        def count_actor_step(*args, **kwargs):
            counts['actor'] += 1
            return orig_actor_step(*args, **kwargs)

        def count_critic_step(*args, **kwargs):
            counts['critic'] += 1
            return orig_critic_step(*args, **kwargs)

        trainer.optimizer.step = count_actor_step
        trainer.critic_optimizer.step = count_critic_step

        rollout = trainer.collect_rollout(steps=2)
        stats = trainer.update(rollout)
        self.assertEqual(stats.get('early_stopped'), 1.0)
        # Epoch-end KL check lets epoch 0 finish all 4 minibatches before halting the actor,
        # while the critic keeps running through all 3 epochs * 4 minibatches = 12 steps.
        self.assertGreaterEqual(counts['actor'], 4)
        self.assertEqual(counts['actor'] % 4, 0)
        self.assertLess(counts['actor'], 12)
        self.assertEqual(counts['critic'], 12)

    def test_graph_scheduler_zero_mode_and_need_expected_grad_parity(self) -> None:
        torch.manual_seed(31)
        policy = CommunicationPolicy(12, hidden_dim=16, gat_dim=16, key_dim=16, action_dim=25)
        observation = torch.randn(2, 4, 12)
        actions = torch.randint(0, 25, (3, 2, 4, 2))
        obs_seq = torch.randn(3, 2, 4, 12)
        noise_seq = torch.randn(3, 2, 12, 2)

        policy.scheduler.force_zero_graph = True
        zero_out = policy(observation)
        self.assertTrue(torch.equal(zero_out.graph, torch.zeros_like(zero_out.graph)))
        self.assertTrue(torch.equal(zero_out.edge_prob_mean, torch.zeros(2)))
        self.assertTrue(torch.equal(zero_out.message, torch.zeros_like(zero_out.message)))
        policy.scheduler.force_zero_graph = False

        out_with_grad = policy.evaluate_actions_sequence(
            obs_seq, actions, gumbel_noise=noise_seq, need_expected_grad=True
        )
        out_no_grad = policy.evaluate_actions_sequence(
            obs_seq, actions, gumbel_noise=noise_seq, need_expected_grad=False
        )
        self.assertTrue(torch.allclose(out_with_grad.edge_prob_mean, out_no_grad.edge_prob_mean, atol=1e-6))
        self.assertTrue(torch.allclose(out_with_grad.log_prob, out_no_grad.log_prob, atol=1e-6))
        self.assertTrue(out_with_grad.edge_prob_mean.requires_grad)
        self.assertFalse(out_no_grad.edge_prob_mean.requires_grad)

    def test_rollout_buffer_as_batch_segmented_episode_stats_match_staggered_resets(self) -> None:
        steps, envs, agents = 5, 3, 2
        buf = RolloutBuffer(initial_hidden=torch.zeros(envs, agents, 4))
        tasks_per_step = torch.arange(steps * envs * agents, dtype=torch.float32).view(steps, envs, agents)
        costs_per_step = torch.full((steps, envs, agents), 0.5)
        dones = torch.zeros(steps, envs, agents, dtype=torch.bool)
        dones[1, 0, :] = True
        dones[1, 2, :] = True
        dones[3, 1, :] = True
        dones[4, 0, :] = True
        zeros_e = torch.zeros(envs)
        zeros_ea = torch.zeros(envs, agents)
        zeros_ea2 = torch.zeros(envs, agents, 2)
        for t in range(steps):
            buf.add(
                observation=torch.zeros(envs, agents, 6),
                action=torch.zeros(envs, agents, 2, dtype=torch.int64),
                task_reward=tasks_per_step[t],
                safety_cost=costs_per_step[t],
                hit_cost=zeros_ea,
                clearance_cost=zeros_ea,
                boundary_cost=zeros_ea,
                done=dones[t],
                terminated=dones[t, :, 0],
                truncated=zeros_e.bool(),
                bootstrap_value=zeros_ea2,
                old_log_prob=zeros_ea,
                old_log_prob_pan_zoom=zeros_ea,
                old_log_prob_movement=zeros_ea,
                old_value=zeros_ea2,
                gumbel_noise=torch.zeros(envs, agents * (agents - 1), 2),
                graph_density=zeros_e,
                collision=zeros_e.bool(),
                obstacle_collision=zeros_e.bool(),
                inter_uav_collision=zeros_e.bool(),
                boundary_crossing=zeros_e.bool(),
                collision_count=zeros_e.to(torch.int64),
                collision_step=zeros_e.to(torch.int64),
                tracking_progress=zeros_e,
                instant_coverage_rate=zeros_e,
                success_rate=zeros_e,
                mean_coverage_rate=zeros_e,
                edge_prob_mean=zeros_e,
            )
        buf.finish(torch.zeros(envs, agents, 6), zeros_ea2)
        batch = buf.as_batch(gamma=0.99, gae_lambda=0.95)
        self.assertEqual(batch.completed_episode_lengths.tolist(), [2, 2, 4, 3])
        team_tasks = tasks_per_step.mean(dim=-1)
        expected_tasks = [
            float(team_tasks[:2, 0].sum()),
            float(team_tasks[:2, 2].sum()),
            float(team_tasks[:4, 1].sum()),
            float(team_tasks[2:5, 0].sum()),
        ]
        self.assertTrue(
            torch.allclose(batch.completed_episode_task_returns, torch.tensor(expected_tasks))
        )
        expected_costs = [1.0, 1.0, 2.0, 1.5]
        self.assertTrue(
            torch.allclose(batch.completed_episode_safety_costs, torch.tensor(expected_costs))
        )

    def test_gumbel_max_sampling_and_uniform_choice_match_exact_distributions(self) -> None:
        from mate.env import TorchMultiAgentTracking

        torch.manual_seed(123)
        raw_logits = torch.tensor([[1.2, -0.5, 0.3, -1.8, 0.8], [-0.4, 1.5, -0.9, 0.2, 0.0]])
        logits = raw_logits.view(1, 1, 2, 5).expand(20_000, 1, 2, 5).clone()
        graph = torch.zeros(20_000, 1, 1)
        actions, _, _, _, _, _, _, _, _ = CommunicationPolicy._decode_distributions(
            logits, graph, deterministic=False
        )
        for head in (0, 1):
            counts = torch.bincount(actions[:, 0, head], minlength=5).float() / 20_000.0
            expected = torch.softmax(raw_logits[head], dim=-1)
            self.assertTrue(
                torch.allclose(counts, expected, atol=0.02),
                f'head={head} empirical={counts.tolist()} expected={expected.tolist()}',
            )

        env = TorchMultiAgentTracking('MATE-4v8-9.yaml', num_envs=20_000, device='cpu', seed=77)
        mask = torch.tensor([[True, False, True, False]]).expand(20_000, 4)
        chosen = env._choice_uniform(mask)
        freq = torch.bincount(chosen, minlength=4).float() / 20_000.0
        self.assertTrue(torch.allclose(freq, torch.tensor([0.5, 0.0, 0.5, 0.0]), atol=0.02))

        empty_mask = torch.zeros(20_000, 4, dtype=torch.bool)
        fallback = env._choice_uniform(empty_mask)
        freq_empty = torch.bincount(fallback, minlength=4).float() / 20_000.0
        self.assertTrue(torch.allclose(freq_empty, torch.full((4,), 0.25), atol=0.02))

    def test_entity_centric_policy_zero_visible_no_nan_and_sequence_parity(self) -> None:
        from mate import constants as consts

        torch.manual_seed(42)
        env = TorchMultiCamera('MATE-4v8-9-mobile.yaml', num_envs=2, device='cpu', seed=5)
        env.reset()
        layout = (env.num_cameras, env.env.num_targets, env.env.num_obstacles)
        policy = CommunicationPolicy(
            env.observation_dim, hidden_dim=32, gat_dim=32, key_dim=16, entity_layout=layout
        )

        # 1) Zero visible targets/obstacles/teammates must stay finite in both fwd and bwd.
        env.env.camera_target_view_mask.zero_()
        env.env.camera_obstacle_view_mask.zero_()
        env.env.camera_obstacle_observations.zero_()
        env.env.camera_camera_view_mask.zero_()
        cam_raw_empty, _ = env.env._observe(None)
        obs_empty = env.observation_pipeline(cam_raw_empty)
        policy.zero_grad(set_to_none=True)
        out_empty = policy(obs_empty)
        loss_empty = -(out_empty.log_prob.mean() + out_empty.entropy.mean())
        loss_empty.backward()
        self.assertTrue(torch.isfinite(out_empty.logits).all())
        for name, param in policy.named_parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all(), f'Non-finite grad on {name}')

        # 2) Permutation invariance across target and obstacle entity slots.
        obs_full = env.reset()
        env.env.camera_target_view_mask.fill_(True)
        env.env.camera_obstacle_view_mask.fill_(True)
        env.env._compute_camera_obstacle_observations()
        cam_raw_vis, _ = env.env._observe(None)
        obs_vis = env.observation_pipeline(cam_raw_vis)
        idx = consts.camera_observation_indices(*layout)
        obs_perm = obs_vis.clone()
        t_stride = consts.TARGET_STATE_DIM_PUBLIC + 1
        t_block = obs_vis[..., idx[2]:idx[3]].view(2, 4, layout[1], t_stride)
        obs_perm[..., idx[2]:idx[3]] = t_block[:, :, torch.randperm(layout[1]), :].reshape(2, 4, -1)
        o_stride = consts.OBSTACLE_STATE_DIM + 1
        o_block = obs_vis[..., idx[3]:idx[4]].view(2, 4, layout[2], o_stride)
        obs_perm[..., idx[3]:idx[4]] = o_block[:, :, torch.randperm(layout[2]), :].reshape(2, 4, -1)
        with torch.no_grad():
            enc_a = policy.observation_encoder(obs_vis)
            enc_b = policy.observation_encoder(obs_perm)
        self.assertTrue(torch.allclose(enc_a, enc_b, atol=1e-5, rtol=1e-5))

        # 2b) Changing entity counts obs[..., 0:3] must not alter EntityCentricEncoder output
        # (self_idx at obs[..., 3] stays intact for teammate self-slot masking).
        obs_counts = obs_vis.clone()
        obs_counts[..., 0] = 16.0
        obs_counts[..., 1] = 24.0
        obs_counts[..., 2] = 18.0
        with torch.no_grad():
            enc_counts = policy.observation_encoder(obs_counts)
        self.assertTrue(torch.allclose(enc_a, enc_counts, atol=1e-6, rtol=1e-6))

        # 3) Step-by-step vs evaluate_actions_sequence parity with mid-rollout dones.
        steps, batch, agents = 5, 2, 4
        obs_seq = obs_vis.unsqueeze(0).expand(steps, -1, -1, -1).clone()
        obs_seq = obs_seq + 0.05 * torch.randn_like(obs_seq)
        actions = torch.randint(0, 25, (steps, batch, agents, 2))
        initial_hidden = torch.randn(batch, agents, 32)
        dones = torch.zeros(steps, batch, dtype=torch.bool)
        dones[2, 1] = True
        gumbel_noise = torch.randn(steps, batch, agents * (agents - 1), 2)

        hidden = initial_hidden
        previous_done = torch.zeros(batch, dtype=torch.bool)
        step_outputs = []
        for t in range(steps):
            out_t = policy.evaluate_actions(
                obs_seq[t], actions[t], hidden, reset_mask=previous_done, gumbel_noise=gumbel_noise[t]
            )
            step_outputs.append(out_t)
            hidden = out_t.next_hidden
            previous_done = dones[t]
        ref_loss = (
            torch.stack([o.log_prob_pan_zoom for o in step_outputs]).mean()
            + torch.stack([o.log_prob_movement for o in step_outputs]).mean()
        )
        policy.zero_grad(set_to_none=True)
        ref_loss.backward()
        ref_grads = [p.grad.detach().clone() if p.grad is not None else None for p in policy.parameters()]

        seq_out = policy.evaluate_actions_sequence(
            obs_seq, actions, initial_hidden, dones=dones, gumbel_noise=gumbel_noise, need_expected_grad=False
        )
        self.assertTrue(
            torch.allclose(seq_out.log_prob, torch.stack([o.log_prob for o in step_outputs]), atol=1e-5)
        )
        seq_loss = seq_out.log_prob_pan_zoom.mean() + seq_out.log_prob_movement.mean()
        policy.zero_grad(set_to_none=True)
        seq_loss.backward()
        for p, g_ref in zip(policy.parameters(), ref_grads):
            if g_ref is None:
                continue
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.allclose(p.grad, g_ref, atol=1e-5, rtol=1e-5))

    def test_pid_lagrangian_one_sided_derivative_anti_windup_and_warm_start(self) -> None:
        pid = PIDLagrangian(
            budget=0.10, kp=2.0, ki=0.5, kd=3.0, ema_alpha=0.5,
            init_lambda=1.0, lambda_min=0.0, lambda_max=4.0, warmup_iterations=1,
        )
        self.assertEqual(pid.value, 1.0)
        # Warmup step holds init_lambda.
        self.assertEqual(pid.update(0.30), 1.0)
        # Violation worsens (0.30 -> 0.50 => ema=0.40, delta=+0.30, d_ema=+0.10 > 0): P + I + D active.
        val_worse = pid.update(0.50)
        self.assertGreater(val_worse, 1.0 + 0.5 * 0.30 + 2.0 * 0.30)
        # Violation improves (0.50 -> 0.20 => ema=0.30, d_ema=-0.10): one-sided D=0.
        val_improve = pid.update(0.20)
        expected_i = 1.0 + 0.5 * 0.30 + 0.5 * 0.20
        expected_v = expected_i + 2.0 * 0.20
        self.assertAlmostEqual(val_improve, expected_v, places=6)
        # Anti-windup integral stays clamped at lambda_max=4.0; below budget releases smoothly.
        for _ in range(30):
            pid.update(1.0)
        self.assertLessEqual(pid.integral, 4.0)
        self.assertAlmostEqual(pid.integral, 4.0, places=6)
        # With ema_alpha=0.5, a few zero-cost rollouts bring ema_cost below budget=0.10 and release integral.
        for _ in range(5):
            pid.update(0.0)
        self.assertLess(pid.integral, 4.0)

        restored = PIDLagrangian(budget=0.5)
        restored.load_state_dict(pid.state_dict())
        self.assertAlmostEqual(restored.value, pid.value, places=9)
        self.assertAlmostEqual(restored.integral, pid.integral, places=9)

    def test_strict_cost_decomposition_and_pid_trainer_update(self) -> None:
        config = load_config('MATE-4v8-9-mobile.yaml', max_episode_steps=4)
        env = TorchMultiCamera(config, num_envs=2, device='cpu', seed=9)
        layout = (env.num_cameras, env.env.num_targets, env.env.num_obstacles)
        policy = CommunicationPolicy(
            env.observation_dim, hidden_dim=16, gat_dim=16, action_dim=25, entity_layout=layout
        )
        trainer = PPOTrainer(
            policy, env, ppo_epochs=2, num_minibatches=2,
            safety_budget=0.05, safety_lambda_init=1.5, safety_lambda_min=0.3,
            safety_lambda_max=5.0, soft_cost_weight=0.5,
        )
        self.assertAlmostEqual(trainer.safety_pid.lambda_min, 0.3, places=6)
        rollout = trainer.collect_rollout(steps=4)
        self.assertTrue(
            torch.allclose(rollout.hard_costs + rollout.soft_costs, rollout.safety_costs, atol=1e-6)
        )
        stats = trainer.update(rollout)
        self.assertIn('safety_lambda', stats)
        self.assertIn('safety_budget', stats)
        self.assertIn('mean_hard_cost', stats)
        self.assertIn('mean_soft_cost', stats)
        self.assertIn('agent_obstacle_step_rate', stats)
        self.assertIn('agent_inter_uav_step_rate', stats)
        self.assertIn('agent_collision_step_rate', stats)
        self.assertAlmostEqual(stats['safety_budget'], 0.05, places=6)
        # Hard cost must contain only collision impacts (hit_cost); boundary_overflow lives in soft_cost.
        self.assertTrue(torch.allclose(rollout.hard_costs, rollout.hit_costs, atol=1e-6))
        # Repeated zero-cost updates must floor both value and integral at safety_lambda_min=0.3.
        for _ in range(200):
            trainer.safety_pid.update(0.0)
        self.assertAlmostEqual(trainer.safety_pid.value, 0.3, places=6)
        self.assertAlmostEqual(trainer.safety_pid.integral, 0.3, places=6)

    def test_camera_safety_sense_range_and_unified_teammate_collision_encoder(self) -> None:
        config = load_config('MATE-4v8-9-mobile.yaml', max_episode_steps=4)
        self.assertAlmostEqual(config.camera_safety_sense_range, 400.0)
        env = TorchMultiCamera(config, num_envs=1, device='cpu', seed=3)
        env.reset()
        # Place cam 0 at (0, 0) facing +x (0 deg, 45 deg FOV); cam 1 behind at (-200, 0) (<400);
        # cam 2 behind at (-500, 0) (>400); cam 3 far at (0, 700).
        env.env.camera_location[0] = torch.tensor(
            [[0.0, 0.0], [-200.0, 0.0], [-500.0, 0.0], [0.0, 700.0]], dtype=env.env.dtype
        )
        env.env.camera_orientation[0].fill_(0.0)
        env.env.camera_viewing_angle[0].fill_(45.0)
        env.env._compute_view_masks()
        mask0 = env.env.camera_camera_view_mask[0, 0]
        self.assertTrue(bool(mask0[0]))   # self-loop
        self.assertTrue(bool(mask0[1]))   # rear teammate within safety_sense_range=400
        self.assertFalse(bool(mask0[2]))  # rear teammate beyond 400 and outside FOV
        self.assertFalse(bool(mask0[3]))  # side teammate beyond 400 and outside FOV

        # Obstacle-free layout (num_obstacles=0, num_cameras=4) still routes teammates through collision branch.
        env_no_obs = TorchMultiCamera('MATE-4v8-0.yaml', num_envs=2, device='cpu', seed=11)
        obs_no_obs = env_no_obs.reset()
        layout_no_obs = (env_no_obs.num_cameras, env_no_obs.env.num_targets, env_no_obs.env.num_obstacles)
        policy_no_obs = CommunicationPolicy(
            env_no_obs.observation_dim, hidden_dim=32, gat_dim=32, key_dim=16, entity_layout=layout_no_obs
        )
        out = policy_no_obs(obs_no_obs)
        self.assertTrue(torch.isfinite(out.logits).all())

    def test_asymmetric_wide_critic_sequence_parity_and_gradient_isolation(self) -> None:
        torch.manual_seed(29)
        critic = CentralizedCritic(
            state_dim=32,
            observation_dim=16,
            hidden_dim=16,
            task_hidden_dim=32,
            task_mlp_layers=2,
        )
        linear_layers = [m for m in critic.state_encoder if isinstance(m, torch.nn.Linear)]
        self.assertEqual(len(linear_layers), 2)
        self.assertEqual(critic.task_gru.hidden_size, 32)
        self.assertEqual(critic.cost_gru.hidden_size, 16)

        steps, batch, agents = 5, 3, 4
        init_h = critic.initial_hidden(batch, agents)
        self.assertEqual(tuple(init_h.task.shape), (batch, 32))
        self.assertEqual(tuple(init_h.cost.shape), (batch, agents, 16))

        states = torch.randn(steps, batch, 32)
        observations = torch.randn(steps, batch, agents, 16)
        dones = torch.zeros(steps, batch, dtype=torch.bool)
        dones[1, 0] = True
        dones[3, 2] = True

        # Step-by-step reference
        hidden = init_h
        prev_done = torch.zeros(batch, dtype=torch.bool)
        step_values = []
        for t in range(steps):
            out = critic(states[t], observations[t], hidden, reset_mask=prev_done)
            step_values.append(out.value)
            hidden = out.next_hidden
            prev_done = dones[t]
        ref_values = torch.stack(step_values)
        critic.zero_grad(set_to_none=True)
        ref_values.pow(2).mean().backward()
        ref_grads = [p.grad.detach().clone() for p in critic.parameters()]

        # Sequence path parity
        seq_out = critic.evaluate_sequence(states, observations, initial_hidden=init_h, dones=dones)
        self.assertTrue(torch.allclose(seq_out.value, ref_values, atol=1e-5, rtol=1e-5))
        critic.zero_grad(set_to_none=True)
        seq_out.value.pow(2).mean().backward()
        for param, ref_grad in zip(critic.parameters(), ref_grads):
            self.assertTrue(torch.allclose(param.grad, ref_grad, atol=1e-5, rtol=1e-5))

        # Task/cost branch gradient isolation
        critic.zero_grad(set_to_none=True)
        critic.evaluate_sequence(states, observations, dones=dones).value[..., 0].sum().backward()
        self.assertGreater(float(critic.task_head.weight.grad.abs().sum()), 0.0)
        self.assertEqual(float(critic.cost_head.weight.grad.abs().sum()), 0.0)

    def test_wide_256_actor_and_critic_end_to_end_update(self) -> None:
        torch.manual_seed(31)
        config = load_config('MATE-4v8-9-mobile.yaml', max_episode_steps=8)
        env = TorchMultiCamera(config, num_envs=2, device='cpu', seed=7)
        layout = (env.num_cameras, env.env.num_targets, env.env.num_obstacles)
        policy = CommunicationPolicy(
            env.observation_dim, hidden_dim=256, gat_dim=256, action_dim=25, entity_layout=layout
        )
        trainer = PPOTrainer(
            policy,
            env,
            ppo_epochs=1,
            num_minibatches=1,
            critic_task_hidden_dim=256,
            critic_cost_hidden_dim=128,
            critic_task_mlp_layers=2,
        )
        self.assertEqual(policy.gru.hidden_size, 256)
        self.assertEqual(policy.comm_fusion[0].in_features, 512)
        self.assertEqual(policy.self_fusion[1].in_features, 256)
        self.assertEqual(policy.policy_head.in_features, 256)
        self.assertEqual(trainer.critic.task_gru.hidden_size, 256)
        self.assertEqual(trainer.critic.cost_gru.hidden_size, 128)
        stats = trainer.train_iteration(4)
        for key, value in stats.items():
            self.assertTrue(torch.isfinite(torch.tensor(float(value))), f'Non-finite metric {key}={value}')

    def test_factorized_action_heads_parity_logits_and_legacy_joint(self) -> None:
        torch.manual_seed(41)
        config = load_config('MATE-4v8-9-mobile.yaml', max_episode_steps=8)
        env = TorchMultiCamera(config, num_envs=2, device='cpu', seed=11)
        layout = (env.num_cameras, env.env.num_targets, env.env.num_obstacles)
        policy = CommunicationPolicy(
            env.observation_dim, hidden_dim=32, gat_dim=32, action_dim=25,
            entity_layout=layout, factorized_actions=True,
        )
        self.assertEqual(policy.policy_head.out_features, 10)
        self.assertEqual(policy.movement_head.out_features, 10)

        steps, batch, agents = 4, 2, env.num_cameras
        obs_seq = torch.randn(steps, batch, agents, env.observation_dim)
        # Keep visibility flags valid and zero-padded slots clean.
        init_h = policy.initial_hidden(batch, agents)
        dones = torch.zeros(steps, batch, dtype=torch.bool)
        dones[2, 1] = True

        # Step-by-step rollout & exact joint 25-dim Categorical parity
        h = init_h
        prev_d = torch.zeros(batch, dtype=torch.bool)
        acts, noises, step_lp_cam, step_lp_mov, step_ent_cam, step_ent_mov = [], [], [], [], [], []
        for t in range(steps):
            out = policy(obs_seq[t], h, reset_mask=prev_d, deterministic=False)
            self.assertEqual(tuple(out.logits.shape), (batch, agents, 2, 25))
            cat = torch.distributions.Categorical(logits=out.logits)
            self.assertTrue(torch.allclose(cat.entropy()[..., 0], out.entropy_pan_zoom, atol=1e-5))
            self.assertTrue(torch.allclose(cat.entropy()[..., 1], out.entropy_movement, atol=1e-5))
            self.assertTrue(torch.allclose(cat.log_prob(out.action)[..., 0], out.log_prob_pan_zoom, atol=1e-5))
            self.assertTrue(torch.allclose(cat.log_prob(out.action)[..., 1], out.log_prob_movement, atol=1e-5))
            acts.append(out.action)
            noises.append(out.gumbel_noise)
            step_lp_cam.append(out.log_prob_pan_zoom)
            step_lp_mov.append(out.log_prob_movement)
            step_ent_cam.append(out.entropy_pan_zoom)
            step_ent_mov.append(out.entropy_movement)
            h = out.next_hidden
            prev_d = dones[t]

        seq_out = policy.evaluate_actions_sequence(
            obs_seq, torch.stack(acts), init_h, dones=dones, gumbel_noise=torch.stack(noises)
        )
        self.assertTrue(torch.allclose(seq_out.log_prob_pan_zoom, torch.stack(step_lp_cam), atol=1e-5))
        self.assertTrue(torch.allclose(seq_out.log_prob_movement, torch.stack(step_lp_mov), atol=1e-5))
        self.assertTrue(torch.allclose(seq_out.entropy_pan_zoom, torch.stack(step_ent_cam), atol=1e-5))
        self.assertTrue(torch.allclose(seq_out.entropy_movement, torch.stack(step_ent_mov), atol=1e-5))

        # Legacy joint 25+25 head compatibility
        legacy = CommunicationPolicy(
            env.observation_dim, hidden_dim=32, gat_dim=32, action_dim=25,
            entity_layout=layout, factorized_actions=False,
        )
        self.assertEqual(legacy.policy_head.out_features, 25)
        self.assertEqual(legacy.movement_head.out_features, 25)
        legacy_out = legacy(obs_seq[0], init_h, deterministic=True)
        self.assertEqual(tuple(legacy_out.logits.shape), (batch, agents, 2, 25))

    def test_entity_target_polar_features_and_active_primary_bypass(self) -> None:
        from mate import constants as consts
        from mate.algorithms.model import EntityCentricEncoder

        torch.manual_seed(53)
        enc = EntityCentricEncoder(4, 8, 9, hidden_dim=128)
        s0, s1, s2, s3, s4, s5 = consts.camera_observation_indices(4, 8, 9)
        obs = torch.zeros(2, 4, enc.observation_dim)
        # Set camera optical axis along +x (scaled) and FOV=45 deg.
        obs[..., s1 + 3] = 650.0 / consts.TERRAIN_WIDTH
        obs[..., s1 + 4] = 0.0
        obs[..., s1 + 5] = (45.0 / (0.5 * consts.MAX_CAMERA_VIEWING_ANGLE)) - 1.0
        # Zero-visible forward and backward pass stays strictly finite (no atan2/sqrt NaN).
        obs.requires_grad_(True)
        out_empty = enc(obs)
        self.assertTrue(torch.isfinite(out_empty).all())
        out_empty.sum().backward()
        self.assertTrue(torch.isfinite(obs.grad).all())

        # Inactive (completed) target must not alter the active primary target bypass.
        base_obs = obs.detach().clone()
        t_view = base_obs[..., s2:s3].view(2, 4, 8, consts.TARGET_STATE_DIM_PUBLIC + 1)
        t_view[:, :, 0, 0] = 300.0 / consts.TERRAIN_WIDTH
        t_view[:, :, 0, 1] = 100.0 / consts.TERRAIN_WIDTH
        t_view[:, :, 0, 4] = 1.0  # active
        t_view[:, :, 0, 5] = 0.5  # prog = 0.75
        t_view[:, :, 0, 6] = 1.0  # visible
        # Check _build_target_tokens signed angle: +y relative to +x camera axis => sin_err > 0.
        cam_priv = base_obs[..., s1:s2].reshape(-1, consts.CAMERA_STATE_DIM_PRIVATE)
        t_tok, _, _, is_act = enc._build_target_tokens(
            t_view[..., :-1].reshape(-1, 8, consts.TARGET_STATE_DIM_PUBLIC), cam_priv
        )
        self.assertEqual(t_tok.shape[-1], consts.TARGET_STATE_DIM_PUBLIC + 10)
        self.assertGreater(float(t_tok[0, 0, consts.TARGET_STATE_DIM_PUBLIC + 5]), 0.0)
        self.assertTrue(bool(is_act[0, 0]))
        self.assertFalse(bool(is_act[0, 1]))

        # Cross-camera agreement on normalized world coordinates (abs_x, abs_y):
        # camera 0 at (100, -50) sees target at world (400, 150) => dx=+300, dy=+200;
        # camera 1 at (600, 250) sees the SAME world target => dx=-200, dy=-100.
        wc_obs = torch.zeros(1, 2, enc.observation_dim)
        wc_obs[0, 0, s1 + 0] = 100.0 / consts.TERRAIN_WIDTH
        wc_obs[0, 0, s1 + 1] = -50.0 / consts.TERRAIN_WIDTH
        wc_obs[0, 0, s1 + 3] = 650.0 / consts.TERRAIN_WIDTH
        wc_obs[0, 0, s1 + 5] = (45.0 / (0.5 * consts.MAX_CAMERA_VIEWING_ANGLE)) - 1.0
        wc_obs[0, 1, s1 + 0] = 600.0 / consts.TERRAIN_WIDTH
        wc_obs[0, 1, s1 + 1] = 250.0 / consts.TERRAIN_WIDTH
        wc_obs[0, 1, s1 + 3] = -650.0 / consts.TERRAIN_WIDTH
        wc_obs[0, 1, s1 + 5] = (45.0 / (0.5 * consts.MAX_CAMERA_VIEWING_ANGLE)) - 1.0
        wc_t = wc_obs[..., s2:s3].view(1, 2, 8, consts.TARGET_STATE_DIM_PUBLIC + 1)
        wc_t[0, 0, 0, 0] = 300.0 / consts.TERRAIN_WIDTH
        wc_t[0, 0, 0, 1] = 200.0 / consts.TERRAIN_WIDTH
        wc_t[0, 0, 0, 4] = 1.0
        wc_t[0, 0, 0, 6] = 1.0
        wc_t[0, 1, 0, 0] = -200.0 / consts.TERRAIN_WIDTH
        wc_t[0, 1, 0, 1] = -100.0 / consts.TERRAIN_WIDTH
        wc_t[0, 1, 0, 4] = 1.0
        wc_t[0, 1, 0, 6] = 1.0
        wc_tok, _, _, _ = enc._build_target_tokens(
            wc_t[..., :-1].reshape(-1, 8, consts.TARGET_STATE_DIM_PUBLIC),
            wc_obs[..., s1:s2].reshape(-1, consts.CAMERA_STATE_DIM_PRIVATE),
        )
        abs_xy_0 = wc_tok[0, 0, consts.TARGET_STATE_DIM_PUBLIC + 8 : consts.TARGET_STATE_DIM_PUBLIC + 10]
        abs_xy_1 = wc_tok[1, 0, consts.TARGET_STATE_DIM_PUBLIC + 8 : consts.TARGET_STATE_DIM_PUBLIC + 10]
        self.assertAlmostEqual(float(abs_xy_0[0]), 400.0 / consts.TERRAIN_SIZE, places=5)
        self.assertAlmostEqual(float(abs_xy_0[1]), 150.0 / consts.TERRAIN_SIZE, places=5)
        self.assertTrue(torch.allclose(abs_xy_0, abs_xy_1, atol=1e-5))

        # Make target 1 visible & completed (inactive): primary target index stays target 0.
        obs_with_done = base_obs.clone()
        t_done = obs_with_done[..., s2:s3].view(2, 4, 8, consts.TARGET_STATE_DIM_PUBLIC + 1)
        t_done[:, :, 1, 0] = 100.0 / consts.TERRAIN_WIDTH
        t_done[:, :, 1, 4] = -1.0  # inactive
        t_done[:, :, 1, 5] = 1.0
        t_done[:, :, 1, 6] = 1.0   # visible
        self.assertTrue(torch.isfinite(enc(obs_with_done)).all())

        # Permutation invariance over targets (swap slot 0 and slot 3).
        perm_obs = base_obs.clone()
        tp = perm_obs[..., s2:s3].view(2, 4, 8, consts.TARGET_STATE_DIM_PUBLIC + 1)
        tmp = tp[:, :, 0].clone()
        tp[:, :, 0] = tp[:, :, 3]
        tp[:, :, 3] = tmp
        self.assertTrue(torch.allclose(enc(base_obs), enc(perm_obs), atol=1e-5))

    def test_hide_obs_progress_masks_actor_obs_but_preserves_critic_state(self) -> None:
        from mate import constants as consts
        from mate.algorithms.model import EntityCentricEncoder

        config = load_config('MATE-4v8-9-mobile-rand.yaml', max_episode_steps=4)
        env_show = TorchMultiCamera(config, num_envs=1, device='cpu', seed=5, hide_obs_progress=False)
        env_hide = TorchMultiCamera(config, num_envs=1, device='cpu', seed=5, hide_obs_progress=True)
        env_show.reset()
        env_hide.reset()

        # Place target 0 directly in front of camera 0 with an active tracking task.
        for env in (env_show, env_hide):
            env.env.camera_location[0, 0] = torch.tensor([0.0, 0.0], dtype=env.env.dtype)
            env.env.camera_orientation[0, 0] = 0.0
            env.env.camera_viewing_angle[0, 0] = 45.0
            env.env.target_location[0, 0] = torch.tensor([200.0, 0.0], dtype=env.env.dtype)
            env.env.active_tracking_tasks[0, 0] = True
            env.env.consecutive_tracked_steps[0, 0] = 0
            env.env._compute_view_masks()

        def observe_and_state(env):
            cam_raw, _ = env.env._observe(None)
            return env.observation_pipeline(cam_raw), env.state()

        obs_show_0, st_show_0 = observe_and_state(env_show)
        obs_hide_0, st_hide_0 = observe_and_state(env_hide)

        for env in (env_show, env_hide):
            env.env.consecutive_tracked_steps[0, 0] = 25

        obs_show_25, st_show_25 = observe_and_state(env_show)
        obs_hide_25, st_hide_25 = observe_and_state(env_hide)

        # Visible obs with hide_obs_progress=False must change when Psi jumps 0 -> 25.
        self.assertFalse(torch.allclose(obs_show_0, obs_show_25))
        self.assertFalse(torch.allclose(st_show_0, st_show_25))

        # With hide_obs_progress=True, camera obs is bitwise identical across Psi 0 -> 25,
        # dim 5 stays -1.0 (scaled 0.0), dim 4 (is_active_task) stays +1.0, and state() matches.
        self.assertTrue(torch.equal(obs_hide_0, obs_hide_25))
        self.assertTrue(torch.equal(st_hide_0, st_show_0))
        self.assertTrue(torch.equal(st_hide_25, st_show_25))
        self.assertFalse(torch.allclose(st_hide_0, st_hide_25))

        _, _, s2, s3, _, _ = consts.camera_observation_indices(
            env_hide.num_cameras, env_hide.env.num_targets, env_hide.env.num_obstacles
        )
        t_view = obs_hide_25[..., s2:s3].view(1, env_hide.num_cameras, env_hide.env.num_targets, -1)
        self.assertGreater(float(t_view[0, 0, 0, 6]), 0.5)   # target 0 visible to camera 0
        self.assertAlmostEqual(float(t_view[0, 0, 0, 4]), 1.0, places=5)   # is_active_task kept
        self.assertAlmostEqual(float(t_view[0, 0, 0, 5]), -1.0, places=5)  # progress masked to 0 -> -1

        enc = EntityCentricEncoder(
            env_hide.num_cameras,
            env_hide.env.num_targets,
            env_hide.env.num_obstacles,
            hidden_dim=64,
        )
        enc.eval()
        with torch.no_grad():
            e0 = enc(obs_hide_0)
            e25 = enc(obs_hide_25)
        self.assertTrue(torch.isfinite(e25).all())
        self.assertTrue(torch.equal(e0, e25))

    def test_post_comm_fusion_nonlinear_interaction_and_parity(self) -> None:
        torch.manual_seed(73)
        config = load_config('MATE-4v8-9-mobile-rand.yaml', max_episode_steps=8)
        env = TorchMultiCamera(config, num_envs=2, device='cpu', seed=17, hide_obs_progress=True)
        layout = (env.num_cameras, env.env.num_targets, env.env.num_obstacles)
        policy = CommunicationPolicy(
            env.observation_dim,
            hidden_dim=32,
            gat_dim=32,
            action_dim=25,
            entity_layout=layout,
            factorized_actions=True,
        )

        # 1. Second-order nonlinear interaction term between h and x must be non-zero.
        h = torch.randn(2, 4, 32)
        x = torch.randn(2, 4, 32)
        z0 = torch.zeros_like(h)
        cross_term = (
            policy._fuse_decision_features(h, x)
            - policy._fuse_decision_features(h, z0)
            - policy._fuse_decision_features(z0, x)
            + policy._fuse_decision_features(z0, z0)
        )
        self.assertGreater(float(cross_term.abs().max()), 1e-4)

        # 2. Exact parity between step-by-step evaluate_actions and batched evaluate_actions_sequence.
        steps, batch, agents = 5, 2, env.num_cameras
        obs_seq = torch.randn(steps, batch, agents, env.observation_dim)
        actions = torch.randint(0, 25, (steps, batch, agents, 2))
        dones = torch.zeros(steps, batch, dtype=torch.bool)
        dones[2, 0] = True
        noise = torch.rand(steps, batch, agents * (agents - 1), 2).clamp(1e-5, 1.0 - 1e-5)
        gumbel = -torch.log(-torch.log(noise))
        init_h = policy.initial_hidden(batch, agents)

        policy.eval()
        with torch.no_grad():
            seq_out = policy.evaluate_actions_sequence(
                obs_seq, actions, init_h, dones=dones, gumbel_noise=gumbel
            )
            step_lp = []
            step_h = init_h
            for t in range(steps):
                rm = dones[t - 1] if t > 0 else None
                out_t = policy.evaluate_actions(
                    obs_seq[t], actions[t], step_h, reset_mask=rm, gumbel_noise=gumbel[t]
                )
                step_lp.append(out_t.log_prob)
                step_h = out_t.next_hidden
            step_lp_t = torch.stack(step_lp, dim=0)
        self.assertTrue(torch.allclose(seq_out.log_prob, step_lp_t, atol=1e-5))

        # 3. Zero-graph mode produces exact zero message and finite non-zero gradients through
        # isomorphic self_fusion & GRU, with zero leakage into comm_fusion/comm_alpha.
        policy.train()
        policy.scheduler.force_zero_graph = True
        policy.scheduler.freeze_full_graph = False
        policy.zero_grad()
        out_zero = policy.evaluate_actions_sequence(
            obs_seq, actions, init_h, dones=dones, gumbel_noise=gumbel
        )
        self.assertEqual(float(out_zero.message.abs().max()), 0.0)
        self.assertTrue(torch.isfinite(out_zero.log_prob).all())
        (-out_zero.log_prob.mean()).backward()
        for name, param in [
            ('policy_head', policy.policy_head.weight),
            ('movement_head', policy.movement_head.weight),
            ('self_fusion.1', policy.self_fusion[1].weight),
            ('self_fusion.3', policy.self_fusion[3].weight),
            ('gru', policy.gru.weight_ih_l0),
        ]:
            self.assertIsNotNone(param.grad, f'Missing grad for {name} in zero-graph mode')
            self.assertTrue(torch.isfinite(param.grad).all(), f'Non-finite grad for {name}')
            self.assertGreater(float(param.grad.abs().sum()), 0.0, f'Zero grad for {name}')
        self.assertTrue(
            policy.comm_alpha.grad is None or float(policy.comm_alpha.grad.abs().sum()) == 0.0
        )

        # 4. Full-graph mode sends non-zero gradients into self/comm fusion, alpha, edge_key/val, GRU, encoder.
        policy.scheduler.force_zero_graph = False
        policy.scheduler.freeze_full_graph = True
        policy.zero_grad()
        out_full = policy.evaluate_actions_sequence(
            obs_seq, actions, init_h, dones=dones, gumbel_noise=gumbel
        )
        (-out_full.log_prob.mean()).backward()
        for name, param in [
            ('self_fusion.1', policy.self_fusion[1].weight),
            ('comm_fusion.0', policy.comm_fusion[0].weight),
            ('comm_alpha', policy.comm_alpha),
            ('message_aggregator.edge_key', policy.message_aggregator.edge_key.weight),
            ('message_aggregator.edge_value', policy.message_aggregator.edge_value.weight),
            ('message_aggregator.out_proj', policy.message_aggregator.out_proj.weight),
            ('gru', policy.gru.weight_ih_l0),
            ('encoder.self_mlp', policy.observation_encoder.self_mlp[0].weight),
        ]:
            self.assertIsNotNone(param.grad, f'Missing grad for {name} in full-graph mode')
            self.assertTrue(torch.isfinite(param.grad).all(), f'Non-finite grad for {name}')
            self.assertGreater(float(param.grad.abs().sum()), 0.0, f'Zero grad for {name}')

        # 5. Legacy fusion mode stays intact for backwards compatibility.
        legacy_pol = CommunicationPolicy(
            env.observation_dim,
            hidden_dim=32,
            gat_dim=32,
            action_dim=25,
            entity_layout=layout,
            factorized_actions=True,
            use_edge_geo=False,
            fusion_mode='legacy',
        )
        self.assertIsNotNone(legacy_pol.post_comm_fusion)
        self.assertIsNone(legacy_pol.comm_alpha)
        legacy_out = legacy_pol.evaluate_actions_sequence(
            obs_seq, actions, init_h, dones=dones, gumbel_noise=gumbel
        )
        self.assertTrue(torch.isfinite(legacy_out.log_prob).all())

    def test_edge_conditioned_geo_hard_mask_zero_leakage_and_alpha_logging(self) -> None:
        torch.manual_seed(107)
        config = load_config('MATE-4v8-9-mobile-hard.yaml', max_episode_steps=8)
        env = TorchMultiCamera(config, num_envs=2, device='cpu', seed=41, hide_obs_progress=True)
        layout = (env.num_cameras, env.env.num_targets, env.env.num_obstacles)
        pol = CommunicationPolicy(
            env.observation_dim,
            hidden_dim=32,
            gat_dim=32,
            action_dim=25,
            entity_layout=layout,
            use_edge_geo=True,
            fusion_mode='rezero',
        )
        pol.eval()

        # Risk 3: when edge (0, 2) has g_02 == 0, perturbing agent 2's geometry causes exact 0.0 change at agent 0.
        hidden = torch.randn(2, 4, 32)
        graph = torch.tensor(
            [[[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]]], dtype=hidden.dtype
        ).expand(2, -1, -1).clone()
        pos_a = torch.tensor(
            [[[0.0, 0.0], [0.2, 0.1], [-0.5, 0.4], [0.6, -0.3]]], dtype=hidden.dtype
        ).expand(2, -1, -1).clone()
        pos_b = pos_a.clone()
        pos_b[:, 2, :] = torch.tensor([[0.9, -0.9]])
        geo_a = pol._compute_edge_geometry(pos_a, 2, 4, hidden.device, hidden.dtype)
        geo_b = pol._compute_edge_geometry(pos_b, 2, 4, hidden.device, hidden.dtype)
        with torch.no_grad():
            msg_a = pol.message_aggregator(hidden, graph, edge_geo=geo_a)
            msg_b = pol.message_aggregator(hidden, graph, edge_geo=geo_b)
        # Agent 0 has only edge from agent 1 (not agent 2) -> exact 0.0 change.
        self.assertEqual(float((msg_a[:, 0] - msg_b[:, 0]).abs().max()), 0.0)
        # Agent 1 has edge from agent 2 -> strictly non-zero change.
        self.assertGreater(float((msg_a[:, 1] - msg_b[:, 1]).abs().max()), 1e-4)

        # Zero-shot 4v8 -> 8v16 compatibility with edge_geo + rezero.
        cfg8 = load_config('MATE-8v16-9-mobile-rand.yaml', max_episode_steps=4)
        env8 = TorchMultiCamera(cfg8, num_envs=1, device='cpu', seed=43, hide_obs_progress=True)
        pol8 = CommunicationPolicy(
            env8.observation_dim,
            hidden_dim=32,
            gat_dim=32,
            action_dim=25,
            entity_layout=(env8.num_cameras, env8.env.num_targets, env8.env.num_obstacles),
            use_edge_geo=True,
            fusion_mode='rezero',
        )
        pol8.load_state_dict(pol.state_dict())
        pol8.eval()
        with torch.no_grad():
            o8 = pol8(env8.reset(), deterministic=True)
        self.assertTrue(torch.isfinite(o8.logits).all())

        # PPOTrainer logs finite comm_alpha_abs_mean & comm_alpha_mean.
        pol.train()
        pol.scheduler.freeze_full_graph = True
        trainer = PPOTrainer(pol, env, learning_rate=1e-3, ppo_epochs=1, num_minibatches=1)
        stats = trainer.train_iteration(4)
        self.assertIn('comm_alpha_abs_mean', stats)
        self.assertIn('comm_alpha_mean', stats)
        self.assertTrue(torch.isfinite(torch.tensor(stats['comm_alpha_abs_mean'])))
        self.assertGreater(stats['comm_alpha_abs_mean'], 0.0)

    def test_local_task_critic_ippo_invariance_parity_and_step(self) -> None:
        from mate.algorithms.model import CentralizedCritic

        torch.manual_seed(101)
        config = load_config('MATE-4v8-9-mobile-rand.yaml', max_episode_steps=8)
        env = TorchMultiCamera(config, num_envs=2, device='cpu', seed=21, hide_obs_progress=True)
        critic = CentralizedCritic(
            env.state_dim,
            env.observation_dim,
            hidden_dim=32,
            task_hidden_dim=48,
            local_task_critic=True,
        )
        self.assertIsNone(critic.task_obs_encoder)
        self.assertIsNone(critic.task_fusion)

        steps, batch, agents = 5, 2, env.num_cameras
        states_a = torch.randn(steps, batch, env.state_dim)
        states_b = torch.randn(steps, batch, env.state_dim) * 100.0 + 7.0
        obs_seq = torch.randn(steps, batch, agents, env.observation_dim)
        dones = torch.zeros(steps, batch, dtype=torch.bool)
        dones[2, 1] = True

        out_a = critic.evaluate_sequence(states_a, obs_seq, dones=dones)
        out_b = critic.evaluate_sequence(states_b, obs_seq, dones=dones)
        self.assertTrue(torch.equal(out_a.value, out_b.value))

        # Step-by-step parity with evaluate_sequence.
        h = critic.initial_hidden(batch, agents)
        step_vals = []
        for t in range(steps):
            rm = dones[t - 1] if t > 0 else None
            ot = critic(states_a[t], obs_seq[t], h, reset_mask=rm)
            step_vals.append(ot.value)
            h = ot.next_hidden
        self.assertTrue(torch.allclose(out_a.value, torch.stack(step_vals, dim=0), atol=1e-5))

        # End-to-end PPOTrainer update with critic_mode='local'.
        layout = (env.num_cameras, env.env.num_targets, env.env.num_obstacles)
        policy = CommunicationPolicy(
            env.observation_dim, hidden_dim=32, gat_dim=32, action_dim=25, entity_layout=layout
        )
        policy.scheduler.force_zero_graph = True
        trainer = PPOTrainer(
            policy,
            env,
            ppo_epochs=1,
            num_minibatches=1,
            critic_task_hidden_dim=48,
            critic_cost_hidden_dim=32,
            critic_mode='local',
        )
        stats = trainer.train_iteration(4)
        for key, value in stats.items():
            self.assertTrue(torch.isfinite(torch.tensor(float(value))), f'Non-finite {key}={value}')

    def test_commnet_mean_aggregation_exact_and_zero_graph(self) -> None:
        from mate.algorithms.model import MaskedSelfAttention

        torch.manual_seed(102)
        agg = MaskedSelfAttention(16, num_heads=4, aggregation='mean')
        hidden = torch.randn(2, 4, 16)
        eye = torch.eye(4, dtype=torch.bool)
        full_graph = (~eye).float().unsqueeze(0).expand(2, -1, -1)
        out = agg(hidden, full_graph)

        val = agg.value(hidden)
        expected_pre = (val.sum(dim=1, keepdim=True) - val) / 3.0
        expected = agg.out_proj(expected_pre)
        self.assertTrue(torch.allclose(out, expected, atol=1e-5))

        out_zero = agg(hidden, torch.zeros_like(full_graph))
        self.assertEqual(float(out_zero.abs().max()), 0.0)

        out.pow(2).mean().backward()
        self.assertIsNotNone(agg.value.weight.grad)
        self.assertGreater(float(agg.value.weight.grad.abs().sum()), 0.0)

    def test_static_knn_and_random_graph_modes_and_replay_parity(self) -> None:
        torch.manual_seed(103)
        config = load_config('MATE-4v8-9-mobile-rand.yaml', max_episode_steps=8)
        env = TorchMultiCamera(config, num_envs=2, device='cpu', seed=23, hide_obs_progress=True)
        layout = (env.num_cameras, env.env.num_targets, env.env.num_obstacles)
        policy = CommunicationPolicy(
            env.observation_dim, hidden_dim=32, gat_dim=32, action_dim=25, entity_layout=layout
        )

        # k-NN picks exact nearest spatial neighbour when density=0.33 => k = round(0.33 * 3) = 1.
        policy.scheduler.static_mode = 'knn'
        policy.scheduler.static_density = 0.33
        gf = torch.zeros(1, 4, 32)
        pos = torch.tensor([[[0.0, 0.0], [0.1, 0.0], [0.8, 0.0], [0.9, 0.0]]])
        graph_knn, _, dens_knn = policy.scheduler(gf, agent_positions=pos)
        self.assertAlmostEqual(float(dens_knn[0]), 1.0 / 3.0, places=5)
        expected_knn = torch.tensor(
            [[[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]], dtype=graph_knn.dtype
        )
        self.assertTrue(torch.equal(graph_knn, expected_knn))

        # Random graph mode replays bitwise identically from saved gumbel_noise across seq vs step.
        policy.scheduler.static_mode = 'random'
        policy.scheduler.static_density = 0.5
        steps, batch, agents = 5, 2, env.num_cameras
        obs_seq = torch.randn(steps, batch, agents, env.observation_dim)
        actions = torch.randint(0, 25, (steps, batch, agents, 2))
        dones = torch.zeros(steps, batch, dtype=torch.bool)
        init_h = policy.initial_hidden(batch, agents)
        policy.eval()
        with torch.no_grad():
            seq_out = policy.evaluate_actions_sequence(obs_seq, actions, init_h, dones=dones)
            saved_noise = seq_out.gumbel_noise
            step_h = init_h
            step_graphs = []
            step_lp = []
            for t in range(steps):
                ot = policy.evaluate_actions(
                    obs_seq[t], actions[t], step_h, gumbel_noise=saved_noise[t]
                )
                step_graphs.append(ot.graph)
                step_lp.append(ot.log_prob)
                step_h = ot.next_hidden
        self.assertTrue(torch.equal(seq_out.graph, torch.stack(step_graphs, dim=0)))
        self.assertTrue(torch.allclose(seq_out.log_prob, torch.stack(step_lp, dim=0), atol=1e-5))

    def test_cross_scale_4v8_to_8v16_zero_shot_load(self) -> None:
        torch.manual_seed(104)
        cfg4 = load_config('MATE-4v8-9-mobile-rand.yaml', max_episode_steps=4)
        cfg8 = load_config('MATE-8v16-9-mobile-rand.yaml', max_episode_steps=4)
        env4 = TorchMultiCamera(cfg4, num_envs=1, device='cpu', seed=31, hide_obs_progress=True)
        env8 = TorchMultiCamera(cfg8, num_envs=1, device='cpu', seed=31, hide_obs_progress=True)
        pol4 = CommunicationPolicy(
            env4.observation_dim,
            hidden_dim=64,
            gat_dim=64,
            action_dim=25,
            entity_layout=(env4.num_cameras, env4.env.num_targets, env4.env.num_obstacles),
        )
        pol8 = CommunicationPolicy(
            env8.observation_dim,
            hidden_dim=64,
            gat_dim=64,
            action_dim=25,
            entity_layout=(env8.num_cameras, env8.env.num_targets, env8.env.num_obstacles),
        )
        pol8.load_state_dict(pol4.state_dict())
        pol8.eval()
        obs8 = env8.reset()
        with torch.no_grad():
            out8 = pol8(obs8, deterministic=True)
        self.assertEqual(tuple(out8.action.shape), (1, 8, 2))
        self.assertEqual(tuple(out8.graph.shape), (1, 8, 8))
        self.assertTrue(torch.isfinite(out8.logits).all())

    def test_mobile_hard_s6_config_and_rollout(self) -> None:
        torch.manual_seed(105)
        cfg = load_config('MATE-4v8-9-mobile-hard.yaml', max_episode_steps=8)
        self.assertEqual(cfg.camera_max_sight_range, 450.0)
        self.assertEqual(cfg.camera_safety_sense_range, 180.0)
        env = TorchMultiCamera(cfg, num_envs=2, device='cpu', seed=37, hide_obs_progress=True)
        self.assertEqual(env.num_cameras, 4)
        self.assertEqual(env.env.num_targets, 8)
        obs = env.reset()
        cam_loc = env.env.camera_location
        tgt_loc = env.env.target_location
        self.assertLessEqual(float(cam_loc.abs().max()), 250.0 + 1e-4)
        self.assertLessEqual(float(tgt_loc.abs().max()), 750.0 + 1e-4)
        policy = CommunicationPolicy(
            env.observation_dim,
            hidden_dim=32,
            gat_dim=32,
            action_dim=25,
            entity_layout=(env.num_cameras, env.env.num_targets, env.env.num_obstacles),
        )
        policy.eval()
        hidden = policy.initial_hidden(2, env.num_cameras)
        for _ in range(4):
            with torch.no_grad():
                out = policy(obs, hidden=hidden, deterministic=True)
            self.assertTrue(torch.isfinite(out.logits).all())
            self.assertTrue(torch.isfinite(out.action).all())
            env_action = discrete_camera_actions(
                out.action[..., 0],
                cfg.camera_rotation_step,
                cfg.camera_zooming_step,
                movement_actions=out.action[..., 1],
                camera_step_size=cfg.camera_step_size,
            )
            obs, reward, done, info = env.step(env_action)
            self.assertTrue(torch.isfinite(reward).all())
            self.assertTrue(torch.isfinite(info['agent_safety_cost']).all())
            hidden = out.next_hidden

    def test_pulse_and_hold_comm_memory_parity_reset_and_grads(self) -> None:
        torch.manual_seed(111)
        config = load_config('MATE-4v8-9-mobile-hard.yaml', max_episode_steps=16)
        env = TorchMultiCamera(config, num_envs=2, device='cpu', seed=51, hide_obs_progress=True)
        layout = (env.num_cameras, env.env.num_targets, env.env.num_obstacles)
        pol = CommunicationPolicy(
            env.observation_dim,
            hidden_dim=16,
            gat_dim=16,
            action_dim=25,
            entity_layout=layout,
            use_edge_geo=True,
            fusion_mode='rezero',
            use_comm_memory=True,
        )
        self.assertEqual(pol.state_dim, 2 * 16 + 1)

        steps, batch, agents, hdim = 7, 2, env.num_cameras, 16
        obs_seq = torch.randn(steps, batch, agents, env.observation_dim)
        act_seq = torch.randint(0, 25, (steps, batch, agents, 2))
        noise_seq = torch.randn(steps, batch, agents * (agents - 1), 2)
        dones = torch.zeros(steps, batch, dtype=torch.bool)
        dones[3, 0] = True
        init_state = torch.cat(
            (
                torch.randn(batch, agents, hdim) * 0.2,
                torch.randn(batch, agents, hdim) * 0.3,
                torch.tensor([[[1.0]] * agents, [[0.0]] * agents]),
            ),
            dim=-1,
        )

        # (1) Forward + backward parity: sequence parallel scan vs step-by-step loop.
        pol.zero_grad()
        seq_out = pol.evaluate_actions_sequence(
            obs_seq, act_seq, init_state, dones=dones, gumbel_noise=noise_seq
        )
        loss_seq = (
            seq_out.log_prob_pan_zoom.sum()
            + 0.7 * seq_out.log_prob_movement.sum()
            + 0.3 * seq_out.message.pow(2).sum()
        )
        loss_seq.backward()
        seq_grads = {
            name: p.grad.detach().clone()
            for name, p in pol.named_parameters()
            if p.grad is not None
        }

        pol.zero_grad()
        h = init_state
        prev_done = torch.zeros(batch, dtype=torch.bool)
        lp_pz, lp_mv, msgs, next_states, hiddens = [], [], [], [], []
        for t in range(steps):
            o = pol.evaluate_actions(
                obs_seq[t], act_seq[t], h, reset_mask=prev_done, gumbel_noise=noise_seq[t]
            )
            lp_pz.append(o.log_prob_pan_zoom)
            lp_mv.append(o.log_prob_movement)
            msgs.append(o.message)
            next_states.append(o.next_hidden)
            hiddens.append(o.hidden)
            h = o.next_hidden
            prev_done = dones[t]
        loss_step = (
            torch.stack(lp_pz).sum()
            + 0.7 * torch.stack(lp_mv).sum()
            + 0.3 * torch.stack(msgs).pow(2).sum()
        )
        loss_step.backward()
        self.assertTrue(torch.allclose(seq_out.log_prob_pan_zoom, torch.stack(lp_pz), atol=1e-5, rtol=1e-4))
        self.assertTrue(torch.allclose(seq_out.log_prob_movement, torch.stack(lp_mv), atol=1e-5, rtol=1e-4))
        self.assertTrue(torch.allclose(seq_out.message, torch.stack(msgs), atol=1e-5, rtol=1e-4))
        self.assertTrue(torch.allclose(seq_out.next_hidden, torch.stack(next_states), atol=1e-5, rtol=1e-4))
        self.assertTrue(torch.allclose(seq_out.hidden, torch.stack(hiddens), atol=1e-5, rtol=1e-4))
        self.assertEqual(tuple(seq_out.hidden.shape), (steps, batch, agents, hdim))
        self.assertEqual(tuple(seq_out.next_hidden.shape), (steps, batch, agents, 2 * hdim + 1))

        for name in (
            'comm_mem_gate.weight',
            'comm_mem_gate.bias',
            'comm_mem_decay',
            'comm_alpha',
            'scheduler.edge_mlp.0.weight',
        ):
            self.assertIn(name, seq_grads)
            p_grad = dict(pol.named_parameters())[name].grad
            self.assertIsNotNone(p_grad)
            self.assertTrue(torch.allclose(seq_grads[name], p_grad, atol=1e-4, rtol=1e-3), f'grad mismatch on {name}')

        # (2) Pulse persistence (~0.9^k decay, has_mem=1.0) & exact reset to 0.0.
        pol.eval()
        with torch.no_grad():
            pol.scheduler.freeze_full_graph = True
            pol.scheduler.force_zero_graph = False
            o0 = pol(obs_seq[0], hidden=pol.initial_hidden(batch, agents), deterministic=True)
            _, mem0, hm0 = pol._unpack_state(o0.next_hidden)
            self.assertGreater(float(mem0.abs().max()), 1e-4)
            self.assertTrue(torch.allclose(hm0, torch.ones_like(hm0)))

            pol.scheduler.freeze_full_graph = False
            pol.scheduler.force_zero_graph = True
            gamma = torch.sigmoid(pol.comm_mem_decay).view(1, 1, hdim)
            h_cur = o0.next_hidden
            for k in range(1, 4):
                ok = pol(obs_seq[k], hidden=h_cur, deterministic=True)
                _, mem_k, hm_k = pol._unpack_state(ok.next_hidden)
                self.assertTrue(torch.allclose(mem_k, mem0 * (gamma ** k), atol=1e-5, rtol=1e-4))
                self.assertTrue(torch.allclose(hm_k, torch.ones_like(hm_k)))
                h_cur = ok.next_hidden

            # Reset env 0 -> exact zero memory and has_mem under zero graph.
            o_rst = pol(
                obs_seq[4],
                hidden=h_cur,
                reset_mask=torch.tensor([True, False]),
                deterministic=True,
            )
            _, mem_rst, hm_rst = pol._unpack_state(o_rst.next_hidden)
            self.assertEqual(float(mem_rst[0].abs().max()), 0.0)
            self.assertEqual(float(hm_rst[0].abs().max()), 0.0)
            self.assertGreater(float(mem_rst[1].abs().max()), 1e-4)

        # (3) force_zero_graph from initial zero state has exact zero leakage.
        pol.train()
        pol.zero_grad()
        pol.scheduler.force_zero_graph = True
        pol.scheduler.freeze_full_graph = False
        oz = pol.evaluate_actions_sequence(
            obs_seq[:3], act_seq[:3], pol.initial_hidden(batch, agents), dones=dones[:3], gumbel_noise=noise_seq[:3]
        )
        self.assertEqual(float(oz.message.abs().max()), 0.0)
        _, mem_z, hm_z = pol._unpack_state(oz.next_hidden)
        self.assertEqual(float(mem_z.abs().max()), 0.0)
        self.assertEqual(float(hm_z.abs().max()), 0.0)
        oz.log_prob.sum().backward()
        self.assertTrue(pol.comm_alpha.grad is None or float(pol.comm_alpha.grad.abs().max()) == 0.0)
        self.assertTrue(pol.comm_mem_decay.grad is None or float(pol.comm_mem_decay.grad.abs().max()) == 0.0)
        self.assertTrue(pol.comm_mem_gate.weight.grad is None or float(pol.comm_mem_gate.weight.grad.abs().max()) == 0.0)

        # (4) Zero-shot 4v8 -> 8v16 compatibility with use_comm_memory=True.
        cfg8 = load_config('MATE-8v16-9-mobile-rand.yaml', max_episode_steps=4)
        env8 = TorchMultiCamera(cfg8, num_envs=1, device='cpu', seed=53, hide_obs_progress=True)
        pol8 = CommunicationPolicy(
            env8.observation_dim,
            hidden_dim=16,
            gat_dim=16,
            action_dim=25,
            entity_layout=(env8.num_cameras, env8.env.num_targets, env8.env.num_obstacles),
            use_edge_geo=True,
            fusion_mode='rezero',
            use_comm_memory=True,
        )
        pol8.load_state_dict(pol.state_dict())
        pol8.eval()
        with torch.no_grad():
            o8 = pol8(env8.reset(), deterministic=True)
        self.assertTrue(torch.isfinite(o8.logits).all())
        self.assertEqual(tuple(o8.next_hidden.shape), (1, env8.num_cameras, 2 * 16 + 1))

        # (5) PPOTrainer.train_iteration(4) logs finite comm_mem_gamma_mean & comm_alpha_abs_mean.
        pol.train()
        pol.scheduler.force_zero_graph = False
        pol.scheduler.freeze_full_graph = True
        trainer = PPOTrainer(pol, env, learning_rate=1e-3, ppo_epochs=1, num_minibatches=1)
        stats = trainer.train_iteration(4)
        self.assertIn('comm_mem_gamma_mean', stats)
        self.assertIn('comm_alpha_abs_mean', stats)
        self.assertTrue(torch.isfinite(torch.tensor(stats['comm_mem_gamma_mean'])))
        self.assertTrue(torch.isfinite(torch.tensor(stats['comm_alpha_abs_mean'])))
        self.assertAlmostEqual(stats['comm_mem_gamma_mean'], float(torch.sigmoid(torch.tensor(2.2))), places=2)

    def test_v61_soft_rms_and_pulse_mem_first_order_neighbor_grads(self) -> None:
        from mate.algorithms.model import SoftRMSNorm

        torch.manual_seed(113)
        config = load_config('MATE-4v8-9-mobile-hard.yaml', max_episode_steps=16)
        env = TorchMultiCamera(config, num_envs=2, device='cpu', seed=61, hide_obs_progress=True)
        layout = (env.num_cameras, env.env.num_targets, env.env.num_obstacles)
        hdim = 16
        pol = CommunicationPolicy(
            env.observation_dim,
            hidden_dim=hdim,
            gat_dim=16,
            action_dim=25,
            entity_layout=layout,
            use_edge_geo=True,
            fusion_mode='rezero',
            use_comm_memory=True,
            comm_x_norm_mode='soft_rms',
        )
        pol_ln = CommunicationPolicy(
            env.observation_dim,
            hidden_dim=hdim,
            gat_dim=16,
            action_dim=25,
            entity_layout=layout,
            use_edge_geo=True,
            fusion_mode='rezero',
            use_comm_memory=True,
            comm_x_norm_mode='layernorm',
        )
        # Checkpoint auto-detect contract.
        self.assertNotIn('comm_x_norm.weight', pol.state_dict())
        self.assertIn('comm_x_norm.weight', pol_ln.state_dict())

        # SoftRMSNorm(c=1.0): unit slope at 0, bounded RMS <= 1.0 for large inputs.
        norm = SoftRMSNorm(c=1.0)
        x_zero = torch.zeros(2, hdim, requires_grad=True)
        y_zero = norm(x_zero)
        y_zero.sum().backward()
        self.assertTrue(torch.allclose(x_zero.grad, torch.ones_like(x_zero)))
        x_big = torch.randn(8, hdim) * 100.0
        y_big_rms = norm(x_big).pow(2).mean(dim=-1).sqrt()
        self.assertTrue((y_big_rms <= 1.0 + 1e-6).all())

        # At 0_edges with non-zero init_mem & init_has_mem=1.0, grads w.r.t. g_ij must be
        # neighbor-specific (distinct), finite, and bounded (no 1/sqrt(eps) explosion).
        pol.eval()
        obs = env.reset()
        with torch.no_grad():
            enc = pol.observation_encoder(obs)
            _, nh = pol.gru(enc.reshape(1, 2 * 4, hdim), torch.zeros(1, 2 * 4, hdim))
            h = nh.view(2, 4, hdim)
            pos = pol._extract_agent_positions(obs)
            geo = pol._compute_edge_geometry(pos, 2, 4, h.device, h.dtype)
        init_mem = torch.randn(2, 4, hdim) * 0.5
        init_hm = torch.ones(2, 4, 1)
        w_tgt = torch.randn(2, 4, hdim)
        g = torch.zeros(2, 4, 4, requires_grad=True)
        m = pol.message_aggregator(h, g, edge_geo=geo)
        has_msg = g.sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
        wg = torch.sigmoid(pol.comm_mem_gate(torch.cat((h, m), dim=-1)))
        u_dec = has_msg.detach() * wg
        gamma = torch.sigmoid(pol.comm_mem_decay).view(1, 1, hdim)
        nmem = (1.0 - u_dec) * gamma * init_mem + wg * m
        nhm = (1.0 - has_msg) * init_hm + has_msg
        z = pol._fuse_decision_features(h, nmem, graph=g, has_msg_override=nhm)
        (z[:, 0] * w_tgt[:, 0]).sum().backward()
        g0 = g.grad[0, 0, 1:]
        self.assertTrue(torch.isfinite(g0).all())
        self.assertLess(float(g0.abs().max()), 50.0)
        self.assertGreater(float(g0.max() - g0.min()), 1e-4)

        # Verify sequence path matches single-step gradients with v6.1 fixes.
        steps, batch, agents = 5, 2, 4
        obs_seq = torch.randn(steps, batch, agents, env.observation_dim)
        act_seq = torch.randint(0, 25, (steps, batch, agents, 2))
        noise_seq = torch.randn(steps, batch, agents * (agents - 1), 2)
        dones = torch.zeros(steps, batch, dtype=torch.bool)
        dones[2, 0] = True
        init_state = torch.cat((h * 0.2, init_mem, init_hm), dim=-1)
        pol.train()
        pol.zero_grad()
        so = pol.evaluate_actions_sequence(obs_seq, act_seq, init_state, dones=dones, gumbel_noise=noise_seq)
        (so.log_prob.sum() + 0.5 * so.message.pow(2).sum()).backward()
        g_seq = pol.comm_mem_gate.weight.grad.detach().clone()
        pol.zero_grad()
        hs = init_state
        pd = torch.zeros(batch, dtype=torch.bool)
        lps, ms = [], []
        for t in range(steps):
            o = pol.evaluate_actions(obs_seq[t], act_seq[t], hs, reset_mask=pd, gumbel_noise=noise_seq[t])
            lps.append(o.log_prob)
            ms.append(o.message)
            hs = o.next_hidden
            pd = dones[t]
        (torch.stack(lps).sum() + 0.5 * torch.stack(ms).pow(2).sum()).backward()
        self.assertTrue(torch.allclose(g_seq, pol.comm_mem_gate.weight.grad, atol=1e-4, rtol=1e-3))

        # Non-zero Euler sum on 3_edges_open for SoftRMSNorm(c=1.0).
        xs = torch.randn(4, hdim, requires_grad=True)
        ys = norm(xs)
        out_grad = torch.randn_like(ys)
        euler = (out_grad * ys).sum()
        ys.backward(out_grad)
        self.assertGreater(float((xs.grad * xs).sum().abs()), 1e-2)
        self.assertTrue(torch.isfinite(euler))

    def test_scheduler_adamw_preserves_weights_under_tiny_grads(self) -> None:
        torch.manual_seed(117)
        config = load_config('MATE-4v8-9-mobile-hard.yaml', max_episode_steps=8)
        env = TorchMultiCamera(config, num_envs=2, device='cpu', seed=67, hide_obs_progress=True)
        layout = (env.num_cameras, env.env.num_targets, env.env.num_obstacles)
        pol = CommunicationPolicy(
            env.observation_dim,
            hidden_dim=16,
            gat_dim=16,
            action_dim=25,
            entity_layout=layout,
            use_edge_geo=True,
            fusion_mode='rezero',
            use_comm_memory=True,
            comm_x_norm_mode='soft_rms',
        )
        trainer = PPOTrainer(
            pol,
            env,
            learning_rate=7e-4,
            scheduler_lr=2e-4,
            scheduler_weight_decay=1e-4,
            ppo_epochs=1,
            num_minibatches=1,
        )
        self.assertIsInstance(trainer.optimizer, torch.optim.AdamW)
        self.assertIsInstance(trainer.critic_optimizer, torch.optim.AdamW)
        self.assertEqual(len(trainer.optimizer.param_groups), 2)
        self.assertEqual(trainer.optimizer.param_groups[0]['weight_decay'], 0.0)
        self.assertEqual(trainer.optimizer.param_groups[1]['weight_decay'], 1e-4)
        self.assertEqual(trainer.critic_optimizer.param_groups[0]['weight_decay'], 0.0)

        w0_init = float(pol.scheduler.edge_mlp[0].weight.detach().norm())
        w2_init = float(pol.scheduler.edge_mlp[2].weight.detach().norm())
        for _ in range(300):
            trainer.optimizer.zero_grad(set_to_none=True)
            for p in pol.scheduler.parameters():
                p.grad = torch.full_like(p, 1e-7)
            trainer.optimizer.step()
        w0_after = float(pol.scheduler.edge_mlp[0].weight.detach().norm())
        w2_after = float(pol.scheduler.edge_mlp[2].weight.detach().norm())
        self.assertGreater(w0_after, 0.99 * w0_init)
        self.assertGreater(w2_after, 0.99 * w2_init)

    def test_v62_attn_mass_decay_and_scheduler_open_bias(self) -> None:
        from mate.algorithms.model import MaskedSelfAttention

        torch.manual_seed(127)
        config = load_config('MATE-4v8-9-mobile-hard.yaml', max_episode_steps=16)
        env = TorchMultiCamera(config, num_envs=2, device='cpu', seed=73, hide_obs_progress=True)
        layout = (env.num_cameras, env.env.num_targets, env.env.num_obstacles)
        batch, agents, hdim = 2, env.num_cameras, 16

        # (a) MaskedSelfAttention return_attn_mass on zero, full, single-edge, and mean agg.
        attn = MaskedSelfAttention(hdim, num_heads=4, aggregation='attention', edge_dim=5)
        h = torch.randn(batch, agents, hdim)
        geo = torch.randn(batch, agents, agents, 5)
        eye = torch.eye(agents, dtype=torch.bool).unsqueeze(0).expand(batch, -1, -1)
        g_zero = torch.zeros(batch, agents, agents)
        g_full = (~eye).to(h.dtype)
        g_one = torch.zeros(batch, agents, agents)
        g_one[:, 0, 1] = 1.0
        g_one[:, 1, 2] = 1.0

        out_plain = attn(h, g_one, edge_geo=geo)
        out_one, mass_one = attn(h, g_one, edge_geo=geo, return_attn_mass=True)
        self.assertTrue(torch.allclose(out_plain, out_one, atol=1e-6))
        self.assertEqual(tuple(mass_one.shape), (batch, agents, 1))
        self.assertGreater(float(mass_one[:, 0, 0].min()), 0.0)
        self.assertLess(float(mass_one[:, 0, 0].max()), 1.0)
        self.assertEqual(float(mass_one[:, 2:, 0].abs().max()), 0.0)

        _, mass_zero = attn(h, g_zero, edge_geo=geo, return_attn_mass=True)
        _, mass_full = attn(h, g_full, edge_geo=geo, return_attn_mass=True)
        self.assertEqual(float(mass_zero.abs().max()), 0.0)
        self.assertTrue(torch.allclose(mass_full, torch.ones_like(mass_full), atol=1e-6))

        # Exact manual 4-head average check for g_one.
        with torch.no_grad():
            q = attn.query(h).view(batch, agents, 4, hdim // 4).transpose(1, 2)
            k = attn.key(h).view(batch, agents, 4, hdim // 4).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-1, -2))
            mg = geo * g_one.unsqueeze(-1)
            ek = attn.edge_key(mg).view(batch, agents, agents, 4, hdim // 4).permute(0, 3, 1, 2, 4)
            scores = (scores + (q.unsqueeze(3) * ek).sum(dim=-1)) / ((hdim // 4) ** 0.5)
            scores = scores.masked_fill(eye.unsqueeze(1), float('-inf'))
            ref_mass = (torch.softmax(scores, dim=-1) * g_one.unsqueeze(1)).sum(dim=-1).mean(dim=1).unsqueeze(-1)
        self.assertTrue(torch.allclose(mass_one, ref_mass, atol=1e-6))

        # Mean aggregation returns exact k / (N - 1).
        mean_agg = MaskedSelfAttention(hdim, num_heads=4, aggregation='mean', edge_dim=0)
        g_k = torch.zeros(batch, agents, agents)
        g_k[:, 0, 1] = 1.0
        g_k[:, 1, 0] = 1.0
        g_k[:, 1, 2] = 1.0
        _, mass_mean = mean_agg(h, g_k, return_attn_mass=True)
        expected_mean = torch.zeros(batch, agents, 1)
        expected_mean[:, 0, 0] = 1.0 / (agents - 1)
        expected_mean[:, 1, 0] = 2.0 / (agents - 1)
        self.assertTrue(torch.allclose(mass_mean, expected_mean, atol=1e-6))

        # (b) Partial 1-edge memory decay matches (1 - attn_mass * wg) * gamma * init_mem,
        # and full-graph forward/backward matches has_msg.detach() * wg.
        pol = CommunicationPolicy(
            env.observation_dim,
            hidden_dim=hdim,
            gat_dim=16,
            action_dim=25,
            entity_layout=layout,
            use_edge_geo=True,
            fusion_mode='rezero',
            use_comm_memory=True,
            comm_x_norm_mode='soft_rms',
            scheduler_init_open_bias=0.8,
        )
        pol.eval()
        obs = env.reset()
        init_mem = torch.randn(batch, agents, hdim) * 0.5
        init_hm = torch.ones(batch, agents, 1)
        with torch.no_grad():
            enc = pol.observation_encoder(obs)
            _, nh = pol.gru(enc.reshape(1, batch * agents, hdim), torch.zeros(1, batch * agents, hdim))
            nh = nh.view(batch, agents, hdim)
            pos = pol._extract_agent_positions(obs)
            egeo = pol._compute_edge_geometry(pos, batch, agents, nh.device, nh.dtype)
            m_one, am_one = pol.message_aggregator(nh, g_one, edge_geo=egeo, return_attn_mass=True)
            wg = torch.sigmoid(pol.comm_mem_gate(torch.cat((nh, m_one), dim=-1)))
            gamma = torch.sigmoid(pol.comm_mem_decay).view(1, 1, hdim)
            expected_mem = (1.0 - am_one * wg) * gamma * init_mem + wg * m_one
            # Agent 0 keeps strictly more init_mem than full-decay has_msg=1.0.
            full_decay_mem = (1.0 - wg) * gamma * init_mem + wg * m_one
            self.assertGreater(
                float((expected_mem[:, 0] - wg[:, 0] * m_one[:, 0]).norm()),
                float((full_decay_mem[:, 0] - wg[:, 0] * m_one[:, 0]).norm()),
            )
            # On full graph, attn_mass == 1.0 -> exact match with has_msg=1.0.
            m_full, am_full = pol.message_aggregator(nh, g_full, edge_geo=egeo, return_attn_mass=True)
            self.assertTrue(torch.allclose(am_full, torch.ones_like(am_full), atol=1e-6))

        # Full-graph backward parity: evaluate_actions_sequence vs legacy has_msg.detach() * wg.
        steps = 4
        obs_seq = torch.randn(steps, batch, agents, env.observation_dim)
        act_seq = torch.randint(0, 25, (steps, batch, agents, 2))
        noise_seq = torch.randn(steps, batch, agents * (agents - 1), 2)
        dones = torch.zeros(steps, batch, dtype=torch.bool)
        dones[2, 0] = True
        init_state = torch.cat((nh * 0.2, init_mem, init_hm), dim=-1)
        pol.train()
        pol.scheduler.freeze_full_graph = True
        pol.zero_grad()
        so_full = pol.evaluate_actions_sequence(obs_seq, act_seq, init_state, dones=dones, gumbel_noise=noise_seq)
        so_full.log_prob.sum().backward()
        ref_gate_grad = pol.comm_mem_gate.weight.grad.detach().clone()
        ref_decay_grad = pol.comm_mem_decay.grad.detach().clone()
        # Compare against manual step-by-step using has_msg.detach() * wg on full graph.
        pol.zero_grad()
        gamma_grad = torch.sigmoid(pol.comm_mem_decay).view(1, 1, hdim)
        hs_h, hs_m, hs_hm = pol._unpack_state(init_state)
        lps = []
        for t in range(steps):
            if t > 0 and dones[t - 1].any():
                keep = (~dones[t - 1]).to(hs_h.dtype).view(batch, 1, 1)
                hs_h, hs_m, hs_hm = hs_h * keep, hs_m * keep, hs_hm * keep
            enc_t = pol.observation_encoder(obs_seq[t])
            _, nh_t = pol.gru(enc_t.reshape(1, batch * agents, hdim), hs_h.reshape(1, batch * agents, hdim).contiguous())
            nh_t = nh_t.view(batch, agents, hdim)
            pos_t = pol._extract_agent_positions(obs_seq[t])
            geo_t = pol._compute_edge_geometry(pos_t, batch, agents, nh_t.device, nh_t.dtype)
            m_t = pol.message_aggregator(nh_t, g_full, edge_geo=geo_t)
            has_t = g_full.sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
            wg_t = torch.sigmoid(pol.comm_mem_gate(torch.cat((nh_t, m_t), dim=-1)))
            nm_t = (1.0 - has_t.detach() * wg_t) * gamma_grad * hs_m + wg_t * m_t
            nhm_t = (1.0 - has_t) * hs_hm + has_t
            z_t = pol._fuse_decision_features(nh_t, nm_t, graph=g_full, has_msg_override=nhm_t)
            logits_t = torch.stack((pol.policy_head(z_t), pol.movement_head(z_t)), dim=-2)
            _, lp_t, *_ = pol._decode_distributions(logits_t, g_full, actions=act_seq[t], factorized_levels=pol.action_levels)
            lps.append(lp_t)
            hs_h, hs_m, hs_hm = nh_t, nm_t, nhm_t
        torch.stack(lps).sum().backward()
        self.assertTrue(torch.allclose(so_full.log_prob, torch.stack(lps), atol=1e-5, rtol=1e-4))
        self.assertTrue(torch.allclose(ref_gate_grad, pol.comm_mem_gate.weight.grad, atol=1e-5, rtol=1e-4))
        self.assertTrue(torch.allclose(ref_decay_grad, pol.comm_mem_decay.grad, atol=1e-5, rtol=1e-4))

        # (c) Step-by-step vs evaluate_actions_sequence parity with learned partial graphs & mid-rollout dones.
        pol.scheduler.freeze_full_graph = False
        pol.scheduler.force_zero_graph = False
        pol.zero_grad()
        so = pol.evaluate_actions_sequence(obs_seq, act_seq, init_state, dones=dones, gumbel_noise=noise_seq)
        (so.log_prob.sum() + 0.5 * so.message.pow(2).sum()).backward()
        g_seq_gate = pol.comm_mem_gate.weight.grad.detach().clone()
        g_seq_sched = pol.scheduler.edge_mlp[0].weight.grad.detach().clone()
        pol.zero_grad()
        hs = init_state
        pd = torch.zeros(batch, dtype=torch.bool)
        lps_p, ms_p = [], []
        for t in range(steps):
            o = pol.evaluate_actions(obs_seq[t], act_seq[t], hs, reset_mask=pd, gumbel_noise=noise_seq[t])
            lps_p.append(o.log_prob)
            ms_p.append(o.message)
            hs = o.next_hidden
            pd = dones[t]
        (torch.stack(lps_p).sum() + 0.5 * torch.stack(ms_p).pow(2).sum()).backward()
        self.assertTrue(torch.allclose(so.log_prob, torch.stack(lps_p), atol=1e-5, rtol=1e-4))
        self.assertTrue(torch.allclose(so.message, torch.stack(ms_p), atol=1e-5, rtol=1e-4))
        self.assertTrue(torch.allclose(g_seq_gate, pol.comm_mem_gate.weight.grad, atol=1e-4, rtol=1e-3))
        self.assertTrue(torch.allclose(g_seq_sched, pol.scheduler.edge_mlp[0].weight.grad, atol=1e-4, rtol=1e-3))

        # (d) GraphScheduler init_open_bias=0.8 yields [0.0, 0.8] bias, p0 ~ 0.69, and stays exact during freeze.
        sched = GraphScheduler(node_features=16, hidden_features=32, init_open_bias=0.8)
        expected_bias = torch.tensor([0.0, 0.8])
        self.assertTrue(torch.allclose(sched.edge_mlp[-1].bias, expected_bias, atol=1e-6))
        with torch.no_grad():
            _, _, p_mean = sched(torch.randn(8, agents, 16), deterministic=False)
        p0 = float(p_mean.mean())
        self.assertGreater(p0, 0.60)
        self.assertLess(p0, 0.78)

        pol_bias = CommunicationPolicy(
            env.observation_dim,
            hidden_dim=hdim,
            gat_dim=16,
            action_dim=25,
            entity_layout=layout,
            use_edge_geo=True,
            fusion_mode='rezero',
            use_comm_memory=True,
            comm_x_norm_mode='soft_rms',
            scheduler_init_open_bias=0.8,
        )
        pol_bias.scheduler.freeze_full_graph = True
        trainer = PPOTrainer(
            pol_bias,
            env,
            learning_rate=7e-4,
            scheduler_lr=2e-4,
            scheduler_weight_decay=1e-4,
            ppo_epochs=1,
            num_minibatches=1,
        )
        trainer.train_iteration(4)
        self.assertTrue(
            torch.allclose(pol_bias.scheduler.edge_mlp[-1].bias, expected_bias, atol=1e-6)
        )

        # (e) force_zero_graph keeps exact zero memory/message and zero gradient leakage.
        pol.train()
        pol.zero_grad()
        pol.scheduler.freeze_full_graph = False
        pol.scheduler.force_zero_graph = True
        oz = pol.evaluate_actions_sequence(
            obs_seq[:3], act_seq[:3], pol.initial_hidden(batch, agents), dones=dones[:3], gumbel_noise=noise_seq[:3]
        )
        self.assertEqual(float(oz.message.abs().max()), 0.0)
        _, mem_z, hm_z = pol._unpack_state(oz.next_hidden)
        self.assertEqual(float(mem_z.abs().max()), 0.0)
        self.assertEqual(float(hm_z.abs().max()), 0.0)
        oz.log_prob.sum().backward()
        self.assertTrue(pol.comm_alpha.grad is None or float(pol.comm_alpha.grad.abs().max()) == 0.0)
        self.assertTrue(pol.comm_mem_decay.grad is None or float(pol.comm_mem_decay.grad.abs().max()) == 0.0)
        self.assertTrue(pol.comm_mem_gate.weight.grad is None or float(pol.comm_mem_gate.weight.grad.abs().max()) == 0.0)

    def test_v63_graph_grad_modes_st_epoch0_and_discrete_ppo(self) -> None:
        torch.manual_seed(131)
        config = load_config('MATE-4v8-9-mobile-hard.yaml', max_episode_steps=16)
        env = TorchMultiCamera(config, num_envs=2, device='cpu', seed=79, hide_obs_progress=True)
        layout = (env.num_cameras, env.env.num_targets, env.env.num_obstacles)
        batch, agents, hdim = 2, env.num_cameras, 16
        num_edges = agents * (agents - 1)

        # (a) GraphScheduler fixed_graph, st_grad gating, and Categorical log_prob/entropy parity.
        sched = GraphScheduler(node_features=16, hidden_features=32, edge_dim=5, init_open_bias=0.8)
        gf = torch.randn(batch, agents, 16, requires_grad=True)
        geo = torch.randn(batch, agents, agents, 5)
        eye = torch.eye(agents, dtype=torch.bool)
        fixed_g = (torch.rand(batch, agents, agents) > 0.5).float().masked_fill(eye.unsqueeze(0), 0.0)
        noise = sched._sample_gumbel(torch.Size((batch, num_edges, 2)), gf)

        g_st, _, _, lp_st, ent_st = sched(
            gf, gumbel_noise=noise, edge_geo=geo, fixed_graph=fixed_g, st_grad=True, return_edge_dist=True
        )
        self.assertTrue(torch.equal(g_st, fixed_g))
        ri, ci, _, _ = sched._off_diagonal_indices(agents, gf.device)
        ef = torch.cat((gf[:, ri], gf[:, ci], geo[:, ri, ci]), dim=-1)
        logits_ref = sched._clamp_logits(sched.edge_mlp(ef), sched.logit_clamp)
        cat_ref = torch.distributions.Categorical(logits=logits_ref)
        edge_idx = (fixed_g[:, ri, ci] > 0.5).long()
        self.assertTrue(torch.allclose(lp_st, cat_ref.log_prob(edge_idx), atol=1e-6))
        self.assertTrue(torch.allclose(ent_st, cat_ref.entropy(), atol=1e-6))

        # Perturb edge_mlp weights: fixed_graph must still lock forward graph exactly.
        with torch.no_grad():
            sched.edge_mlp[-1].bias.copy_(torch.tensor([5.0, -5.0]))
        g_locked, _, _, _, _ = sched(
            gf.detach(), edge_geo=geo, fixed_graph=fixed_g, st_grad=False, return_edge_dist=True
        )
        self.assertTrue(torch.equal(g_locked, fixed_g))

        # st_grad=False cuts gradient from graph output to edge_mlp while st_grad=True keeps it.
        sched.zero_grad()
        g_on, *_ = sched(
            gf.detach(), gumbel_noise=noise, edge_geo=geo, fixed_graph=fixed_g, st_grad=True, return_edge_dist=True
        )
        (g_on * torch.randn_like(g_on)).sum().backward()
        self.assertGreater(float(sched.edge_mlp[0].weight.grad.abs().sum()), 0.0)
        sched.zero_grad()
        g_off, *_ = sched(
            gf.detach(), gumbel_noise=noise, edge_geo=geo, fixed_graph=fixed_g, st_grad=False, return_edge_dist=True
        )
        self.assertFalse(g_off.requires_grad)

        # (b) Sequence path with detach_graph_input=True isolates log_prob_graph grads to scheduler+gat only.
        pol = CommunicationPolicy(
            env.observation_dim,
            hidden_dim=hdim,
            gat_dim=16,
            action_dim=25,
            entity_layout=layout,
            use_edge_geo=True,
            fusion_mode='rezero',
            use_comm_memory=True,
            comm_x_norm_mode='soft_rms',
            scheduler_init_open_bias=0.8,
        )
        steps = 4
        obs_seq = torch.randn(steps, batch, agents, env.observation_dim)
        act_seq = torch.randint(0, 25, (steps, batch, agents, 2))
        dones = torch.zeros(steps, batch, dtype=torch.bool)
        dones[2, 0] = True
        g_seq = (torch.rand(steps, batch, agents, agents) > 0.4).float().masked_fill(eye.view(1, 1, agents, agents), 0.0)

        pol.zero_grad(set_to_none=True)
        out_iso = pol.evaluate_actions_sequence(
            obs_seq, act_seq, pol.initial_hidden(batch, agents),
            dones=dones, fixed_graph=g_seq, graph_st_grad=False, detach_graph_input=True,
        )
        self.assertTrue(torch.equal(out_iso.graph, g_seq))
        out_iso.log_prob_graph.sum().backward()
        self.assertGreater(float(pol.scheduler.edge_mlp[0].weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(pol.gat.proj_value.weight.grad.abs().sum()), 0.0)
        self.assertIsNone(pol.gru.weight_ih_l0.grad)
        self.assertIsNone(pol.observation_encoder.self_mlp[1].weight.grad)

        pol.zero_grad(set_to_none=True)
        out_act = pol.evaluate_actions_sequence(
            obs_seq, act_seq, pol.initial_hidden(batch, agents),
            dones=dones, fixed_graph=g_seq, graph_st_grad=False, detach_graph_input=True,
        )
        out_act.log_prob_pan_zoom.sum().backward()
        self.assertIsNone(pol.scheduler.edge_mlp[0].weight.grad)

        # (c) st_epoch0 updates scheduler ONLY on epoch 0 (weights unchanged across epochs 1..2).
        pol_e0 = CommunicationPolicy(
            env.observation_dim,
            hidden_dim=hdim,
            gat_dim=16,
            action_dim=25,
            entity_layout=layout,
            use_edge_geo=True,
            fusion_mode='rezero',
            use_comm_memory=True,
            comm_x_norm_mode='soft_rms',
            scheduler_init_open_bias=0.8,
        )
        for n, p in pol_e0.named_parameters():
            if not (n.startswith('scheduler.') or n.startswith('policy_head.')):
                p.requires_grad_(False)
        trainer_e0 = PPOTrainer(
            pol_e0, env, learning_rate=0.0, scheduler_lr=5e-3, scheduler_weight_decay=0.0,
            graph_grad_mode='st_epoch0', ppo_epochs=3, num_minibatches=2,
        )
        snap_sched = []
        orig_step = trainer_e0.optimizer.step

        def spy_step(*args, **kwargs):
            res = orig_step(*args, **kwargs)
            snap_sched.append(pol_e0.scheduler.edge_mlp[0].weight.detach().clone())
            return res

        trainer_e0.optimizer.step = spy_step
        w_init = pol_e0.scheduler.edge_mlp[0].weight.detach().clone()
        stats_e0 = trainer_e0.train_iteration(8)
        self.assertTrue(all(torch.isfinite(torch.tensor(float(v))) for v in stats_e0.values()))
        self.assertEqual(len(snap_sched), 6)  # 3 epochs x 2 minibatches
        self.assertGreater(float((snap_sched[1] - w_init).abs().max()), 0.0)
        for later in snap_sched[2:]:
            self.assertTrue(torch.equal(later, snap_sched[1]))

        # (d) ppo mode logs finite graph metrics, updates scheduler+gat, and stays idle when frozen/zero.
        pol_ppo = CommunicationPolicy(
            env.observation_dim,
            hidden_dim=hdim,
            gat_dim=16,
            action_dim=25,
            entity_layout=layout,
            use_edge_geo=True,
            fusion_mode='rezero',
            use_comm_memory=True,
            comm_x_norm_mode='soft_rms',
            scheduler_init_open_bias=0.8,
        )
        trainer_ppo = PPOTrainer(
            pol_ppo, env, learning_rate=1e-3, scheduler_lr=5e-3, scheduler_weight_decay=0.0,
            graph_grad_mode='ppo', ppo_epochs=3, num_minibatches=2,
        )
        s0_w = pol_ppo.scheduler.edge_mlp[0].weight.detach().clone()
        g0_w = pol_ppo.gat.proj_value.weight.detach().clone()
        stats_ppo = trainer_ppo.train_iteration(8)
        for k in ('policy_loss_graph', 'approx_kl_graph', 'clip_fraction_graph', 'entropy_graph'):
            self.assertIn(k, stats_ppo)
            self.assertTrue(torch.isfinite(torch.tensor(float(stats_ppo[k]))))
        self.assertGreater(float((pol_ppo.scheduler.edge_mlp[0].weight.detach() - s0_w).abs().max()), 0.0)
        self.assertGreater(float((pol_ppo.gat.proj_value.weight.detach() - g0_w).abs().max()), 0.0)
        self.assertGreater(float(stats_ppo['entropy_graph']), 0.0)

        for flag in ('freeze_full_graph', 'force_zero_graph'):
            pol_ppo.scheduler.freeze_full_graph = flag == 'freeze_full_graph'
            pol_ppo.scheduler.force_zero_graph = flag == 'force_zero_graph'
            s_before = pol_ppo.scheduler.edge_mlp[0].weight.detach().clone()
            st_off = trainer_ppo.train_iteration(4)
            self.assertEqual(st_off['policy_loss_graph'], 0.0)
            self.assertEqual(st_off['approx_kl_graph'], 0.0)
            self.assertTrue(torch.equal(pol_ppo.scheduler.edge_mlp[0].weight.detach(), s_before))

    def test_iso_density_8v16_hard_terrain_scaling_and_encoder_physics(self) -> None:
        torch.manual_seed(139)
        cfg = load_config('MATE-8v16-18-mobile-hard.yaml', max_episode_steps=8)
        self.assertEqual(cfg.terrain_size, 1400.0)
        self.assertEqual(cfg.terrain_width, 2800.0)
        self.assertEqual(cfg.num_cameras, 8)
        self.assertEqual(cfg.num_targets, 16)
        self.assertEqual(cfg.num_obstacles, 18)
        self.assertEqual(cfg.camera_max_sight_range, 450.0)
        self.assertEqual(cfg.camera_safety_sense_range, 180.0)

        env = TorchMultiCamera(cfg, num_envs=8, device='cpu', seed=83, hide_obs_progress=True)
        obs = env.reset()
        state = env.state()
        self.assertTrue(torch.isfinite(obs).all())
        self.assertTrue(torch.isfinite(state).all())

        # Warehouses at (+-1325, +-1325) with fixed WAREHOUSE_RADIUS=75.0.
        wh = env.env.warehouses
        self.assertTrue(torch.allclose(wh.abs(), torch.full_like(wh, 1325.0)))
        # Spawns obey S8 boxes and zero obstacles fall back to radius=0.
        self.assertLessEqual(float(env.env.camera_location.abs().max()), 450.0 + 1e-4)
        self.assertLessEqual(float(env.env.target_location.abs().max()), 1100.0 + 1e-4)
        self.assertGreater(float(env.env.obstacle_radius.min()), 24.0)

        # Bounded coordinate slots remain inside [-1.05, 1.05] under ObservationPipeline/StatePipeline.
        self.assertLessEqual(float(obs[..., 13:15].abs().max()), 1.05)  # self camera x, y
        self.assertLessEqual(float(state[..., 13:15].abs().max()), 1.05)

        # Verify EntityCentricEncoder recovers exact physical dist/gap with terrain_size=1400.0.
        layout = (env.num_cameras, env.env.num_targets, env.env.num_obstacles)
        pol = CommunicationPolicy(
            env.observation_dim,
            hidden_dim=32,
            gat_dim=32,
            action_dim=25,
            entity_layout=layout,
            use_edge_geo=True,
            fusion_mode='rezero',
            use_comm_memory=True,
            comm_x_norm_mode='soft_rms',
            scheduler_init_open_bias=0.8,
            terrain_size=env.env.terrain_size,
        )
        # Force all teammates & targets visible in env 0 to verify physical unit recovery directly.
        env.env.camera_target_view_mask.fill_(True)
        env.env.camera_camera_view_mask.fill_(True)
        cam_raw_vis, _ = env.env._observe(None)
        obs_vis = env.observation_pipeline(cam_raw_vis)
        s0, s1, s2, s3, s4, s5 = pol.observation_encoder._slices
        flat_obs = obs_vis[0, :1]  # env 0, cam 0
        cam_priv = flat_obs[:, s1:s2]
        tgt_raw = flat_obs[:, s2:s3].view(1, 16, -1)
        tgt_tok, t_dist_norm, _, _ = pol.observation_encoder._build_target_tokens(
            tgt_raw[..., :-1], cam_priv, terrain_size=1400.0
        )
        ref_dist = torch.cdist(env.env.camera_location[0, :1], env.env.target_location[0]).squeeze(0)
        self.assertTrue(torch.allclose(t_dist_norm[0] * 650.0, ref_dist.clamp_max(3.0 * 650.0), atol=1e-2))
        self.assertTrue(torch.isfinite(tgt_tok).all())

        # Collision gap recovery for teammate 1 from camera 0.
        cam_pub = flat_obs[:, s4:s5].view(1, 8, -1)
        cam_r_phys = (cam_priv[:, 2:3] + 1.0) * (0.5 * 1400.0)
        _, tm_gap = pol.observation_encoder._build_collision_tokens(
            cam_pub[..., :3], cam_r_phys, 1.0, terrain_size=1400.0
        )
        ref_tm_gap = (
            torch.linalg.vector_norm(
                env.env.camera_location[0, 1] - env.env.camera_location[0, 0]
            )
            - 2.0 * cfg.camera_radius
        )
        self.assertAlmostEqual(float(tm_gap[0, 1]), float(ref_tm_gap), places=2)

        # End-to-end 8v16 Discrete-Graph PPO iteration (graph=(8,8), 56 edges).
        env_small = TorchMultiCamera(cfg, num_envs=2, device='cpu', seed=89, hide_obs_progress=True)
        pol.eval()
        with torch.no_grad():
            o = pol(env_small.reset(), deterministic=False)
        self.assertEqual(tuple(o.graph.shape), (2, 8, 8))
        self.assertEqual(tuple(o.log_prob_graph.shape), (2, 56))
        trainer = PPOTrainer(
            pol,
            env_small,
            learning_rate=7e-4,
            scheduler_lr=2e-4,
            graph_grad_mode='ppo',
            ppo_epochs=2,
            num_minibatches=2,
        )
        stats = trainer.train_iteration(4)
        for k, v in stats.items():
            self.assertTrue(torch.isfinite(torch.tensor(float(v))), f'Non-finite {k}={v}')


if __name__ == '__main__':
    unittest.main()