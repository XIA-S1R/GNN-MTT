from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

__all__ = [
    'CommunicationPolicy',
    'PolicyOutput',
    'CentralizedCritic',
    'CriticOutput',
    'CriticHidden',
]


@dataclass
class PolicyOutput:
    action: torch.Tensor
    log_prob: torch.Tensor
    # Per-head log-probabilities: the two action heads are independent, and PPO has to
    # correct each of them with its own advantage, so the sum alone is not enough.
    log_prob_pan_zoom: torch.Tensor
    log_prob_movement: torch.Tensor
    entropy: torch.Tensor
    entropy_pan_zoom: torch.Tensor
    entropy_movement: torch.Tensor
    next_hidden: torch.Tensor
    graph: torch.Tensor
    graph_density: torch.Tensor
    message: torch.Tensor
    hidden: torch.Tensor
    graph_features: torch.Tensor
    gumbel_noise: torch.Tensor
    logits: torch.Tensor
    # E[density] under the sampling distribution, i.e. mean over edges of P(A_ij = 1).
    # Differentiable in the scheduler weights only; see GraphScheduler.forward.
    edge_prob_mean: torch.Tensor
    # Always ``None``: the actor is strictly decentralised at execution time and owns no
    # value head. Kept as an optional field so old call sites that read ``output.value``
    # keep working (and get ``None``) rather than crashing.
    value: Optional[torch.Tensor] = None


class FullGraphAttention(nn.Module):
    """Single-head GATv2 encoder over a complete graph, with a residual self-preservation path.

    GATv1 (``LeakyReLU(a_l^T W h_i + a_r^T W h_j)``) is additive inside the linear regime of
    LeakyReLU, so after ``softmax_j`` the receiver-only factor cancels and every agent receives
    the same global pool (measured inter-agent dispersion ~9e-4). That collapses the scheduler
    into a global all-on/all-off switch. GATv2 applies the nonlinearity *before* the attention
    vector, which keeps receiver-sender interaction, and the skip connection preserves each
    agent's own identity so ``GraphScheduler`` can score edges pairwise.
    """

    def __init__(self, in_features: int, out_features: int, negative_slope: float = 0.2):
        super().__init__()
        self.proj_left = nn.Linear(in_features, out_features, bias=False)
        self.proj_right = nn.Linear(in_features, out_features, bias=False)
        self.proj_value = nn.Linear(in_features, out_features, bias=False)
        self.skip = nn.Linear(in_features, out_features, bias=False)
        self.attention = nn.Parameter(torch.empty(out_features))
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.proj_left.weight)
        nn.init.xavier_uniform_(self.proj_right.weight)
        nn.init.xavier_uniform_(self.proj_value.weight)
        nn.init.xavier_uniform_(self.skip.weight)
        nn.init.xavier_uniform_(self.attention.view(1, -1))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        left = self.proj_left(hidden).unsqueeze(2)    # [B, A, 1, D]
        right = self.proj_right(hidden).unsqueeze(1)  # [B, 1, A, D]
        scores = (self.leaky_relu(left + right) * self.attention).sum(dim=-1)
        coefficients = torch.softmax(scores, dim=-1)
        aggregated = torch.matmul(coefficients, self.proj_value(hidden))
        return F.elu(aggregated) + self.skip(hidden)


class GraphScheduler(nn.Module):
    """Generate a directed hard off-diagonal graph (no self-loops)."""

    def __init__(
        self,
        node_features: int,
        hidden_features: int = 256,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.temperature = float(temperature)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * node_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, hidden_features // 2),
            nn.ReLU(),
            nn.Linear(hidden_features // 2, 2),
        )
        # Freeze switch: while True the scheduler short-circuits to the full off-diagonal graph
        # and never executes ``edge_mlp``. Skipping the forward pass (rather than overriding
        # its output) leaves ``edge_mlp`` with ``.grad is None`` for the whole frozen phase, so
        # Adam accumulates no momentum or second moment for it and the warm-up leaves no
        # residue to undo when the graph is unfrozen.
        self.freeze_full_graph = False
        # Soft saturation guard. Each of the two class logits is squashed into [-c, c], so the
        # class gap is bounded by 2c and p = sigmoid(delta) stays inside
        # [sigmoid(-2c), sigmoid(2c)] = [0.0025, 0.9975] at c = 3.0. This keeps the edge scorer
        # revisitable after unfreezing instead of locking onto one side for good.
        self.logit_clamp = 3.0

    @staticmethod
    def _sample_gumbel(shape: torch.Size, reference: torch.Tensor) -> torch.Tensor:
        uniform = torch.rand(shape, device=reference.device, dtype=reference.dtype)
        uniform = uniform.clamp_(min=torch.finfo(reference.dtype).eps, max=1.0 - torch.finfo(reference.dtype).eps)
        return -torch.log(-torch.log(uniform))

    def forward(
        self,
        graph_features: torch.Tensor,
        *,
        gumbel_noise: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, agents, features = graph_features.shape
        if self.freeze_full_graph:
            # Full off-diagonal graph, no self loop. The edge scorer is deliberately not
            # called, so no gradient can reach it during the frozen phase.
            off_diagonal = ~torch.eye(agents, device=graph_features.device, dtype=torch.bool)
            graph = off_diagonal.to(graph_features.dtype).unsqueeze(0).expand(batch, -1, -1)
            if gumbel_noise is None:
                # Same shape as a real call would produce, so RolloutBuffer needs no changes.
                gumbel_noise = graph_features.new_zeros(batch, max(agents * (agents - 1), 0), 2)
            edge_prob_mean = (
                graph_features.new_ones(batch) if agents > 1 else graph_features.new_zeros(batch)
            )
            return graph, gumbel_noise, edge_prob_mean
        receiver = graph_features.unsqueeze(2).expand(-1, -1, agents, -1)
        sender = graph_features.unsqueeze(1).expand(-1, agents, -1, -1)
        pair_features = torch.cat((receiver, sender), dim=-1)
        off_diagonal = ~torch.eye(agents, device=graph_features.device, dtype=torch.bool)
        edge_features = pair_features[:, off_diagonal]
        logits = self.edge_mlp(edge_features)
        if self.logit_clamp is not None:
            logits = self.logit_clamp * torch.tanh(logits / self.logit_clamp)

        # Expected off-diagonal density of the sampled graph, mean of P(A_ij = 1) over edges.
        #
        # ``soft`` below is a single *noisy* draw, ``softmax((l + g) / tau)``, whose value is
        # p = sigma(delta + g0 - g1). The sampling probability itself is P(A_ij = 1) =
        # sigma(delta), which is what ``softmax(l)`` evaluates exactly, with no noise and no
        # temperature. The budget constraint needs that expectation, so it is a separate,
        # noise-free pass rather than a re-use of ``soft``.
        #
        # The input is detached on purpose: a budget term must only move the edge scorer's
        # decision boundary, never the shared GRU/GAT representation, otherwise the cheapest
        # way to buy sparsity is to destroy the features that also feed the actor.
        expected_logits = self.edge_mlp(edge_features.detach())
        if self.logit_clamp is not None:
            expected_logits = self.logit_clamp * torch.tanh(expected_logits / self.logit_clamp)
        if agents > 1:
            edge_prob_mean = torch.softmax(expected_logits, dim=-1)[..., 1].mean(dim=-1)
        else:
            edge_prob_mean = graph_features.new_zeros(batch)

        if gumbel_noise is None:
            gumbel_noise = self._sample_gumbel(logits.shape, logits)
        else:
            if tuple(gumbel_noise.shape) != tuple(logits.shape):
                raise ValueError(
                    f'gumbel_noise must have shape {tuple(logits.shape)}, '
                    f'got {tuple(gumbel_noise.shape)}.'
                )
            gumbel_noise = gumbel_noise.to(device=logits.device, dtype=logits.dtype)

        if deterministic:
            sampled = F.one_hot(logits.argmax(dim=-1), num_classes=2).to(logits.dtype)
        else:
            soft = torch.softmax((logits + gumbel_noise) / self.temperature, dim=-1)
            hard = F.one_hot(soft.argmax(dim=-1), num_classes=2).to(soft.dtype)
            sampled = hard - soft.detach() + soft

        edge_ids = torch.arange(agents * agents, device=graph_features.device)[off_diagonal.reshape(-1)]
        graph = torch.zeros(
            batch, agents * agents, device=graph_features.device, dtype=graph_features.dtype
        ).scatter(1, edge_ids.unsqueeze(0).expand(batch, -1), sampled[..., 1])
        graph = graph.view(batch, agents, agents)
        # No self-loop is added: ``g_ii = 0`` means agent i never sends a message to itself, so
        # the aggregated message is purely information from the other agents (G2ANet Eq. 9).
        return graph, gumbel_noise, edge_prob_mean


class MaskedSelfAttention(nn.Module):
    """G2ANet Eq. (9): hard-masked attention over the communication graph, no renormalisation.

    ``attention = softmax_j(scores) * g_ij`` with the diagonal pushed to ``-inf`` before the
    softmax. Dividing by the gated normaliser is deliberately avoided:

    * ``gated / normalizer.clamp_min(1e-8)`` makes the gradient w.r.t. ``g_ij`` equal
      ``c_ij / 1e-8`` for an isolated agent, i.e. an 1e8 blow-up;
    * covering the division with ``torch.where`` instead kills that gradient, so a dropped edge
      could never be re-learned;
    * a second normalisation collapses a single-neighbour message to weight 1 and removes the
      query/key gradients entirely.

    With plain ``soft_weights * graph`` the message is exactly zero for an isolated agent, the
    weights sum to at most 1 for any neighbourhood size, and ``d m_i / d g_ij = c_ij v_j`` stays
    finite and non-zero for every topology.
    """

    def __init__(self, hidden_features: int, key_features: Optional[int] = None):
        super().__init__()
        key_features = hidden_features if key_features is None else key_features
        self.query = nn.Linear(hidden_features, key_features, bias=False)
        self.key = nn.Linear(hidden_features, key_features, bias=False)
        self.value = nn.Linear(hidden_features, hidden_features, bias=False)
        self.key_features = key_features

    def forward(self, hidden: torch.Tensor, graph: torch.Tensor) -> torch.Tensor:
        agents = hidden.size(1)
        if agents <= 1:
            return torch.zeros_like(hidden)
        query = self.query(hidden)
        key = self.key(hidden)
        value = self.value(hidden)
        scores = torch.matmul(query, key.transpose(-1, -2)) / self.key_features**0.5
        eye = torch.eye(agents, device=scores.device, dtype=torch.bool).unsqueeze(0)
        scores = scores.masked_fill(eye, float('-inf'))
        soft_weights = torch.softmax(scores, dim=-1)
        attention = soft_weights * graph
        return torch.matmul(attention, value)


class CommunicationPolicy(nn.Module):
    """Decentralised GRU-GAT-Gumbel communication actor policy."""

    def __init__(
        self,
        observation_dim: int,
        *,
        hidden_dim: int = 128,
        gat_dim: int = 256,
        action_dim: int = 25,
        key_dim: Optional[int] = None,
        gumbel_temperature: float = 1.0,
    ):
        super().__init__()
        if observation_dim <= 0 or hidden_dim <= 0 or gat_dim <= 0 or action_dim <= 0:
            raise ValueError('Model dimensions must be positive.')
        self.observation_dim = int(observation_dim)
        self.hidden_dim = int(hidden_dim)
        self.action_dim = int(action_dim)

        self.observation_encoder = nn.Linear(observation_dim, hidden_dim)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.gat = FullGraphAttention(hidden_dim, gat_dim)
        self.scheduler = GraphScheduler(gat_dim, temperature=gumbel_temperature)
        self.message_aggregator = MaskedSelfAttention(hidden_dim, key_dim)
        feature_dim = 2 * hidden_dim
        self.policy_head = nn.Linear(feature_dim, action_dim)
        self.movement_head = nn.Linear(feature_dim, action_dim)
        # No value heads: the actor is a pure decentralised policy. Everything the critic
        # needs lives in ``CentralizedCritic``, which shares zero parameters with this module,
        # so no value gradient can ever reach the encoder / graph scheduler.
        self.value_task_head = None
        self.value_cost_head = None

    def initial_hidden(self, batch_size: int, agents: int, *, device=None, dtype=None) -> torch.Tensor:
        parameter = next(self.parameters())
        return torch.zeros(
            batch_size,
            agents,
            self.hidden_dim,
            device=parameter.device if device is None else device,
            dtype=parameter.dtype if dtype is None else dtype,
        )

    @staticmethod
    def _reset_hidden(hidden: torch.Tensor, reset_mask: Optional[torch.Tensor]) -> torch.Tensor:
        if reset_mask is None:
            return hidden
        reset_mask = torch.as_tensor(reset_mask, device=hidden.device, dtype=torch.bool)
        if reset_mask.ndim == 2:
            reset_mask = reset_mask.any(dim=-1)
        if reset_mask.ndim != 1 or reset_mask.size(0) != hidden.size(0):
            raise ValueError('reset_mask must have shape [batch] or [batch, agents].')
        return hidden.masked_fill(reset_mask[:, None, None], 0.0)

    def _features(
        self,
        observation: torch.Tensor,
        hidden: Optional[torch.Tensor],
        reset_mask: Optional[torch.Tensor],
        *,
        gumbel_noise: Optional[torch.Tensor],
        deterministic_graph: bool,
    ):
        observation = torch.as_tensor(observation, device=next(self.parameters()).device)
        if observation.ndim != 3 or observation.size(-1) != self.observation_dim:
            raise ValueError(
                f'observation must have shape [batch, agents, {self.observation_dim}], '
                f'got {tuple(observation.shape)}.'
            )
        observation = observation.to(dtype=next(self.parameters()).dtype)
        batch, agents, _ = observation.shape
        if hidden is None:
            hidden = self.initial_hidden(batch, agents, device=observation.device, dtype=observation.dtype)
        if tuple(hidden.shape) != (batch, agents, self.hidden_dim):
            raise ValueError(
                f'hidden must have shape {(batch, agents, self.hidden_dim)}, got {tuple(hidden.shape)}.'
            )
        hidden = self._reset_hidden(hidden.to(observation), reset_mask)
        encoded = self.observation_encoder(observation)
        next_hidden = self.gru(encoded.reshape(batch * agents, -1), hidden.reshape(batch * agents, -1))
        next_hidden = next_hidden.view(batch, agents, self.hidden_dim)
        graph_features = self.gat(next_hidden)
        graph, gumbel_noise, edge_prob_mean = self.scheduler(
            graph_features, gumbel_noise=gumbel_noise, deterministic=deterministic_graph
        )
        message = self.message_aggregator(next_hidden, graph)
        # ``[h_i, x_i]``: the first half is the agent's own, topology-independent history, the
        # second half is pure teammate information. With no incoming edge ``x_i`` is exactly
        # zero, so the heads degrade to a single-agent decision instead of depending on a
        # message that does not exist, and lambda-driven sparsification cannot silently
        # rescale the agent's own state.
        joint_features = torch.cat((next_hidden, message), dim=-1)
        logits = torch.stack(
            (self.policy_head(joint_features), self.movement_head(joint_features)), dim=-2
        )
        value = None
        return (
            next_hidden,
            graph_features,
            graph,
            message,
            logits,
            value,
            gumbel_noise,
            edge_prob_mean,
        )

    @staticmethod
    def _decode_distributions(
        logits: torch.Tensor,
        graph: torch.Tensor,
        *,
        actions: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ):
        camera_distribution = torch.distributions.Categorical(logits=logits[..., 0, :])
        movement_distribution = torch.distributions.Categorical(logits=logits[..., 1, :])
        if actions is None:
            if deterministic:
                camera_action = logits[..., 0, :].argmax(dim=-1)
                movement_action = logits[..., 1, :].argmax(dim=-1)
            else:
                camera_action = camera_distribution.sample()
                movement_action = movement_distribution.sample()
            actions = torch.stack((camera_action, movement_action), dim=-1)
        else:
            actions = actions.to(device=logits.device, dtype=torch.int64)
            if actions.shape != logits.shape[:-1]:
                raise ValueError(
                    f'actions must have shape {tuple(logits.shape[:-1])}, '
                    f'got {tuple(actions.shape)}.'
                )
            camera_action, movement_action = actions.unbind(dim=-1)
        log_prob_pan_zoom = camera_distribution.log_prob(camera_action)
        log_prob_movement = movement_distribution.log_prob(movement_action)
        log_prob = log_prob_pan_zoom + log_prob_movement
        entropy_pan_zoom = camera_distribution.entropy()
        entropy_movement = movement_distribution.entropy()
        entropy = entropy_pan_zoom + entropy_movement
        agents = graph.size(-1)
        if agents > 1:
            off_diagonal = graph * (1.0 - torch.eye(agents, device=graph.device, dtype=graph.dtype))
            graph_density = off_diagonal.sum(dim=(-1, -2)) / (agents * (agents - 1))
        else:
            graph_density = torch.zeros(graph.size(0), device=graph.device, dtype=graph.dtype)
        return (
            actions,
            log_prob,
            log_prob_pan_zoom,
            log_prob_movement,
            entropy,
            entropy_pan_zoom,
            entropy_movement,
            graph_density,
        )

    def forward(
        self,
        observation: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
        *,
        reset_mask: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        gumbel_noise: Optional[torch.Tensor] = None,
    ) -> PolicyOutput:
        (
            next_hidden,
            graph_features,
            graph,
            message,
            logits,
            value,
            gumbel_noise,
            edge_prob_mean,
        ) = self._features(
            observation,
            hidden,
            reset_mask,
            gumbel_noise=gumbel_noise,
            deterministic_graph=deterministic,
        )
        (
            action,
            log_prob,
            log_prob_pan_zoom,
            log_prob_movement,
            entropy,
            entropy_pan_zoom,
            entropy_movement,
            graph_density,
        ) = self._decode_distributions(logits, graph, deterministic=deterministic)
        return PolicyOutput(
            action=action,
            log_prob=log_prob,
            log_prob_pan_zoom=log_prob_pan_zoom,
            log_prob_movement=log_prob_movement,
            entropy=entropy,
            entropy_pan_zoom=entropy_pan_zoom,
            entropy_movement=entropy_movement,
            value=value,
            next_hidden=next_hidden,
            graph=graph,
            graph_density=graph_density,
            message=message,
            hidden=next_hidden,
            graph_features=graph_features,
            gumbel_noise=gumbel_noise,
            logits=logits,
            edge_prob_mean=edge_prob_mean,
        )

    def evaluate_actions(
        self,
        observation: torch.Tensor,
        actions: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
        *,
        reset_mask: Optional[torch.Tensor] = None,
        gumbel_noise: Optional[torch.Tensor] = None,
    ) -> PolicyOutput:
        (
            next_hidden,
            graph_features,
            graph,
            message,
            logits,
            value,
            gumbel_noise,
            edge_prob_mean,
        ) = self._features(
            observation,
            hidden,
            reset_mask,
            gumbel_noise=gumbel_noise,
            deterministic_graph=False,
        )
        (
            actions,
            log_prob,
            log_prob_pan_zoom,
            log_prob_movement,
            entropy,
            entropy_pan_zoom,
            entropy_movement,
            graph_density,
        ) = self._decode_distributions(logits, graph, actions=actions)
        return PolicyOutput(
            action=actions,
            log_prob=log_prob,
            log_prob_pan_zoom=log_prob_pan_zoom,
            log_prob_movement=log_prob_movement,
            entropy=entropy,
            entropy_pan_zoom=entropy_pan_zoom,
            entropy_movement=entropy_movement,
            value=value,
            next_hidden=next_hidden,
            graph=graph,
            graph_density=graph_density,
            message=message,
            hidden=next_hidden,
            graph_features=graph_features,
            gumbel_noise=gumbel_noise,
            logits=logits,
            edge_prob_mean=edge_prob_mean,
        )

    def evaluate_actions_sequence(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        initial_hidden: Optional[torch.Tensor] = None,
        *,
        dones: Optional[torch.Tensor] = None,
        gumbel_noise: Optional[torch.Tensor] = None,
    ) -> PolicyOutput:
        """Evaluate a full ``(steps, batch, agents, ...)`` rollout in batched form.

        Only the GRU recurrence is sequential over time; ``observation_encoder`` runs once
        across all timesteps before the scan, and ``gat -> scheduler -> message_aggregator ->
        heads -> distributions`` runs once across ``steps * batch`` afterwards.
        """

        parameter = next(self.parameters())
        observations = torch.as_tensor(observations, device=parameter.device)
        if observations.ndim != 4 or observations.size(-1) != self.observation_dim:
            raise ValueError(
                f'observations must have shape [steps, batch, agents, {self.observation_dim}], '
                f'got {tuple(observations.shape)}.'
            )
        observations = observations.to(dtype=parameter.dtype)
        steps, batch, agents, _ = observations.shape

        if initial_hidden is None:
            hidden = self.initial_hidden(
                batch, agents, device=observations.device, dtype=observations.dtype
            )
        else:
            hidden = torch.as_tensor(initial_hidden, device=observations.device, dtype=observations.dtype)
            if tuple(hidden.shape) != (batch, agents, self.hidden_dim):
                raise ValueError(
                    f'initial_hidden must have shape {(batch, agents, self.hidden_dim)}, '
                    f'got {tuple(hidden.shape)}.'
                )

        keep_masks: Optional[torch.Tensor] = None
        if dones is not None and steps > 1:
            step_resets = torch.as_tensor(dones, device=observations.device, dtype=torch.bool)
            if step_resets.ndim == 3:
                step_resets = step_resets.any(dim=-1)
            if step_resets.shape != (steps, batch):
                raise ValueError(
                    f'dones must have shape {(steps, batch)} or {(steps, batch, agents)}, '
                    f'got {tuple(step_resets.shape)}.'
                )
            keep_masks = (~step_resets[:-1]).to(observations.dtype).unsqueeze(-1).unsqueeze(-1)

        encoded = self.observation_encoder(observations)
        encoded_steps = encoded.reshape(steps, batch * agents, self.hidden_dim)
        hidden_steps = []
        for timestep in range(steps):
            if timestep > 0 and keep_masks is not None:
                hidden = hidden * keep_masks[timestep - 1]
            hidden = self.gru(
                encoded_steps[timestep], hidden.reshape(batch * agents, self.hidden_dim)
            ).view(batch, agents, self.hidden_dim)
            hidden_steps.append(hidden)
        hidden_seq = torch.stack(hidden_steps, dim=0)

        flat_batch = steps * batch
        flat_hidden = hidden_seq.reshape(flat_batch, agents, self.hidden_dim)
        flat_noise = None
        if gumbel_noise is not None:
            gumbel_noise = torch.as_tensor(gumbel_noise, device=observations.device, dtype=observations.dtype)
            expected_noise_shape = (steps, batch, agents * (agents - 1), 2)
            if tuple(gumbel_noise.shape) != expected_noise_shape:
                raise ValueError(
                    f'gumbel_noise must have shape {expected_noise_shape}, '
                    f'got {tuple(gumbel_noise.shape)}.'
                )
            flat_noise = gumbel_noise.reshape(flat_batch, agents * (agents - 1), 2)

        graph_features = self.gat(flat_hidden)
        graph, flat_noise, edge_prob_mean = self.scheduler(
            graph_features, gumbel_noise=flat_noise, deterministic=False
        )
        message = self.message_aggregator(flat_hidden, graph)
        joint_features = torch.cat((flat_hidden, message), dim=-1)
        logits = torch.stack(
            (self.policy_head(joint_features), self.movement_head(joint_features)), dim=-2
        )
        value = None
        actions = torch.as_tensor(actions, device=logits.device, dtype=torch.int64)
        expected_action_shape = (steps, batch, agents, 2)
        if tuple(actions.shape) != expected_action_shape:
            raise ValueError(
                f'actions must have shape {expected_action_shape}, got {tuple(actions.shape)}.'
            )
        (
            flat_actions,
            log_prob,
            log_prob_pan_zoom,
            log_prob_movement,
            entropy,
            entropy_pan_zoom,
            entropy_movement,
            graph_density,
        ) = self._decode_distributions(
            logits, graph, actions=actions.reshape(flat_batch, agents, 2)
        )
        return PolicyOutput(
            action=flat_actions.view(steps, batch, agents, 2),
            log_prob=log_prob.view(steps, batch, agents),
            log_prob_pan_zoom=log_prob_pan_zoom.view(steps, batch, agents),
            log_prob_movement=log_prob_movement.view(steps, batch, agents),
            entropy=entropy.view(steps, batch, agents),
            entropy_pan_zoom=entropy_pan_zoom.view(steps, batch, agents),
            entropy_movement=entropy_movement.view(steps, batch, agents),
            value=value,
            next_hidden=hidden_seq,
            graph=graph.view(steps, batch, agents, agents),
            graph_density=graph_density.view(steps, batch),
            message=message.view(steps, batch, agents, self.hidden_dim),
            hidden=hidden_seq,
            graph_features=graph_features.view(steps, batch, agents, -1),
            gumbel_noise=flat_noise.view(steps, batch, agents * (agents - 1), 2),
            logits=logits.view(steps, batch, agents, 2, self.action_dim),
            edge_prob_mean=edge_prob_mean.view(steps, batch),
        )


@dataclass
class CriticHidden:
    """Two independent recurrent states: one for the team, one per agent."""

    task: torch.Tensor  # [batch, hidden]
    cost: torch.Tensor  # [batch, agents, hidden]


@dataclass
class CriticOutput:
    # ``[..., 0]`` is V_task (shared, broadcast over agents), ``[..., 1]`` is V_cost (per agent).
    value: torch.Tensor
    next_hidden: CriticHidden


class CentralizedCritic(nn.Module):
    """CTDE critic: global state for the task value, local observation for the safety cost.

    The two branches are deliberately asymmetric. The task return is a *team* quantity that
    depends on targets outside any single camera's field of view, so it needs ``state()``.
    The safety cost is per agent and depends only on that agent's own geometry, so feeding it
    the full state would just add input dimensions the branch has to ignore.

    This module shares no parameters with ``CommunicationPolicy``: the two are optimised by
    separate Adam instances, so a critic gradient spike cannot rescale the actor's step.
    """

    def __init__(
        self,
        state_dim: int,
        observation_dim: int,
        *,
        hidden_dim: int = 128,
    ):
        super().__init__()
        if state_dim <= 0 or observation_dim <= 0 or hidden_dim <= 0:
            raise ValueError('Critic dimensions must be positive.')
        self.state_dim = int(state_dim)
        self.observation_dim = int(observation_dim)
        self.hidden_dim = int(hidden_dim)

        # LayerNorm first: the state pipeline already maps bounded columns to [-1, 1], but
        # counts and goal bits pass through unscaled, and this keeps their magnitude in check.
        self.state_encoder = nn.Sequential(
            nn.LayerNorm(self.state_dim),
            nn.Linear(self.state_dim, self.hidden_dim),
            nn.ReLU(),
        )
        self.task_gru = nn.GRUCell(self.hidden_dim, self.hidden_dim)
        self.task_head = nn.Linear(self.hidden_dim, 1)

        self.observation_encoder = nn.Sequential(
            nn.LayerNorm(self.observation_dim),
            nn.Linear(self.observation_dim, self.hidden_dim),
            nn.ReLU(),
        )
        self.cost_gru = nn.GRUCell(self.hidden_dim, self.hidden_dim)
        self.cost_head = nn.Linear(self.hidden_dim, 1)

    def initial_hidden(
        self, batch_size: int, agents: int, *, device=None, dtype=None
    ) -> CriticHidden:
        parameter = next(self.parameters())
        device = parameter.device if device is None else device
        dtype = parameter.dtype if dtype is None else dtype
        return CriticHidden(
            task=torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype),
            cost=torch.zeros(batch_size, agents, self.hidden_dim, device=device, dtype=dtype),
        )

    @staticmethod
    def _reset(hidden: torch.Tensor, reset_mask: Optional[torch.Tensor], name: str) -> torch.Tensor:
        if reset_mask is None:
            return hidden
        reset_mask = torch.as_tensor(reset_mask, device=hidden.device, dtype=torch.bool)
        if reset_mask.ndim == 2:
            reset_mask = reset_mask.any(dim=-1)
        if reset_mask.ndim != 1 or reset_mask.size(0) != hidden.size(0):
            raise ValueError(f'reset_mask for {name} must have shape [batch] or [batch, agents].')
        return hidden.masked_fill(reset_mask.reshape(-1, *([1] * (hidden.dim() - 1))), 0.0)

    def forward(
        self,
        state: torch.Tensor,
        observation: torch.Tensor,
        hidden: Optional[CriticHidden] = None,
        *,
        reset_mask: Optional[torch.Tensor] = None,
    ) -> CriticOutput:
        parameter = next(self.parameters())
        state = torch.as_tensor(state, device=parameter.device, dtype=parameter.dtype)
        observation = torch.as_tensor(observation, device=parameter.device, dtype=parameter.dtype)
        if state.ndim != 2 or state.size(-1) != self.state_dim:
            raise ValueError(
                f'state must have shape [batch, {self.state_dim}], got {tuple(state.shape)}.'
            )
        if observation.ndim != 3 or observation.size(-1) != self.observation_dim:
            raise ValueError(
                f'observation must have shape [batch, agents, {self.observation_dim}], '
                f'got {tuple(observation.shape)}.'
            )
        batch, agents = observation.shape[:2]
        if state.size(0) != batch:
            raise ValueError('state and observation must agree on the batch dimension.')
        if hidden is None:
            hidden = self.initial_hidden(batch, agents, device=state.device, dtype=state.dtype)
        hidden = CriticHidden(
            task=self._reset(hidden.task.to(state), reset_mask, 'task'),
            cost=self._reset(hidden.cost.to(state), reset_mask, 'cost'),
        )

        task_hidden = self.task_gru(self.state_encoder(state), hidden.task)
        cost_input = self.observation_encoder(observation).reshape(batch * agents, self.hidden_dim)
        cost_hidden = self.cost_gru(
            cost_input, hidden.cost.reshape(batch * agents, self.hidden_dim)
        ).view(batch, agents, self.hidden_dim)

        task_value = self.task_head(task_hidden).unsqueeze(1).expand(-1, agents, -1)
        cost_value = self.cost_head(cost_hidden)
        return CriticOutput(
            value=torch.cat((task_value, cost_value), dim=-1),
            next_hidden=CriticHidden(task=task_hidden, cost=cost_hidden),
        )

    def evaluate_sequence(
        self,
        states: torch.Tensor,
        observations: torch.Tensor,
        initial_hidden: Optional[CriticHidden] = None,
        *,
        dones: Optional[torch.Tensor] = None,
    ) -> CriticOutput:
        """Batched critic pass over a whole rollout, one GRU step per timestep.

        ``_critic_values`` used to call ``forward`` once per timestep inside every PPO epoch,
        i.e. 3000 tiny kernel launches per iteration for a 600-step rollout. The encoders are
        time-invariant, so they are applied to the whole sequence at once and only the two
        GRUCells keep a Python loop.
        """

        parameter = next(self.parameters())
        states = torch.as_tensor(states, device=parameter.device, dtype=parameter.dtype)
        observations = torch.as_tensor(observations, device=parameter.device, dtype=parameter.dtype)
        if states.ndim != 3 or states.size(-1) != self.state_dim:
            raise ValueError(
                f'states must have shape [steps, batch, {self.state_dim}], '
                f'got {tuple(states.shape)}.'
            )
        if observations.ndim != 4 or observations.size(-1) != self.observation_dim:
            raise ValueError(
                f'observations must have shape [steps, batch, agents, {self.observation_dim}], '
                f'got {tuple(observations.shape)}.'
            )
        steps, batch, _ = states.shape
        agents = observations.size(2)
        if observations.shape[:2] != (steps, batch):
            raise ValueError('states and observations must agree on (steps, batch).')

        if initial_hidden is None:
            hidden = self.initial_hidden(batch, agents, device=states.device, dtype=states.dtype)
        else:
            hidden = initial_hidden
            if tuple(hidden.task.shape) != (batch, self.hidden_dim):
                raise ValueError(
                    f'initial task hidden must have shape {(batch, self.hidden_dim)}, '
                    f'got {tuple(hidden.task.shape)}.'
                )
            if tuple(hidden.cost.shape) != (batch, agents, self.hidden_dim):
                raise ValueError(
                    f'initial cost hidden must have shape {(batch, agents, self.hidden_dim)}, '
                    f'got {tuple(hidden.cost.shape)}.'
                )

        keep: Optional[torch.Tensor] = None
        if dones is not None and steps > 1:
            step_resets = torch.as_tensor(dones, device=states.device, dtype=torch.bool)
            if step_resets.ndim == 3:
                step_resets = step_resets.any(dim=-1)
            if step_resets.shape != (steps, batch):
                raise ValueError(
                    f'dones must have shape {(steps, batch)} or {(steps, batch, agents)}, '
                    f'got {tuple(step_resets.shape)}.'
                )
            # A reset zeroes the state *before* the GRU of the new episode sees its input.
            keep = (~step_resets[:-1]).to(states.dtype)

        encoded_states = self.state_encoder(states)
        encoded_observations = self.observation_encoder(observations)
        flat_obs = encoded_observations.reshape(steps, batch * agents, self.hidden_dim)

        task_hidden = hidden.task
        cost_hidden = hidden.cost
        task_steps: list = []
        cost_steps: list = []
        for timestep in range(steps):
            if timestep > 0 and keep is not None:
                gate = keep[timestep - 1].unsqueeze(-1)
                task_hidden = task_hidden * gate
                cost_hidden = cost_hidden * gate.unsqueeze(-1)
            task_hidden = self.task_gru(encoded_states[timestep], task_hidden)
            cost_hidden = self.cost_gru(
                flat_obs[timestep], cost_hidden.reshape(batch * agents, self.hidden_dim)
            ).view(batch, agents, self.hidden_dim)
            task_steps.append(task_hidden)
            cost_steps.append(cost_hidden)

        task_seq = torch.stack(task_steps, dim=0)
        cost_seq = torch.stack(cost_steps, dim=0)
        task_value = self.task_head(task_seq).unsqueeze(2).expand(-1, -1, agents, -1)
        cost_value = self.cost_head(cost_seq)
        return CriticOutput(
            value=torch.cat((task_value, cost_value), dim=-1),
            next_hidden=CriticHidden(task=task_seq, cost=cost_seq),
        )
