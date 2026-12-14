from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ['CommunicationPolicy', 'PolicyOutput']


@dataclass
class PolicyOutput:
    action: torch.Tensor
    log_prob: torch.Tensor
    entropy: torch.Tensor
    value: torch.Tensor
    next_hidden: torch.Tensor
    graph: torch.Tensor
    graph_density: torch.Tensor
    message: torch.Tensor
    hidden: torch.Tensor
    graph_features: torch.Tensor
    gumbel_noise: torch.Tensor
    logits: torch.Tensor
    entropy_pan_zoom: Optional[torch.Tensor] = None
    entropy_movement: Optional[torch.Tensor] = None


class FullGraphAttention(nn.Module):
    """Single-head GAT encoder over a complete graph with self-loops."""

    def __init__(self, in_features: int, out_features: int, negative_slope: float = 0.2):
        super().__init__()
        self.projection = nn.Linear(in_features, out_features, bias=False)
        self.attention = nn.Parameter(torch.empty(2 * out_features))
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.xavier_uniform_(self.attention.view(1, -1))

    def forward(
        self, hidden: torch.Tensor, adjacency: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        projected = self.projection(hidden)
        batch, agents, _ = projected.shape
        if adjacency is None:
            adjacency = torch.ones(
                batch, agents, agents, device=hidden.device, dtype=hidden.dtype
            )
        else:
            adjacency = torch.as_tensor(
                adjacency, device=hidden.device, dtype=hidden.dtype
            )
            if tuple(adjacency.shape) != (batch, agents, agents):
                raise ValueError(
                    f'adjacency must have shape {(batch, agents, agents)}, '
                    f'got {tuple(adjacency.shape)}.'
                )
        left = projected.unsqueeze(2).expand(-1, -1, projected.size(1), -1)
        right = projected.unsqueeze(1).expand(-1, projected.size(1), -1, -1)
        scores = self.leaky_relu(
            torch.cat((left, right), dim=-1).mul(self.attention).sum(dim=-1)
        )
        scores = scores * adjacency
        # For [batch, receiver, sender], normalize over sender like MAGIC's [N, N] dim=1.
        coefficients = torch.softmax(scores, dim=-1)
        coefficients = coefficients * adjacency
        aggregated = torch.matmul(coefficients, projected)
        return F.elu(aggregated)


class GraphScheduler(nn.Module):
    """Generate a directed hard graph with a fixed self-loop."""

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
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch, agents, features = graph_features.shape
        receiver = graph_features.unsqueeze(2).expand(-1, -1, agents, -1)
        sender = graph_features.unsqueeze(1).expand(-1, agents, -1, -1)
        pair_features = torch.cat((receiver, sender), dim=-1)
        off_diagonal = ~torch.eye(agents, device=graph_features.device, dtype=torch.bool)
        edge_features = pair_features[:, off_diagonal]
        logits = self.edge_mlp(edge_features)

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
        diagonal = torch.eye(agents, device=graph.device, dtype=graph.dtype).unsqueeze(0)
        graph = graph + diagonal
        return graph, gumbel_noise


class MaskedSelfAttention(nn.Module):
    def __init__(self, hidden_features: int, key_features: Optional[int] = None):
        super().__init__()
        key_features = hidden_features if key_features is None else key_features
        self.query = nn.Linear(hidden_features, key_features, bias=False)
        self.key = nn.Linear(hidden_features, key_features, bias=False)
        self.value = nn.Linear(hidden_features, hidden_features, bias=False)
        self.key_features = key_features

    def forward(self, hidden: torch.Tensor, graph: torch.Tensor) -> torch.Tensor:
        query = self.query(hidden)
        key = self.key(hidden)
        value = self.value(hidden)
        scores = torch.matmul(query, key.transpose(-1, -2)) / self.key_features**0.5
        coefficients = torch.softmax(scores, dim=-1)
        gated_coefficients = coefficients * graph
        normalizer = gated_coefficients.sum(dim=-1, keepdim=True)
        attention = gated_coefficients / normalizer.clamp_min(1e-8)
        return torch.matmul(attention, value)


class CommunicationPolicy(nn.Module):
    """GRU-GAT-Gumbel communication policy with actor and critic heads."""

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
        self.policy_head = nn.Linear(hidden_dim, action_dim)
        self.movement_head = nn.Linear(hidden_dim, action_dim)
        self.value_head = nn.Linear(hidden_dim, 1)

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
        complete_adjacency = torch.ones(
            batch, agents, agents, device=next_hidden.device, dtype=next_hidden.dtype
        )
        graph_features = self.gat(next_hidden, complete_adjacency)
        graph, gumbel_noise = self.scheduler(
            graph_features, gumbel_noise=gumbel_noise, deterministic=deterministic_graph
        )
        message = self.message_aggregator(next_hidden, graph)
        logits = torch.stack(
            (self.policy_head(message), self.movement_head(message)), dim=-2
        )
        value = self.value_head(message)
        return next_hidden, graph_features, graph, message, logits, value, gumbel_noise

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
        ) = self._features(
            observation,
            hidden,
            reset_mask,
            gumbel_noise=gumbel_noise,
            deterministic_graph=deterministic,
        )
        camera_distribution = torch.distributions.Categorical(logits=logits[..., 0, :])
        movement_distribution = torch.distributions.Categorical(logits=logits[..., 1, :])
        if deterministic:
            camera_action = logits[..., 0, :].argmax(dim=-1)
            movement_action = logits[..., 1, :].argmax(dim=-1)
        else:
            camera_action = camera_distribution.sample()
            movement_action = movement_distribution.sample()
        action = torch.stack((camera_action, movement_action), dim=-1)
        log_prob = camera_distribution.log_prob(camera_action) + movement_distribution.log_prob(
            movement_action
        )
        entropy_pan_zoom = camera_distribution.entropy()
        entropy_movement = movement_distribution.entropy()
        entropy = entropy_pan_zoom + entropy_movement
        agents = graph.size(-1)
        if agents > 1:
            off_diagonal = graph * (1.0 - torch.eye(agents, device=graph.device, dtype=graph.dtype))
            graph_density = off_diagonal.sum(dim=(-1, -2)) / (agents * (agents - 1))
        else:
            graph_density = torch.zeros(graph.size(0), device=graph.device, dtype=graph.dtype)
        return PolicyOutput(
            action=action,
            log_prob=log_prob,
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
        ) = self._features(
            observation,
            hidden,
            reset_mask,
            gumbel_noise=gumbel_noise,
            deterministic_graph=False,
        )
        actions = actions.to(device=logits.device, dtype=torch.int64)
        if actions.shape != logits.shape[:-1]:
            raise ValueError(
                f'actions must have shape {tuple(logits.shape[:-1])}, '
                f'got {tuple(actions.shape)}.'
            )
        camera_distribution = torch.distributions.Categorical(logits=logits[..., 0, :])
        movement_distribution = torch.distributions.Categorical(logits=logits[..., 1, :])
        camera_action, movement_action = actions.unbind(dim=-1)
        log_prob = camera_distribution.log_prob(camera_action) + movement_distribution.log_prob(
            movement_action
        )
        entropy_pan_zoom = camera_distribution.entropy()
        entropy_movement = movement_distribution.entropy()
        entropy = entropy_pan_zoom + entropy_movement
        agents = graph.size(-1)
        if agents > 1:
            off_diagonal = graph * (1.0 - torch.eye(agents, device=graph.device, dtype=graph.dtype))
            graph_density = off_diagonal.sum(dim=(-1, -2)) / (agents * (agents - 1))
        else:
            graph_density = torch.zeros(graph.size(0), device=graph.device, dtype=graph.dtype)
        return PolicyOutput(
            action=actions,
            log_prob=log_prob,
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
        )
