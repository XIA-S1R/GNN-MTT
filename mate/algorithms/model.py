from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F

from mate import constants as consts

__all__ = [
    'CommunicationPolicy',
    'EntityCentricEncoder',
    'SoftRMSNorm',
    'PolicyOutput',
    'CentralizedCritic',
    'CriticOutput',
    'CriticHidden',
]


class SoftRMSNorm(nn.Module):
    """Parameter-free soft RMS normalization ``x / sqrt(mean(x^2) + c^2)``.

    Breaks LayerNorm's zero-order homogeneity (eliminating Euler zero-sum gradient cancellation
    across open edges), keeps slope ``1/c`` smooth at ``x = 0`` (no ``1/sqrt(eps)`` gradient
    explosion), bounds large activations to unit RMS, and preserves amplitude cues for decaying
    held communication memories.
    """

    def __init__(self, c: float = 1.0):
        super().__init__()
        c_val = float(c)
        if c_val <= 0.0:
            raise ValueError(f'SoftRMSNorm scale c must be positive; got {c!r}.')
        self.c = c_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.c * self.c)


def _parallel_linear_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute ``y[t] = a[t] * y[t - 1] + b[t]`` (``y[-1] = 0``) along dim 0 in O(log T).

    Strictly out-of-place so PyTorch autograd tracks gradients cleanly without version errors.
    """

    steps = a.size(0)
    if steps <= 1:
        return b
    offset = 1
    while offset < steps:
        new_a = torch.cat((a[:offset], a[offset:] * a[:-offset]), dim=0)
        new_b = torch.cat((b[:offset], a[offset:] * b[:-offset] + b[offset:]), dim=0)
        a, b = new_a, new_b
        offset *= 2
    return b


def _run_gru_sequence(
    gru: nn.GRU,
    inputs: torch.Tensor,
    initial_hidden: torch.Tensor,
    *,
    batch: int,
    step_resets: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute ``nn.GRU`` over ``[steps, batch * extra, hidden]`` with reset boundaries.

    When no mid-rollout reset occurs in ``step_resets[:-1]`` (the common case for truncated
    rollouts), the whole sequence runs in a single fused cuDNN kernel call.
    """

    steps, batch_extra, hidden_dim = inputs.shape
    extra = batch_extra // batch
    h = initial_hidden.reshape(1, batch_extra, hidden_dim).contiguous()
    if step_resets is None or steps <= 1:
        output, _ = gru(inputs, h)
        return output

    reset_steps = step_resets[:-1].any(dim=-1).nonzero(as_tuple=False).flatten().tolist()
    if not reset_steps:
        output, _ = gru(inputs, h)
        return output

    chunks = []
    start = 0
    for reset_t in reset_steps:
        end = reset_t + 1
        chunk_out, h = gru(inputs[start:end], h)
        chunks.append(chunk_out)
        keep = (~step_resets[reset_t]).to(h.dtype).view(batch, 1, 1)
        h = (h.view(batch, extra, hidden_dim) * keep).reshape(1, batch_extra, hidden_dim).contiguous()
        start = end
    if start < steps:
        chunk_out, _ = gru(inputs[start:steps], h)
        chunks.append(chunk_out)
    return torch.cat(chunks, dim=0)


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
    # Per-edge sampling log-prob and entropy under the learned scheduler q_phi(g_ij | tau).
    log_prob_graph: Optional[torch.Tensor] = None
    entropy_graph: Optional[torch.Tensor] = None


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


EDGE_GEO_DIM = 5


class GraphScheduler(nn.Module):
    """Generate a directed hard off-diagonal graph (no self-loops)."""

    def __init__(
        self,
        node_features: int,
        hidden_features: int = 256,
        temperature: float = 1.0,
        edge_dim: int = 0,
        init_open_bias: Optional[float] = None,
    ):
        super().__init__()
        if edge_dim < 0:
            raise ValueError('edge_dim must be non-negative.')
        self.edge_dim = int(edge_dim)
        self.temperature = float(temperature)
        self.init_open_bias = None if init_open_bias is None else float(init_open_bias)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * node_features + self.edge_dim, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, hidden_features // 2),
            nn.ReLU(),
            nn.Linear(hidden_features // 2, 2),
        )
        if self.init_open_bias is not None:
            with torch.no_grad():
                self.edge_mlp[-1].bias.copy_(
                    torch.tensor(
                        [0.0, self.init_open_bias],
                        device=self.edge_mlp[-1].bias.device,
                        dtype=self.edge_mlp[-1].bias.dtype,
                    )
                )
        # Freeze / zero switches:
        # - ``freeze_full_graph`` short-circuits to the full off-diagonal graph and never
        #   executes ``edge_mlp`` (leaves ``.grad is None`` during warmup or Full-Comm baseline).
        # - ``force_zero_graph`` short-circuits to the all-zero graph (No-Comm baseline).
        self.freeze_full_graph = False
        self.force_zero_graph = False
        # Optional static sparse topology modes for controlled Stage 2 baselines:
        # 'knn' (nearest spatial neighbours) or 'random' (i.i.d. Bernoulli(static_density)).
        self.static_mode: Optional[str] = None
        self.static_density: float = 0.5
        self._index_cache: dict = {}
        # Soft saturation guard. Zero-center before squashing so two same-sign raw logits
        # (e.g. [-26, -55]) cannot both saturate to [-c, -c] and collapse to a 0.5/0.5 tie
        # where deterministic argmax always breaks to class 0.
        self.logit_clamp = 3.0

    def _off_diagonal_indices(
        self, agents: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (agents, device)
        cached = self._index_cache.get(key)
        if cached is None:
            off_diagonal = ~torch.eye(agents, device=device, dtype=torch.bool)
            row_idx, col_idx = off_diagonal.nonzero(as_tuple=True)
            flat_idx = off_diagonal.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
            cached = (row_idx, col_idx, flat_idx, off_diagonal)
            self._index_cache[key] = cached
        return cached

    @staticmethod
    def _clamp_logits(logits: torch.Tensor, limit: Optional[float]) -> torch.Tensor:
        if limit is None:
            return logits
        centered = logits - logits.mean(dim=-1, keepdim=True)
        return limit * torch.tanh(centered / limit)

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
        need_expected_grad: bool = True,
        agent_positions: Optional[torch.Tensor] = None,
        edge_geo: Optional[torch.Tensor] = None,
        fixed_graph: Optional[torch.Tensor] = None,
        st_grad: bool = True,
        return_edge_dist: bool = False,
    ):
        batch, agents, _ = graph_features.shape
        num_edges = max(agents * (agents - 1), 0)
        if self.freeze_full_graph:
            # Full off-diagonal graph, no self loop. The edge scorer is deliberately not
            # called, so no gradient can reach it during the frozen phase.
            _, _, _, off_diagonal = self._off_diagonal_indices(agents, graph_features.device)
            graph = off_diagonal.to(graph_features.dtype).unsqueeze(0).expand(batch, -1, -1)
            if gumbel_noise is None:
                # Same shape as a real call would produce, so RolloutBuffer needs no changes.
                gumbel_noise = graph_features.new_zeros(batch, num_edges, 2)
            edge_prob_mean = (
                graph_features.new_ones(batch) if agents > 1 else graph_features.new_zeros(batch)
            )
            if return_edge_dist:
                z = graph_features.new_zeros(batch, num_edges)
                return graph, gumbel_noise, edge_prob_mean, z, z
            return graph, gumbel_noise, edge_prob_mean
        if self.force_zero_graph:
            graph = graph_features.new_zeros(batch, agents, agents)
            if gumbel_noise is None:
                gumbel_noise = graph_features.new_zeros(batch, num_edges, 2)
            else:
                if tuple(gumbel_noise.shape) != (batch, num_edges, 2):
                    raise ValueError(
                        f'gumbel_noise must have shape {(batch, num_edges, 2)}, '
                        f'got {tuple(gumbel_noise.shape)}.'
                    )
                gumbel_noise = gumbel_noise.to(device=graph_features.device, dtype=graph_features.dtype)
            edge_prob_mean = graph_features.new_zeros(batch)
            if return_edge_dist:
                z = graph_features.new_zeros(batch, num_edges)
                return graph, gumbel_noise, edge_prob_mean, z, z
            return graph, gumbel_noise, edge_prob_mean
        if self.static_mode == 'knn':
            if agent_positions is None:
                raise ValueError('static_mode="knn" requires agent_positions [batch, agents, 2].')
            graph = graph_features.new_zeros(batch, agents, agents)
            if gumbel_noise is None:
                gumbel_noise = graph_features.new_zeros(batch, num_edges, 2)
            else:
                if tuple(gumbel_noise.shape) != (batch, num_edges, 2):
                    raise ValueError(
                        f'gumbel_noise must have shape {(batch, num_edges, 2)}, '
                        f'got {tuple(gumbel_noise.shape)}.'
                    )
                gumbel_noise = gumbel_noise.to(device=graph_features.device, dtype=graph_features.dtype)
            if agents <= 1:
                if return_edge_dist:
                    z = graph_features.new_zeros(batch, num_edges)
                    return graph, gumbel_noise, graph_features.new_zeros(batch), z, z
                return graph, gumbel_noise, graph_features.new_zeros(batch)
            k = max(0, min(agents - 1, int(round(float(self.static_density) * (agents - 1)))))
            if k > 0:
                pos = agent_positions.to(device=graph_features.device, dtype=graph_features.dtype)
                dmat = torch.cdist(pos, pos)
                eye = torch.eye(agents, device=graph_features.device, dtype=torch.bool).unsqueeze(0)
                dmat = dmat.masked_fill(eye, float('inf'))
                topk_idx = torch.topk(-dmat, k, dim=-1).indices
                graph.scatter_(2, topk_idx, 1.0)
            density = float(k) / float(agents - 1)
            if return_edge_dist:
                z = graph_features.new_zeros(batch, num_edges)
                return graph, gumbel_noise, graph_features.new_full((batch,), density), z, z
            return graph, gumbel_noise, graph_features.new_full((batch,), density)
        if self.static_mode == 'random':
            p = max(0.0, min(1.0, float(self.static_density)))
            if gumbel_noise is None:
                gumbel_noise = self._sample_gumbel(
                    torch.Size((batch, num_edges, 2)), graph_features
                )
            else:
                if tuple(gumbel_noise.shape) != (batch, num_edges, 2):
                    raise ValueError(
                        f'gumbel_noise must have shape {(batch, num_edges, 2)}, '
                        f'got {tuple(gumbel_noise.shape)}.'
                    )
                gumbel_noise = gumbel_noise.to(device=graph_features.device, dtype=graph_features.dtype)
            if agents <= 1 or p <= 0.0:
                if return_edge_dist:
                    z = graph_features.new_zeros(batch, num_edges)
                    return (
                        graph_features.new_zeros(batch, agents, agents),
                        gumbel_noise,
                        graph_features.new_zeros(batch),
                        z,
                        z,
                    )
                return (
                    graph_features.new_zeros(batch, agents, agents),
                    gumbel_noise,
                    graph_features.new_zeros(batch),
                )
            _, _, flat_idx, off_diagonal = self._off_diagonal_indices(agents, graph_features.device)
            if p >= 1.0:
                graph = off_diagonal.to(graph_features.dtype).unsqueeze(0).expand(batch, -1, -1)
            else:
                logit_p = math.log(p / (1.0 - p))
                edge_on = ((gumbel_noise[..., 1] - gumbel_noise[..., 0]) + logit_p > 0.0).to(
                    graph_features.dtype
                )
                graph = torch.zeros(
                    batch, agents * agents, device=graph_features.device, dtype=graph_features.dtype
                ).scatter(1, flat_idx.unsqueeze(0).expand(batch, -1), edge_on)
                graph = graph.view(batch, agents, agents)
            if return_edge_dist:
                z = graph_features.new_zeros(batch, num_edges)
                return graph, gumbel_noise, graph_features.new_full((batch,), p), z, z
            return graph, gumbel_noise, graph_features.new_full((batch,), p)
        if self.static_mode is not None:
            raise ValueError(f'Unsupported static_mode: {self.static_mode!r}.')

        row_idx, col_idx, flat_idx, _ = self._off_diagonal_indices(agents, graph_features.device)
        if self.edge_dim > 0:
            if edge_geo is not None:
                geo_edges = edge_geo.to(device=graph_features.device, dtype=graph_features.dtype)[
                    :, row_idx, col_idx
                ]
            else:
                geo_edges = graph_features.new_zeros(batch, num_edges, self.edge_dim)
            edge_features = torch.cat(
                (graph_features[:, row_idx], graph_features[:, col_idx], geo_edges), dim=-1
            )
        else:
            edge_features = torch.cat(
                (graph_features[:, row_idx], graph_features[:, col_idx]), dim=-1
            )
        logits = self._clamp_logits(self.edge_mlp(edge_features), self.logit_clamp)

        # Expected off-diagonal density of the sampled graph, mean of P(A_ij = 1) over edges.
        #
        # ``soft`` below is a single *noisy* draw, ``softmax((l + g) / tau)``, whose value is
        # p = sigma(delta + g0 - g1). The sampling probability itself is P(A_ij = 1) =
        # sigma(delta), which is what ``softmax(l)`` evaluates exactly, with no noise and no
        # temperature. The budget constraint needs that expectation, so when comm_budget is
        # enabled during training, edge_features are detached before running edge_mlp so the
        # budget gradient only shapes the edge scorer and never the shared GRU/GAT trunk. When
        # grad is disabled or no comm_budget gradient is needed, we reuse ``logits`` directly.
        if not torch.is_grad_enabled():
            expected_logits = logits
        elif not need_expected_grad:
            expected_logits = logits.detach()
        else:
            expected_logits = self._clamp_logits(
                self.edge_mlp(edge_features.detach()), self.logit_clamp
            )
        if agents > 1:
            edge_prob_mean = torch.softmax(expected_logits, dim=-1)[..., 1].mean(dim=-1)
        else:
            edge_prob_mean = graph_features.new_zeros(batch)

        if fixed_graph is not None:
            if tuple(fixed_graph.shape) != (batch, agents, agents):
                raise ValueError(
                    f'fixed_graph must have shape {(batch, agents, agents)}, '
                    f'got {tuple(fixed_graph.shape)}.'
                )
            hard_edge = fixed_graph.to(device=logits.device, dtype=logits.dtype)[
                :, row_idx, col_idx
            ].detach()
            if st_grad:
                if gumbel_noise is None:
                    gumbel_noise = self._sample_gumbel(logits.shape, logits)
                else:
                    if tuple(gumbel_noise.shape) != tuple(logits.shape):
                        raise ValueError(
                            f'gumbel_noise must have shape {tuple(logits.shape)}, '
                            f'got {tuple(gumbel_noise.shape)}.'
                        )
                    gumbel_noise = gumbel_noise.to(device=logits.device, dtype=logits.dtype)
                soft = torch.softmax((logits + gumbel_noise) / self.temperature, dim=-1)[..., 1]
                sampled_edge = hard_edge - soft.detach() + soft
            else:
                if gumbel_noise is None:
                    gumbel_noise = graph_features.new_zeros(batch, num_edges, 2)
                else:
                    if tuple(gumbel_noise.shape) != tuple(logits.shape):
                        raise ValueError(
                            f'gumbel_noise must have shape {tuple(logits.shape)}, '
                            f'got {tuple(gumbel_noise.shape)}.'
                        )
                    gumbel_noise = gumbel_noise.to(device=logits.device, dtype=logits.dtype)
                sampled_edge = hard_edge
        else:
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
            sampled_edge = sampled[..., 1]

        graph = torch.zeros(
            batch, agents * agents, device=graph_features.device, dtype=graph_features.dtype
        ).scatter(1, flat_idx.unsqueeze(0).expand(batch, -1), sampled_edge)
        graph = graph.view(batch, agents, agents)
        # No self-loop is added: ``g_ii = 0`` means agent i never sends a message to itself, so
        # the aggregated message is purely information from the other agents (G2ANet Eq. 9).
        if return_edge_dist:
            if agents > 1:
                log_q = F.log_softmax(logits, dim=-1)
                edge_idx = (sampled_edge.detach() > 0.5).long()
                log_prob_graph = log_q.gather(-1, edge_idx.unsqueeze(-1)).squeeze(-1)
                fmin = torch.finfo(logits.dtype).min
                entropy_graph = -(log_q.exp() * log_q.clamp_min(fmin)).sum(dim=-1)
            else:
                log_prob_graph = graph_features.new_zeros(batch, 0)
                entropy_graph = graph_features.new_zeros(batch, 0)
            return graph, gumbel_noise, edge_prob_mean, log_prob_graph, entropy_graph
        return graph, gumbel_noise, edge_prob_mean


class MaskedSelfAttention(nn.Module):
    """G2ANet Eq. (9): multi-head hard-masked attention over the communication graph, no renormalisation.

    ``attention = softmax_j(scores) * g_ij`` with the diagonal pushed to ``-inf`` before the
    softmax. Dividing by the gated normaliser is deliberately avoided:

    * ``gated / normalizer.clamp_min(1e-8)`` makes the gradient w.r.t. ``g_ij`` equal
      ``c_ij / 1e-8`` for an isolated agent, i.e. an 1e8 blow-up;
    * covering the division with ``torch.where`` instead kills that gradient, so a dropped edge
      could never be re-learned;
    * a second normalisation collapses a single-neighbour message to weight 1 and removes the
      query/key gradients entirely.

    With plain ``soft_weights * graph`` and a bias-free output projection, the message is
    exactly zero for an isolated agent, weights per head sum to at most 1 for any
    neighbourhood size, and ``d m_i / d g_ij`` stays finite and non-zero for every topology.
    Using multiple heads keeps spatial vectors from different teammates from cancelling under a
    single global weighted average.
    """

    def __init__(
        self,
        hidden_features: int,
        key_features: Optional[int] = None,
        num_heads: int = 4,
        aggregation: str = 'attention',
        edge_dim: int = 0,
    ):
        super().__init__()
        if aggregation not in ('attention', 'mean'):
            raise ValueError(f"aggregation must be 'attention' or 'mean'; got {aggregation!r}.")
        self.aggregation = aggregation
        key_features = hidden_features if key_features is None else key_features
        hidden_features = int(hidden_features)
        key_features = int(key_features)
        num_heads = int(num_heads)
        edge_dim = int(edge_dim)
        if num_heads < 1:
            raise ValueError(f'num_heads must be >= 1; got {num_heads}.')
        if edge_dim < 0:
            raise ValueError(f'edge_dim must be >= 0; got {edge_dim}.')
        if hidden_features % num_heads != 0 or key_features % num_heads != 0:
            raise ValueError(
                f'hidden_features ({hidden_features}) and key_features ({key_features}) '
                f'must be divisible by num_heads ({num_heads}).'
            )
        self.hidden_features = hidden_features
        self.key_features = key_features
        self.num_heads = num_heads
        self.edge_dim = edge_dim
        self.head_key_dim = key_features // num_heads
        self.head_val_dim = hidden_features // num_heads
        self.query = nn.Linear(hidden_features, key_features, bias=False)
        self.key = nn.Linear(hidden_features, key_features, bias=False)
        self.value = nn.Linear(hidden_features, hidden_features, bias=False)
        if self.edge_dim > 0:
            self.edge_key = nn.Linear(self.edge_dim, key_features, bias=False)
            self.edge_value = nn.Linear(self.edge_dim, hidden_features, bias=False)
        else:
            self.edge_key = None
            self.edge_value = None
        self.out_proj = nn.Linear(hidden_features, hidden_features, bias=False)
        self._eye_cache: dict = {}

    def forward(
        self,
        hidden: torch.Tensor,
        graph: torch.Tensor,
        edge_geo: Optional[torch.Tensor] = None,
        *,
        return_attn_mass: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        batch, agents, _ = hidden.shape
        if agents <= 1:
            out = torch.zeros_like(hidden)
            if return_attn_mass:
                return out, hidden.new_zeros(batch, agents, 1)
            return out
        eye_key = (agents, hidden.device)
        eye = self._eye_cache.get(eye_key)
        if eye is None:
            eye = torch.eye(agents, device=hidden.device, dtype=torch.bool).view(1, 1, agents, agents)
            self._eye_cache[eye_key] = eye
        masked_geo = None
        if self.aggregation == 'mean':
            # CommNet baseline: uniform off-diagonal mean 1/(N-1) masked by graph.
            soft_weights = (~eye).to(hidden.dtype) / float(agents - 1)
        else:
            query = (
                self.query(hidden)
                .view(batch, agents, self.num_heads, self.head_key_dim)
                .transpose(1, 2)
            )
            key = (
                self.key(hidden)
                .view(batch, agents, self.num_heads, self.head_key_dim)
                .transpose(1, 2)
            )
            scores = torch.matmul(query, key.transpose(-1, -2))
            if self.edge_dim > 0 and edge_geo is not None:
                # Hard-mask edge geometry by g_ij BEFORE linear projection so dropped edges
                # contribute exact 0.0 to both attention logits and aggregated values.
                masked_geo = edge_geo.to(device=hidden.device, dtype=hidden.dtype) * graph.unsqueeze(-1)
                edge_k = (
                    self.edge_key(masked_geo)
                    .view(batch, agents, agents, self.num_heads, self.head_key_dim)
                    .permute(0, 3, 1, 2, 4)
                )
                scores = scores + (query.unsqueeze(3) * edge_k).sum(dim=-1)
            scores = scores / (self.head_key_dim ** 0.5)
            scores = scores.masked_fill(eye, float('-inf'))
            soft_weights = torch.softmax(scores, dim=-1)
        value = (
            self.value(hidden)
            .view(batch, agents, self.num_heads, self.head_val_dim)
            .transpose(1, 2)
        )
        attention = soft_weights * graph.unsqueeze(1)
        agg = torch.matmul(attention, value)
        if masked_geo is not None:
            edge_v = (
                self.edge_value(masked_geo)
                .view(batch, agents, agents, self.num_heads, self.head_val_dim)
                .permute(0, 3, 1, 2, 4)
            )
            agg = agg + (attention.unsqueeze(-1) * edge_v).sum(dim=3)
        aggregated = agg.transpose(1, 2).reshape(batch, agents, self.hidden_features)
        out = self.out_proj(aggregated)
        if return_attn_mass:
            attn_mass = attention.sum(dim=-1).mean(dim=1).unsqueeze(-1).clamp(0.0, 1.0)
            return out, attn_mass
        return out


class _EntityCrossAttention(nn.Module):
    """Multi-head cross-attention with a learnable null token to prevent empty-mask NaNs."""

    def __init__(self, query_dim: int, token_dim: int, embed_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError('embed_dim must be divisible by num_heads.')
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.token_mlp = nn.Sequential(
            nn.Linear(token_dim, self.embed_dim),
            nn.ReLU(),
            nn.Linear(self.embed_dim, self.embed_dim),
        )
        # Always-visible null token guarantees every softmax row has >= 1 unmasked entry.
        self.null_token = nn.Parameter(torch.empty(1, 1, self.embed_dim))
        nn.init.normal_(self.null_token, mean=0.0, std=0.02)
        self.q_proj = nn.Linear(query_dim, self.embed_dim)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(
        self,
        query_feat: torch.Tensor,
        raw_tokens: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch = query_feat.size(0)
        q = self.q_proj(query_feat).view(batch, 1, self.num_heads, self.head_dim).transpose(1, 2)
        null = self.null_token.expand(batch, -1, -1)
        if raw_tokens.size(1) > 0:
            tok_emb = self.token_mlp(raw_tokens)
            all_tokens = torch.cat((tok_emb, null), dim=1)
            all_mask = torch.cat((valid_mask, valid_mask.new_ones(batch, 1)), dim=1)
        else:
            all_tokens = null
            all_mask = valid_mask.new_ones(batch, 1)
        seq_len = all_tokens.size(1)
        k = self.k_proj(all_tokens).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(all_tokens).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) * (self.head_dim ** -0.5)
        scores = scores.masked_fill(~all_mask[:, None, None, :], float('-inf'))
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(batch, self.embed_dim)
        return self.out_proj(out)


class EntityCentricEncoder(nn.Module):
    """Permutation-invariant masked cross-attention encoder over semantic entity groups."""

    def __init__(
        self,
        num_cameras: int,
        num_targets: int,
        num_obstacles: int,
        *,
        hidden_dim: int = 128,
        embed_dim: int = 64,
        num_heads: int = 4,
        terrain_size: float = consts.TERRAIN_SIZE,
    ) -> None:
        super().__init__()
        self.num_cameras = int(num_cameras)
        self.num_targets = int(num_targets)
        self.num_obstacles = int(num_obstacles)
        self.hidden_dim = int(hidden_dim)
        self.embed_dim = int(embed_dim)
        self.terrain_size = float(terrain_size)
        self.terrain_width = 2.0 * self.terrain_size
        self.observation_dim = consts.camera_observation_dim(
            self.num_cameras, self.num_targets, self.num_obstacles
        )
        self._slices = consts.camera_observation_indices(
            self.num_cameras, self.num_targets, self.num_obstacles
        )
        self_dim = (consts.PRESERVED_DIM - 4) + consts.CAMERA_STATE_DIM_PRIVATE
        self.self_mlp = nn.Sequential(
            nn.LayerNorm(self_dim),
            nn.Linear(self_dim, self.embed_dim),
            nn.ReLU(),
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.ReLU(),
        )
        target_token_dim = consts.TARGET_STATE_DIM_PUBLIC + 10
        self.target_attn = _EntityCrossAttention(
            self.embed_dim, target_token_dim, self.embed_dim, num_heads=num_heads
        )
        self.obstacle_attn = _EntityCrossAttention(
            self.embed_dim, 9, self.embed_dim, num_heads=num_heads
        )
        self.teammate_attn = _EntityCrossAttention(
            self.embed_dim, consts.CAMERA_STATE_DIM_PUBLIC, self.embed_dim, num_heads=num_heads
        )
        nearest_dim = self.embed_dim // 2
        self.primary_target_proj = nn.Sequential(
            nn.Linear(target_token_dim, nearest_dim),
            nn.ReLU(),
        )
        self.nearest_obs_proj = nn.Sequential(
            nn.Linear(9, nearest_dim),
            nn.ReLU(),
        )
        fusion_dim = 4 * self.embed_dim + 2 * nearest_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, self.hidden_dim),
            nn.ReLU(),
        )

    @staticmethod
    def _build_target_tokens(
        target_raw_tokens: torch.Tensor,
        camera_private: torch.Tensor,
        terrain_size: float = consts.TERRAIN_SIZE,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ts = float(terrain_size)
        tw = 2.0 * ts
        dx_phys = target_raw_tokens[..., 0] * tw
        dy_phys = target_raw_tokens[..., 1] * tw
        dist_phys = (dx_phys.square() + dy_phys.square()).clamp_min(1e-12).sqrt()
        ux = dx_phys / dist_phys.clamp_min(1e-6)
        uy = dy_phys / dist_phys.clamp_min(1e-6)

        dir_x = camera_private[:, 3:4] * tw
        dir_y = camera_private[:, 4:5] * tw
        sight_range = (dir_x.square() + dir_y.square()).clamp_min(1e-12).sqrt()
        cam_ux = dir_x / sight_range.clamp_min(1e-6)
        cam_uy = dir_y / sight_range.clamp_min(1e-6)

        cos_err = ux * cam_ux + uy * cam_uy
        sin_err = cam_ux * uy - cam_uy * ux
        safe_cos = torch.where(
            (sin_err.abs() < 1e-6) & (cos_err.abs() < 1e-6), torch.ones_like(cos_err), cos_err
        )
        fov_deg = (camera_private[:, 5:6] + 1.0) * (0.5 * consts.MAX_CAMERA_VIEWING_ANGLE)
        half_fov_rad = (fov_deg * (math.pi / 360.0)).clamp_min(1e-3)
        cone_edge = (torch.atan2(sin_err, safe_cos).abs() / half_fov_rad).clamp(0.0, 2.0)

        dist_norm = (dist_phys / 650.0).clamp(0.0, 3.0)
        range_margin = ((sight_range - dist_phys) / 650.0).clamp(-1.0, 1.0)
        is_active_bool = target_raw_tokens[..., 4] > 0.0
        prog = ((target_raw_tokens[..., 5] + 1.0) * 0.5).clamp(0.0, 1.0)
        active_prog = is_active_bool.to(target_raw_tokens.dtype) * prog

        # Recover normalized world coordinates from local obs only (zero target ID, zero extra info).
        self_x_phys = camera_private[:, 0:1] * tw
        self_y_phys = camera_private[:, 1:2] * tw
        abs_x = ((self_x_phys + dx_phys) / ts).clamp(-1.0, 1.0)
        abs_y = ((self_y_phys + dy_phys) / ts).clamp(-1.0, 1.0)

        geo = torch.stack(
            (ux, uy, dist_norm, range_margin, cos_err, sin_err, cone_edge, active_prog, abs_x, abs_y),
            dim=-1,
        )
        return torch.cat((target_raw_tokens, geo), dim=-1), dist_norm, prog, is_active_bool

    @staticmethod
    def _build_collision_tokens(
        raw_geom: torch.Tensor,
        cam_r_phys: torch.Tensor,
        is_teammate_val: float,
        terrain_size: float = consts.TERRAIN_SIZE,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Recover physical units before computing Euclidean gap: ObservationPipeline scales
        # (dx, dy) and radius under different ranges, and unscaled zero-padding maps to -1.
        # Obstacles and camera public states share identical bounds on their first 3 dims.
        ts = float(terrain_size)
        tw = 2.0 * ts
        dx_phys = raw_geom[..., 0] * tw
        dy_phys = raw_geom[..., 1] * tw
        r_phys = (raw_geom[..., 2] + 1.0) * (0.5 * ts)
        dist_phys = (dx_phys.square() + dy_phys.square()).clamp_min(1e-12).sqrt()
        gap_phys = dist_phys - r_phys - cam_r_phys
        nx = dx_phys / dist_phys.clamp_min(1e-6)
        ny = dy_phys / dist_phys.clamp_min(1e-6)
        gap_lin = (gap_phys / 500.0).clamp(-0.5, 4.0)
        prox_near = torch.exp(-gap_phys.clamp_min(0.0) / 100.0)
        prox_close = 1.0 / (1.0 + gap_phys.clamp_min(0.0) / 40.0)
        is_teammate = torch.full_like(dx_phys, float(is_teammate_val))
        tokens = torch.stack(
            (
                raw_geom[..., 0],
                raw_geom[..., 1],
                raw_geom[..., 2],
                nx,
                ny,
                gap_lin,
                prox_near,
                prox_close,
                is_teammate,
            ),
            dim=-1,
        )
        return tokens, gap_phys

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        leading = observation.shape[:-1]
        x = observation.reshape(-1, self.observation_dim)
        batch = x.size(0)
        s0, s1, s2, s3, s4, s5 = self._slices

        preserved = x[:, s0:s1]
        camera_private = x[:, s1:s2]
        self_emb = self.self_mlp(torch.cat((preserved[:, 4:], camera_private), dim=-1))

        row_idx = torch.arange(batch, device=x.device)
        if self.num_targets > 0:
            target_raw = x[:, s2:s3].view(batch, self.num_targets, consts.TARGET_STATE_DIM_PUBLIC + 1)
            target_mask = target_raw[..., -1] > 0.5
            target_tokens, t_dist_norm, t_prog, t_is_active = self._build_target_tokens(
                target_raw[..., :-1], camera_private, terrain_size=self.terrain_size
            )
            target_ctx = self.target_attn(self_emb, target_tokens, target_mask)
            active_mask = target_mask & t_is_active
            priority = (2.0 + 1.5 * t_prog - t_dist_norm).masked_fill(~active_mask, -1e9)
            primary_idx = priority.argmax(dim=-1)
            primary_token = target_tokens[row_idx, primary_idx]
            has_active = active_mask.any(dim=-1, keepdim=True).to(x.dtype)
            primary_target_emb = self.primary_target_proj(primary_token) * has_active
        else:
            target_ctx = self.target_attn(
                self_emb,
                x.new_zeros(batch, 0, consts.TARGET_STATE_DIM_PUBLIC + 10),
                x.new_zeros(batch, 0, dtype=torch.bool),
            )
            primary_target_emb = x.new_zeros(batch, self.embed_dim // 2)

        if self.num_cameras > 0:
            cam_raw = x[:, s4:s5].view(batch, self.num_cameras, consts.CAMERA_STATE_DIM_PUBLIC + 1)
            teammate_tokens = cam_raw[..., :-1]
            camera_mask = cam_raw[..., -1] > 0.5
            self_idx = preserved[:, 3].round().long().clamp(0, self.num_cameras - 1)
            is_self = F.one_hot(self_idx, num_classes=self.num_cameras).bool()
            teammate_mask = camera_mask & ~is_self
        else:
            cam_raw = None
            teammate_tokens = x.new_zeros(batch, 0, consts.CAMERA_STATE_DIM_PUBLIC)
            teammate_mask = x.new_zeros(batch, 0, dtype=torch.bool)
        teammate_ctx = self.teammate_attn(self_emb, teammate_tokens, teammate_mask)

        cam_r_phys = (camera_private[:, 2:3] + 1.0) * (0.5 * self.terrain_size)
        hazard_token_parts = []
        hazard_mask_parts = []
        hazard_gap_parts = []
        if self.num_obstacles > 0:
            obs_raw = x[:, s3:s4].view(batch, self.num_obstacles, consts.OBSTACLE_STATE_DIM + 1)
            obstacle_mask = obs_raw[..., -1] > 0.5
            obs_tokens, obs_gap = self._build_collision_tokens(
                obs_raw[..., :3], cam_r_phys, 0.0, terrain_size=self.terrain_size
            )
            hazard_token_parts.append(obs_tokens)
            hazard_mask_parts.append(obstacle_mask)
            hazard_gap_parts.append(obs_gap)
        if cam_raw is not None and self.num_cameras > 1:
            tm_col_tokens, tm_gap = self._build_collision_tokens(
                cam_raw[..., :3], cam_r_phys, 1.0, terrain_size=self.terrain_size
            )
            hazard_token_parts.append(tm_col_tokens)
            hazard_mask_parts.append(teammate_mask)
            hazard_gap_parts.append(tm_gap)

        if hazard_token_parts:
            hazard_tokens = torch.cat(hazard_token_parts, dim=1)
            hazard_mask = torch.cat(hazard_mask_parts, dim=1)
            hazard_gap = torch.cat(hazard_gap_parts, dim=1)
            obstacle_ctx = self.obstacle_attn(self_emb, hazard_tokens, hazard_mask)

            masked_gap = hazard_gap.masked_fill(~hazard_mask, 1e9)
            nearest_idx = masked_gap.argmin(dim=-1)
            nearest_token = hazard_tokens[row_idx, nearest_idx]
            has_hazard = hazard_mask.any(dim=-1, keepdim=True).to(x.dtype)
            nearest_obs_emb = self.nearest_obs_proj(nearest_token) * has_hazard
        else:
            obstacle_ctx = self.obstacle_attn(
                self_emb, x.new_zeros(batch, 0, 9), x.new_zeros(batch, 0, dtype=torch.bool)
            )
            nearest_obs_emb = x.new_zeros(batch, self.embed_dim // 2)

        fused = torch.cat(
            (self_emb, target_ctx, primary_target_emb, obstacle_ctx, teammate_ctx, nearest_obs_emb),
            dim=-1,
        )
        return self.fusion(fused).view(*leading, self.hidden_dim)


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
        entity_layout: Optional[Tuple[int, int, int]] = None,
        factorized_actions: bool = True,
        message_heads: int = 4,
        comm_agg: str = 'attention',
        use_edge_geo: bool = True,
        fusion_mode: str = 'rezero',
        use_comm_memory: bool = False,
        comm_x_norm_mode: str = 'soft_rms',
        scheduler_init_open_bias: Optional[float] = None,
        terrain_size: float = consts.TERRAIN_SIZE,
    ):
        super().__init__()
        if observation_dim <= 0 or hidden_dim <= 0 or gat_dim <= 0 or action_dim <= 0:
            raise ValueError('Model dimensions must be positive.')
        if fusion_mode not in ('rezero', 'legacy'):
            raise ValueError(f"fusion_mode must be 'rezero' or 'legacy'; got {fusion_mode!r}.")
        if comm_x_norm_mode not in ('soft_rms', 'layernorm'):
            raise ValueError(
                f"comm_x_norm_mode must be 'soft_rms' or 'layernorm'; got {comm_x_norm_mode!r}."
            )
        self.observation_dim = int(observation_dim)
        self.hidden_dim = int(hidden_dim)
        self.action_dim = int(action_dim)
        self.factorized_actions = bool(factorized_actions)
        self.use_edge_geo = bool(use_edge_geo)
        self.fusion_mode = fusion_mode
        self.use_comm_memory = bool(use_comm_memory)
        self.comm_x_norm_mode = comm_x_norm_mode
        self.scheduler_init_open_bias = (
            None if scheduler_init_open_bias is None else float(scheduler_init_open_bias)
        )
        self.terrain_size = float(terrain_size)
        self.state_dim = (2 * self.hidden_dim + 1) if self.use_comm_memory else self.hidden_dim
        if self.factorized_actions:
            levels = int(round(math.sqrt(self.action_dim)))
            if levels < 2 or levels * levels != self.action_dim:
                raise ValueError(
                    f'factorized_actions requires a perfect-square action_dim >= 4; got {self.action_dim}.'
                )
            self.action_levels: Optional[int] = levels
            head_out_dim = 2 * levels
        else:
            self.action_levels = None
            head_out_dim = self.action_dim
        self.entity_layout = tuple(int(v) for v in entity_layout) if entity_layout is not None else None

        if self.entity_layout is not None:
            expected_dim = consts.camera_observation_dim(*self.entity_layout)
            if self.observation_dim != expected_dim:
                raise ValueError(
                    f'entity_layout={self.entity_layout} requires observation_dim={expected_dim}, '
                    f'got {self.observation_dim}.'
                )
            self.observation_encoder = EntityCentricEncoder(
                *self.entity_layout, hidden_dim=hidden_dim, terrain_size=self.terrain_size
            )
        else:
            self.observation_encoder = nn.Sequential(
                nn.LayerNorm(observation_dim),
                nn.Linear(observation_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
        self.gru = nn.GRU(hidden_dim, hidden_dim)
        self.gat = FullGraphAttention(hidden_dim, gat_dim)
        edge_dim = EDGE_GEO_DIM if self.use_edge_geo else 0
        self.scheduler = GraphScheduler(
            gat_dim,
            temperature=gumbel_temperature,
            edge_dim=edge_dim,
            init_open_bias=self.scheduler_init_open_bias,
        )
        self.message_aggregator = MaskedSelfAttention(
            hidden_dim, key_dim, num_heads=message_heads, aggregation=comm_agg, edge_dim=edge_dim
        )
        feature_dim = 2 * hidden_dim
        if self.fusion_mode == 'rezero':
            # Isomorphic single-agent residual trunk (shared identically by NoComm & Full)
            # plus LN-aligned ReZero-gated communication residual so comm signals cannot
            # be drowned by self-feature norm growth.
            self.post_comm_fusion = None
            self.self_fusion = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.self_base_norm = nn.LayerNorm(hidden_dim)
            self.comm_h_norm = nn.LayerNorm(hidden_dim)
            self.comm_x_norm = (
                SoftRMSNorm(c=1.0)
                if self.comm_x_norm_mode == 'soft_rms'
                else nn.LayerNorm(hidden_dim)
            )
            self.comm_fusion = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
            self.comm_alpha = nn.Parameter(torch.full((hidden_dim,), 0.1))
        else:
            self.post_comm_fusion = nn.Sequential(
                nn.LayerNorm(feature_dim),
                nn.Linear(feature_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.self_fusion = None
            self.self_base_norm = None
            self.comm_h_norm = None
            self.comm_x_norm = None
            self.comm_fusion = None
            self.comm_alpha = None
        if self.use_comm_memory:
            # Receiver-side Pulse-and-Hold memory: writes on incoming messages and holds with
            # learnable per-channel decay gamma = sigmoid(comm_mem_decay) (init ~0.90).
            self.comm_mem_gate = nn.Linear(feature_dim, hidden_dim)
            nn.init.constant_(self.comm_mem_gate.bias, 1.0)
            self.comm_mem_decay = nn.Parameter(torch.full((hidden_dim,), 2.2))
        else:
            self.comm_mem_gate = None
            self.comm_mem_decay = None
        self.policy_head = nn.Linear(hidden_dim, head_out_dim)
        self.movement_head = nn.Linear(hidden_dim, head_out_dim)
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
            self.state_dim,
            device=parameter.device if device is None else device,
            dtype=parameter.dtype if dtype is None else dtype,
        )

    def _unpack_state(
        self, state: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self.use_comm_memory:
            return state, None, None
        h, mem, has_mem = torch.split(state, (self.hidden_dim, self.hidden_dim, 1), dim=-1)
        return h, mem, has_mem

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

    def _extract_agent_positions(self, observation: torch.Tensor) -> Optional[torch.Tensor]:
        if self.entity_layout is None:
            return None
        s1 = self.observation_encoder._slices[1]
        return observation[..., s1 : s1 + 2]

    @staticmethod
    def _compute_edge_geometry(
        agent_positions: Optional[torch.Tensor],
        batch: int,
        agents: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if agent_positions is None or agents <= 1:
            return torch.zeros(batch, agents, agents, EDGE_GEO_DIM, device=device, dtype=dtype)
        pos = agent_positions.to(device=device, dtype=dtype)
        delta = pos.unsqueeze(1) - pos.unsqueeze(2)  # [B, i, j, 2] = p_j - p_i
        dist = torch.sqrt((delta * delta).sum(dim=-1, keepdim=True) + 1e-8)
        unit = delta / dist
        geo = torch.cat((delta, dist, unit), dim=-1)
        eye = torch.eye(agents, device=device, dtype=torch.bool).view(1, agents, agents, 1)
        return geo.masked_fill(eye, 0.0)

    def _fuse_decision_features(
        self,
        hidden: torch.Tensor,
        message: torch.Tensor,
        graph: Optional[torch.Tensor] = None,
        has_msg_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.fusion_mode == 'legacy':
            return hidden + self.post_comm_fusion(torch.cat((hidden, message), dim=-1))
        h_base = self.self_base_norm(hidden + self.self_fusion(hidden))
        if has_msg_override is not None:
            has_msg = has_msg_override.to(hidden.dtype)
        elif graph is not None:
            has_msg = graph.sum(dim=-1, keepdim=True).clamp(0.0, 1.0).to(hidden.dtype)
        else:
            has_msg = (message.abs().sum(dim=-1, keepdim=True) > 0).to(hidden.dtype)
        delta_comm = self.comm_fusion(
            torch.cat((self.comm_h_norm(hidden), self.comm_x_norm(message)), dim=-1)
        )
        return h_base + self.comm_alpha * has_msg * delta_comm

    def _features(
        self,
        observation: torch.Tensor,
        hidden: Optional[torch.Tensor],
        reset_mask: Optional[torch.Tensor],
        *,
        gumbel_noise: Optional[torch.Tensor],
        deterministic_graph: bool,
        fixed_graph: Optional[torch.Tensor] = None,
        graph_st_grad: bool = True,
        detach_graph_input: bool = False,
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
        if tuple(hidden.shape) != (batch, agents, self.state_dim):
            raise ValueError(
                f'hidden must have shape {(batch, agents, self.state_dim)}, got {tuple(hidden.shape)}.'
            )
        hidden = self._reset_hidden(hidden.to(observation), reset_mask)
        init_h, init_mem, init_has_mem = self._unpack_state(hidden)
        encoded = self.observation_encoder(observation)
        _, next_h = self.gru(
            encoded.reshape(1, batch * agents, self.hidden_dim),
            init_h.reshape(1, batch * agents, self.hidden_dim).contiguous(),
        )
        next_h = next_h.squeeze(0).view(batch, agents, self.hidden_dim)
        graph_features = self.gat(next_h.detach() if detach_graph_input else next_h)
        agent_positions = self._extract_agent_positions(observation)
        edge_geo = (
            self._compute_edge_geometry(
                agent_positions, batch, agents, next_h.device, next_h.dtype
            )
            if self.use_edge_geo
            else None
        )
        graph, gumbel_noise, edge_prob_mean, log_prob_graph, entropy_graph = self.scheduler(
            graph_features,
            gumbel_noise=gumbel_noise,
            deterministic=deterministic_graph,
            agent_positions=agent_positions,
            edge_geo=edge_geo,
            fixed_graph=fixed_graph,
            st_grad=graph_st_grad,
            return_edge_dist=True,
        )
        if self.use_comm_memory:
            message, attn_mass = self.message_aggregator(
                next_h, graph, edge_geo=edge_geo, return_attn_mass=True
            )
            has_msg = graph.sum(dim=-1, keepdim=True).clamp(0.0, 1.0).to(next_h.dtype)
            write_gate = torch.sigmoid(
                self.comm_mem_gate(torch.cat((next_h, message), dim=-1))
            )
            # Scale memory decay by the 4-head average received attention mass (detached) so
            # opening a low-weight secondary edge gently refreshes memory instead of wiping
            # ~55% of init_mem, while keeping 0 edges -> 0 decay and full graph -> exact 1.0.
            u_decay = attn_mass.detach().to(next_h.dtype) * write_gate
            gamma = torch.sigmoid(self.comm_mem_decay).to(next_h.dtype).view(1, 1, self.hidden_dim)
            next_mem = (1.0 - u_decay) * gamma * init_mem + write_gate * message
            next_has_mem = (1.0 - has_msg) * init_has_mem + has_msg
            effective_msg = next_mem
            has_msg_override = next_has_mem
            next_state = torch.cat((next_h, next_mem, next_has_mem), dim=-1)
        else:
            message = self.message_aggregator(next_h, graph, edge_geo=edge_geo)
            effective_msg = message
            has_msg_override = None
            next_state = next_h
        decision_features = self._fuse_decision_features(
            next_h, effective_msg, graph=graph, has_msg_override=has_msg_override
        )
        logits = torch.stack(
            (self.policy_head(decision_features), self.movement_head(decision_features)), dim=-2
        )
        value = None
        return (
            next_state,
            next_h,
            graph_features,
            graph,
            effective_msg,
            logits,
            value,
            gumbel_noise,
            edge_prob_mean,
            log_prob_graph,
            entropy_graph,
        )

    @staticmethod
    def _decode_distributions(
        logits: torch.Tensor,
        graph: torch.Tensor,
        *,
        actions: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        factorized_levels: Optional[int] = None,
    ):
        if factorized_levels is not None:
            raw0, raw1 = logits.split(factorized_levels, dim=-1)
            lp0 = F.log_softmax(raw0, dim=-1)
            lp1 = F.log_softmax(raw1, dim=-1)
            if actions is None:
                if deterministic:
                    idx0 = lp0.argmax(dim=-1)
                    idx1 = lp1.argmax(dim=-1)
                else:
                    tiny = torch.finfo(logits.dtype).tiny
                    n0 = torch.empty_like(lp0).exponential_().clamp_min(tiny)
                    n1 = torch.empty_like(lp1).exponential_().clamp_min(tiny)
                    idx0 = (lp0 - n0.log()).argmax(dim=-1)
                    idx1 = (lp1 - n1.log()).argmax(dim=-1)
                actions = idx0 + factorized_levels * idx1
            else:
                actions = actions.to(device=logits.device, dtype=torch.int64)
                if actions.shape != logits.shape[:-1]:
                    raise ValueError(
                        f'actions must have shape {tuple(logits.shape[:-1])}, '
                        f'got {tuple(actions.shape)}.'
                    )
                idx0 = actions.remainder(factorized_levels)
                idx1 = actions.div(factorized_levels, rounding_mode='floor')
            g0 = lp0.gather(-1, idx0.unsqueeze(-1)).squeeze(-1)
            g1 = lp1.gather(-1, idx1.unsqueeze(-1)).squeeze(-1)
            gathered = g0 + g1
            fmin = torch.finfo(logits.dtype).min
            ent0 = -(lp0.exp() * lp0.clamp_min(fmin)).sum(dim=-1)
            ent1 = -(lp1.exp() * lp1.clamp_min(fmin)).sum(dim=-1)
            entropies = ent0 + ent1
            joint_logits = (lp1.unsqueeze(-1) + lp0.unsqueeze(-2)).flatten(-2)
        else:
            log_probs = F.log_softmax(logits, dim=-1)
            if actions is None:
                if deterministic:
                    actions = logits.argmax(dim=-1)
                else:
                    exp_noise = torch.empty_like(logits).exponential_().clamp_min(
                        torch.finfo(logits.dtype).tiny
                    )
                    actions = (logits - exp_noise.log()).argmax(dim=-1)
            else:
                actions = actions.to(device=logits.device, dtype=torch.int64)
                if actions.shape != logits.shape[:-1]:
                    raise ValueError(
                        f'actions must have shape {tuple(logits.shape[:-1])}, '
                        f'got {tuple(actions.shape)}.'
                    )
            gathered = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            probs = log_probs.exp()
            safe_log_probs = log_probs.clamp_min(torch.finfo(logits.dtype).min)
            entropies = -(probs * safe_log_probs).sum(dim=-1)
            joint_logits = logits
        log_prob_pan_zoom, log_prob_movement = gathered.unbind(dim=-1)
        log_prob = log_prob_pan_zoom + log_prob_movement
        entropy_pan_zoom, entropy_movement = entropies.unbind(dim=-1)
        entropy = entropy_pan_zoom + entropy_movement
        agents = graph.size(-1)
        if agents > 1:
            diag_sum = graph.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            graph_density = (graph.sum(dim=(-1, -2)) - diag_sum) / (agents * (agents - 1))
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
            joint_logits,
        )

    def forward(
        self,
        observation: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
        *,
        reset_mask: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        gumbel_noise: Optional[torch.Tensor] = None,
        fixed_graph: Optional[torch.Tensor] = None,
        graph_st_grad: bool = True,
        detach_graph_input: bool = False,
    ) -> PolicyOutput:
        (
            next_state,
            next_h,
            graph_features,
            graph,
            message,
            logits,
            value,
            gumbel_noise,
            edge_prob_mean,
            log_prob_graph,
            entropy_graph,
        ) = self._features(
            observation,
            hidden,
            reset_mask,
            gumbel_noise=gumbel_noise,
            deterministic_graph=deterministic,
            fixed_graph=fixed_graph,
            graph_st_grad=graph_st_grad,
            detach_graph_input=detach_graph_input,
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
            joint_logits,
        ) = self._decode_distributions(
            logits, graph, deterministic=deterministic, factorized_levels=self.action_levels
        )
        return PolicyOutput(
            action=action,
            log_prob=log_prob,
            log_prob_pan_zoom=log_prob_pan_zoom,
            log_prob_movement=log_prob_movement,
            entropy=entropy,
            entropy_pan_zoom=entropy_pan_zoom,
            entropy_movement=entropy_movement,
            value=value,
            next_hidden=next_state,
            graph=graph,
            graph_density=graph_density,
            message=message,
            hidden=next_h,
            graph_features=graph_features,
            gumbel_noise=gumbel_noise,
            logits=joint_logits,
            edge_prob_mean=edge_prob_mean,
            log_prob_graph=log_prob_graph,
            entropy_graph=entropy_graph,
        )

    def evaluate_actions(
        self,
        observation: torch.Tensor,
        actions: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
        *,
        reset_mask: Optional[torch.Tensor] = None,
        gumbel_noise: Optional[torch.Tensor] = None,
        fixed_graph: Optional[torch.Tensor] = None,
        graph_st_grad: bool = True,
        detach_graph_input: bool = False,
    ) -> PolicyOutput:
        (
            next_state,
            next_h,
            graph_features,
            graph,
            message,
            logits,
            value,
            gumbel_noise,
            edge_prob_mean,
            log_prob_graph,
            entropy_graph,
        ) = self._features(
            observation,
            hidden,
            reset_mask,
            gumbel_noise=gumbel_noise,
            deterministic_graph=False,
            fixed_graph=fixed_graph,
            graph_st_grad=graph_st_grad,
            detach_graph_input=detach_graph_input,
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
            joint_logits,
        ) = self._decode_distributions(
            logits, graph, actions=actions, factorized_levels=self.action_levels
        )
        return PolicyOutput(
            action=actions,
            log_prob=log_prob,
            log_prob_pan_zoom=log_prob_pan_zoom,
            log_prob_movement=log_prob_movement,
            entropy=entropy,
            entropy_pan_zoom=entropy_pan_zoom,
            entropy_movement=entropy_movement,
            value=value,
            next_hidden=next_state,
            graph=graph,
            graph_density=graph_density,
            message=message,
            hidden=next_h,
            graph_features=graph_features,
            gumbel_noise=gumbel_noise,
            logits=joint_logits,
            edge_prob_mean=edge_prob_mean,
            log_prob_graph=log_prob_graph,
            entropy_graph=entropy_graph,
        )

    def evaluate_actions_sequence(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        initial_hidden: Optional[torch.Tensor] = None,
        *,
        dones: Optional[torch.Tensor] = None,
        gumbel_noise: Optional[torch.Tensor] = None,
        need_expected_grad: bool = True,
        fixed_graph: Optional[torch.Tensor] = None,
        graph_st_grad: bool = True,
        detach_graph_input: bool = False,
    ) -> PolicyOutput:
        """Evaluate a full ``(steps, batch, agents, ...)`` rollout in batched form.

        ``observation_encoder`` runs once across all timesteps, ``nn.GRU`` runs via a fused
        cuDNN kernel over contiguous un-reset spans, and ``gat -> scheduler ->
        message_aggregator -> heads -> distributions`` runs once across ``steps * batch``.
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
            if tuple(hidden.shape) != (batch, agents, self.state_dim):
                raise ValueError(
                    f'initial_hidden must have shape {(batch, agents, self.state_dim)}, '
                    f'got {tuple(hidden.shape)}.'
                )
        init_h, init_mem, init_has_mem = self._unpack_state(hidden)

        step_resets: Optional[torch.Tensor] = None
        if dones is not None and steps > 1:
            step_resets = torch.as_tensor(dones, device=observations.device, dtype=torch.bool)
            if step_resets.ndim == 3:
                step_resets = step_resets.any(dim=-1)
            if step_resets.shape != (steps, batch):
                raise ValueError(
                    f'dones must have shape {(steps, batch)} or {(steps, batch, agents)}, '
                    f'got {tuple(step_resets.shape)}.'
                )

        encoded = self.observation_encoder(observations)
        encoded_steps = encoded.reshape(steps, batch * agents, self.hidden_dim)
        hidden_seq = _run_gru_sequence(
            self.gru,
            encoded_steps,
            init_h,
            batch=batch,
            step_resets=step_resets,
        ).view(steps, batch, agents, self.hidden_dim)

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

        flat_fixed_graph = None
        if fixed_graph is not None:
            fixed_graph = torch.as_tensor(fixed_graph, device=observations.device, dtype=observations.dtype)
            expected_graph_shape = (steps, batch, agents, agents)
            if tuple(fixed_graph.shape) != expected_graph_shape:
                raise ValueError(
                    f'fixed_graph must have shape {expected_graph_shape}, '
                    f'got {tuple(fixed_graph.shape)}.'
                )
            flat_fixed_graph = fixed_graph.reshape(flat_batch, agents, agents)

        graph_features = self.gat(flat_hidden.detach() if detach_graph_input else flat_hidden)
        agent_positions = self._extract_agent_positions(observations)
        flat_pos = (
            agent_positions.reshape(flat_batch, agents, 2)
            if agent_positions is not None
            else None
        )
        edge_geo = (
            self._compute_edge_geometry(
                flat_pos, flat_batch, agents, flat_hidden.device, flat_hidden.dtype
            )
            if self.use_edge_geo
            else None
        )
        graph, flat_noise, edge_prob_mean, log_prob_graph, entropy_graph = self.scheduler(
            graph_features,
            gumbel_noise=flat_noise,
            deterministic=False,
            need_expected_grad=need_expected_grad,
            agent_positions=flat_pos,
            edge_geo=edge_geo,
            fixed_graph=flat_fixed_graph,
            st_grad=graph_st_grad,
            return_edge_dist=True,
        )
        if self.use_comm_memory:
            message, attn_mass = self.message_aggregator(
                flat_hidden, graph, edge_geo=edge_geo, return_attn_mass=True
            )
            graph_seq = graph.view(steps, batch, agents, agents)
            msg_seq = message.view(steps, batch, agents, self.hidden_dim)
            attn_mass_seq = attn_mass.view(steps, batch, agents, 1).to(hidden_seq.dtype)
            has_msg_seq = graph_seq.sum(dim=-1, keepdim=True).clamp(0.0, 1.0).to(hidden_seq.dtype)
            write_gate = torch.sigmoid(
                self.comm_mem_gate(torch.cat((hidden_seq, msg_seq), dim=-1))
            )
            u_decay_seq = attn_mass_seq.detach() * write_gate
            gamma = torch.sigmoid(self.comm_mem_decay).to(hidden_seq.dtype).view(
                1, 1, 1, self.hidden_dim
            )
            a_mem = (1.0 - u_decay_seq) * gamma
            b_mem = write_gate * msg_seq
            a_hm = 1.0 - has_msg_seq
            b_hm = has_msg_seq
            if step_resets is not None and steps > 1:
                keep = (~step_resets[:-1]).to(hidden_seq.dtype).view(steps - 1, batch, 1, 1)
                a_mem = torch.cat((a_mem[:1], a_mem[1:] * keep), dim=0)
                a_hm = torch.cat((a_hm[:1], a_hm[1:] * keep), dim=0)
            b_mem0 = b_mem[:1] + a_mem[:1] * init_mem.unsqueeze(0)
            b_hm0 = b_hm[:1] + a_hm[:1] * init_has_mem.unsqueeze(0)
            if steps > 1:
                b_mem = torch.cat((b_mem0, b_mem[1:]), dim=0)
                b_hm = torch.cat((b_hm0, b_hm[1:]), dim=0)
            else:
                b_mem = b_mem0
                b_hm = b_hm0
            mem_seq = _parallel_linear_scan(a_mem, b_mem)
            has_mem_seq = _parallel_linear_scan(a_hm, b_hm)
            effective_msg = mem_seq.reshape(flat_batch, agents, self.hidden_dim)
            has_msg_override = has_mem_seq.reshape(flat_batch, agents, 1)
            next_state_seq = torch.cat((hidden_seq, mem_seq, has_mem_seq), dim=-1)
        else:
            message = self.message_aggregator(flat_hidden, graph, edge_geo=edge_geo)
            effective_msg = message
            has_msg_override = None
            next_state_seq = hidden_seq
        decision_features = self._fuse_decision_features(
            flat_hidden, effective_msg, graph=graph, has_msg_override=has_msg_override
        )
        logits = torch.stack(
            (self.policy_head(decision_features), self.movement_head(decision_features)), dim=-2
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
            joint_logits,
        ) = self._decode_distributions(
            logits,
            graph,
            actions=actions.reshape(flat_batch, agents, 2),
            factorized_levels=self.action_levels,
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
            next_hidden=next_state_seq,
            graph=graph.view(steps, batch, agents, agents),
            graph_density=graph_density.view(steps, batch),
            message=effective_msg.view(steps, batch, agents, self.hidden_dim),
            hidden=hidden_seq,
            graph_features=graph_features.view(steps, batch, agents, -1),
            gumbel_noise=flat_noise.view(steps, batch, agents * (agents - 1), 2),
            logits=joint_logits.view(steps, batch, agents, 2, self.action_dim),
            edge_prob_mean=edge_prob_mean.view(steps, batch),
            log_prob_graph=log_prob_graph.view(steps, batch, agents * max(agents - 1, 0)),
            entropy_graph=entropy_graph.view(steps, batch, agents * max(agents - 1, 0)),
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
        task_hidden_dim: Optional[int] = None,
        task_mlp_layers: int = 2,
        local_task_critic: bool = False,
    ):
        super().__init__()
        if state_dim <= 0 or observation_dim <= 0 or hidden_dim <= 0:
            raise ValueError('Critic dimensions must be positive.')
        if task_mlp_layers < 1:
            raise ValueError('task_mlp_layers must be at least 1.')
        if task_hidden_dim is not None and task_hidden_dim <= 0:
            raise ValueError('task_hidden_dim must be positive when set.')
        self.state_dim = int(state_dim)
        self.observation_dim = int(observation_dim)
        self.cost_hidden_dim = int(hidden_dim)
        self.hidden_dim = self.cost_hidden_dim
        self.task_hidden_dim = (
            self.cost_hidden_dim if task_hidden_dim is None else int(task_hidden_dim)
        )
        self.task_mlp_layers = int(task_mlp_layers)
        self.local_task_critic = bool(local_task_critic)

        # LayerNorm first: the state pipeline already maps bounded columns to [-1, 1], but
        # counts and goal bits pass through unscaled, and this keeps their magnitude in check.
        task_in_dim = self.observation_dim if self.local_task_critic else self.state_dim
        state_layers: list[nn.Module] = [
            nn.LayerNorm(task_in_dim),
            nn.Linear(task_in_dim, self.task_hidden_dim),
            nn.ReLU(),
        ]
        for _ in range(self.task_mlp_layers - 1):
            state_layers.append(nn.Linear(self.task_hidden_dim, self.task_hidden_dim))
            state_layers.append(nn.ReLU())
        self.state_encoder = nn.Sequential(*state_layers)
        self.task_gru = nn.GRU(self.task_hidden_dim, self.task_hidden_dim)
        if self.local_task_critic:
            # IPPO baseline: decentralized V_task(o_i) sees only local observations.
            self.task_obs_encoder = None
            self.task_fusion = None
        else:
            # Independent per-agent local encoder for V_task(s, o_i): shares ZERO parameters
            # with V_cost so large task gradients can never leak into the safety value branch.
            self.task_obs_encoder = nn.Sequential(
                nn.LayerNorm(self.observation_dim),
                nn.Linear(self.observation_dim, self.cost_hidden_dim),
                nn.ReLU(),
            )
            self.task_fusion = nn.Sequential(
                nn.Linear(self.task_hidden_dim + self.cost_hidden_dim, self.task_hidden_dim),
                nn.ReLU(),
            )
        self.task_head = nn.Linear(self.task_hidden_dim, 1)

        self.observation_encoder = nn.Sequential(
            nn.LayerNorm(self.observation_dim),
            nn.Linear(self.observation_dim, self.cost_hidden_dim),
            nn.ReLU(),
        )
        self.cost_gru = nn.GRU(self.cost_hidden_dim, self.cost_hidden_dim)
        self.cost_head = nn.Linear(self.cost_hidden_dim, 1)

    def initial_hidden(
        self, batch_size: int, agents: int, *, device=None, dtype=None
    ) -> CriticHidden:
        parameter = next(self.parameters())
        device = parameter.device if device is None else device
        dtype = parameter.dtype if dtype is None else dtype
        task_shape = (
            (batch_size, agents, self.task_hidden_dim)
            if self.local_task_critic
            else (batch_size, self.task_hidden_dim)
        )
        return CriticHidden(
            task=torch.zeros(*task_shape, device=device, dtype=dtype),
            cost=torch.zeros(batch_size, agents, self.cost_hidden_dim, device=device, dtype=dtype),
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

        if self.local_task_critic:
            task_input = self.state_encoder(observation).reshape(1, batch * agents, self.task_hidden_dim)
            _, task_next = self.task_gru(
                task_input,
                hidden.task.reshape(1, batch * agents, self.task_hidden_dim),
            )
            task_hidden = task_next.squeeze(0).view(batch, agents, self.task_hidden_dim)
            task_value = self.task_head(task_hidden)
        else:
            _, task_next = self.task_gru(
                self.state_encoder(state).unsqueeze(0),
                hidden.task.unsqueeze(0),
            )
            task_hidden = task_next.squeeze(0)
            task_local = self.task_obs_encoder(observation)
            task_feat = self.task_fusion(
                torch.cat((task_hidden.unsqueeze(1).expand(-1, agents, -1), task_local), dim=-1)
            )
            task_value = self.task_head(task_feat)
        cost_input = self.observation_encoder(observation).reshape(1, batch * agents, self.cost_hidden_dim)
        _, cost_next = self.cost_gru(
            cost_input,
            hidden.cost.reshape(1, batch * agents, self.cost_hidden_dim),
        )
        cost_hidden = cost_next.squeeze(0).view(batch, agents, self.cost_hidden_dim)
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
            expected_task_shape = (
                (batch, agents, self.task_hidden_dim)
                if self.local_task_critic
                else (batch, self.task_hidden_dim)
            )
            if tuple(hidden.task.shape) != expected_task_shape:
                raise ValueError(
                    f'initial task hidden must have shape {expected_task_shape}, '
                    f'got {tuple(hidden.task.shape)}.'
                )
            if tuple(hidden.cost.shape) != (batch, agents, self.cost_hidden_dim):
                raise ValueError(
                    f'initial cost hidden must have shape {(batch, agents, self.cost_hidden_dim)}, '
                    f'got {tuple(hidden.cost.shape)}.'
                )

        step_resets: Optional[torch.Tensor] = None
        if dones is not None and steps > 1:
            step_resets = torch.as_tensor(dones, device=states.device, dtype=torch.bool)
            if step_resets.ndim == 3:
                step_resets = step_resets.any(dim=-1)
            if step_resets.shape != (steps, batch):
                raise ValueError(
                    f'dones must have shape {(steps, batch)} or {(steps, batch, agents)}, '
                    f'got {tuple(step_resets.shape)}.'
                )

        encoded_observations = self.observation_encoder(observations)
        flat_obs = encoded_observations.reshape(steps, batch * agents, self.cost_hidden_dim)
        if self.local_task_critic:
            encoded_task = self.state_encoder(observations).reshape(
                steps, batch * agents, self.task_hidden_dim
            )
            task_seq = _run_gru_sequence(
                self.task_gru,
                encoded_task,
                hidden.task,
                batch=batch,
                step_resets=step_resets,
            ).view(steps, batch, agents, self.task_hidden_dim)
            task_value = self.task_head(task_seq)
        else:
            encoded_states = self.state_encoder(states)
            task_seq = _run_gru_sequence(
                self.task_gru,
                encoded_states,
                hidden.task,
                batch=batch,
                step_resets=step_resets,
            )
            task_local = self.task_obs_encoder(observations)
            task_feat = self.task_fusion(
                torch.cat((task_seq.unsqueeze(2).expand(-1, -1, agents, -1), task_local), dim=-1)
            )
            task_value = self.task_head(task_feat)
        cost_seq = _run_gru_sequence(
            self.cost_gru,
            flat_obs,
            hidden.cost,
            batch=batch,
            step_resets=step_resets,
        ).view(steps, batch, agents, self.cost_hidden_dim)
        cost_value = self.cost_head(cost_seq)
        return CriticOutput(
            value=torch.cat((task_value, cost_value), dim=-1),
            next_hidden=CriticHidden(task=task_seq, cost=cost_seq),
        )
