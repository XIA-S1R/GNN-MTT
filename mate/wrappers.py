from __future__ import annotations

import math
from typing import Dict

import torch

from mate import constants as consts

__all__ = [
    'target_discrete_grid',
    'ObservationPipeline',
    'StatePipeline',
    'AuxiliaryCameraRewards',
]


def _base_grid(levels: int, device, dtype) -> torch.Tensor:

    if levels < 3 or levels % 2 == 0:
        raise ValueError(
            f'The discrete level must be an odd number that not less than 3. Got {levels}.'
        )
    lin = torch.linspace(-1.0, 1.0, levels, device=device, dtype=dtype)
    index = torch.arange(levels * levels, device=device)
    return torch.stack([lin[index % levels], lin[index // levels]], dim=-1)


def target_discrete_grid(levels: int, device=None, dtype=torch.float32) -> torch.Tensor:

    grid = _base_grid(levels, device, dtype)
    angle = torch.atan2(grid[..., 1], grid[..., 0])
    bound = 1.0 / torch.cos(math.pi * ((angle / math.pi + 0.25) % 0.5 - 0.25))
    return grid / bound.unsqueeze(-1)


class ObservationPipeline:

    def __init__(
        self,
        team: str,
        num_cameras: int,
        num_targets: int,
        num_obstacles: int,
        device=None,
        dtype: torch.dtype = torch.float32,
        relative: bool = True,
        rescale: bool = True,
        terrain_size: float = consts.TERRAIN_SIZE,
    ) -> None:
        self.relative = relative
        self.rescale = rescale
        self.terrain_size = float(terrain_size)

        if team == 'camera':
            low, high = consts.camera_observation_bounds(
                num_cameras, num_targets, num_obstacles, device, dtype, terrain_size=self.terrain_size
            )
            indices = consts.camera_observation_indices(num_cameras, num_targets, num_obstacles)
            blocks = (
                (consts.TARGET_STATE_DIM_PUBLIC, num_targets),
                (consts.OBSTACLE_STATE_DIM, num_obstacles),
                (consts.CAMERA_STATE_DIM_PUBLIC, num_cameras),
            )
        elif team == 'target':
            low, high = consts.target_observation_bounds(
                num_cameras, num_targets, num_obstacles, device, dtype, terrain_size=self.terrain_size
            )
            indices = consts.target_observation_indices(num_cameras, num_targets, num_obstacles)
            blocks = (
                (consts.CAMERA_STATE_DIM_PUBLIC, num_cameras),
                (consts.OBSTACLE_STATE_DIM, num_obstacles),
                (consts.TARGET_STATE_DIM_PUBLIC, num_targets),
            )
        else:
            raise ValueError(f'Unknown team {team!r}.')

        self.low, self.high = low, high
        bounded_below = torch.isfinite(low)
        bounded_above = torch.isfinite(high)
        self.full_scale = bounded_below & bounded_above & (high > low)
        self.shift_only = bounded_below & ~self.full_scale
        self.scale = torch.where(
            self.full_scale, 2.0 / (high - low).clamp_min(1e-12), torch.zeros_like(low)
        )



        preserved_x = [4 + 2 * w for w in range(consts.NUM_WAREHOUSES)]
        entity_x, flag_positions = [], []
        offset = indices[2]
        for state_dim, reps in blocks:
            for _ in range(reps):
                entity_x.append(offset)
                flag_positions.append(offset + state_dim)
                offset += state_dim + 1

        x_positions = preserved_x + entity_x
        self.x_index = torch.tensor(x_positions, device=device, dtype=torch.int64)
        self.y_index = self.x_index + 1
        self.flag_index = torch.tensor(flag_positions, device=device, dtype=torch.int64)
        self.num_preserved_pairs = len(preserved_x)

    def __call__(self, observation: torch.Tensor) -> torch.Tensor:

        out = observation.clone()
        if self.relative:
            origin_x = observation[..., consts.PRESERVED_DIM]
            origin_y = observation[..., consts.PRESERVED_DIM + 1]
            gates = observation[..., self.flag_index]
            ones = torch.ones_like(gates[..., :1]).expand(
                *gates.shape[:-1], self.num_preserved_pairs
            )
            gates = torch.cat([ones, gates], dim=-1)
            out[..., self.x_index] = observation[..., self.x_index] - origin_x.unsqueeze(-1) * gates
            out[..., self.y_index] = observation[..., self.y_index] - origin_y.unsqueeze(-1) * gates
        if self.rescale:
            shifted = out - self.low
            scaled = shifted * self.scale - 1.0
            out = torch.where(
                self.full_scale, scaled, torch.where(self.shift_only, shifted, out)
            )
        return out


class StatePipeline:

    def __init__(
        self,
        num_cameras: int,
        num_targets: int,
        num_obstacles: int,
        device=None,
        dtype: torch.dtype = torch.float32,
        rescale: bool = True,
        terrain_size: float = consts.TERRAIN_SIZE,
    ) -> None:
        self.terrain_size = float(terrain_size)
        low, high = consts.state_bounds(
            num_cameras, num_targets, num_obstacles, device, dtype, terrain_size=self.terrain_size
        )
        self.low, self.high = low, high
        self.rescale = rescale
        bounded_below = torch.isfinite(low)
        bounded_above = torch.isfinite(high)
        self.full_scale = bounded_below & bounded_above & (high > low)
        self.shift_only = bounded_below & ~self.full_scale
        self.scale = torch.where(
            self.full_scale, 2.0 / (high - low).clamp_min(1e-12), torch.zeros_like(low)
        )

    def __call__(self, state: torch.Tensor) -> torch.Tensor:

        if not self.rescale:
            return state
        shifted = state - self.low
        scaled = shifted * self.scale - 1.0
        return torch.where(
            self.full_scale, scaled, torch.where(self.shift_only, shifted, state)
        )


class AuxiliaryCameraRewards:

    SUPPORTED_KEYS = ('raw_reward', 'mean_coverage_rate', 'instant_coverage_rate', 'success_rate', 'baseline')
    REDUCTIONS = ('mean', 'sum', 'max', 'min', 'none')

    def __init__(self, coefficients: Dict[str, float], reduction: str = 'none') -> None:
        unknown = set(coefficients) - set(self.SUPPORTED_KEYS)
        if unknown:
            raise ValueError(f'Unsupported auxiliary reward keys: {sorted(unknown)}.')
        if reduction not in self.REDUCTIONS:
            raise ValueError(f'Invalid reduction {reduction!r}.')
        self.coefficients = {key: float(value) for key, value in coefficients.items()}
        self.reduction = reduction

    def __call__(
        self, raw_reward: torch.Tensor, num_cameras: int, info: Dict[str, torch.Tensor]
    ) -> torch.Tensor:

        values = {
            'raw_reward': raw_reward,
            'mean_coverage_rate': info['mean_coverage_rate'],
            'instant_coverage_rate': info['instant_coverage_rate'],
            'success_rate': info['success_rate'],
            'baseline': torch.ones_like(raw_reward),
        }
        total = torch.zeros_like(raw_reward)
        for key, coefficient in self.coefficients.items():
            total = total + coefficient * values[key]
        rewards = total.unsqueeze(-1).expand(-1, num_cameras)

        if self.reduction == 'none':
            return rewards
        reducer = {
            'mean': torch.mean,
            'sum': torch.sum,
            'max': lambda x, dim: torch.max(x, dim=dim).values,
            'min': lambda x, dim: torch.min(x, dim=dim).values,
        }[self.reduction]
        shared = reducer(rewards, dim=-1)
        return shared.unsqueeze(-1).expand(-1, num_cameras)
