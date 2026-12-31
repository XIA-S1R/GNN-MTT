from __future__ import annotations

from typing import Dict, Tuple

import torch

__all__ = [
    'TERRAIN_SIZE',
    'TERRAIN_WIDTH',
    'WAREHOUSE_RADIUS',
    'NUM_WAREHOUSES',
    'MAX_CAMERA_VIEWING_ANGLE',
    'TARGET_RADIUS',
    'PRESERVED_DIM',
    'CAMERA_STATE_DIM_PUBLIC',
    'CAMERA_STATE_DIM_PRIVATE',
    'TARGET_STATE_DIM_PUBLIC',
    'TARGET_STATE_DIM_PRIVATE',
    'OBSTACLE_STATE_DIM',
    'CAMERA_ACTION_DIM',
    'TARGET_ACTION_DIM',
    'warehouses',
    'camera_observation_dim',
    'target_observation_dim',
    'camera_observation_indices',
    'target_observation_indices',
    'camera_observation_bounds',
    'target_observation_bounds',
    'state_dim',
    'state_bounds',
    'camera_coordinate_mask',
    'target_coordinate_mask',
]

TERRAIN_SIZE = 1000.0

TERRAIN_WIDTH = 2.0 * TERRAIN_SIZE

WAREHOUSE_RADIUS = 0.075 * TERRAIN_SIZE

NUM_WAREHOUSES = 4

MAX_CAMERA_VIEWING_ANGLE = 180.0

TARGET_RADIUS = 0.0

PRESERVED_DIM = 3 + 1 + 2 * NUM_WAREHOUSES + 1
CAMERA_STATE_DIM_PUBLIC = 6
CAMERA_STATE_DIM_PRIVATE = 10
TARGET_STATE_DIM_PUBLIC = 6
TARGET_STATE_DIM_PRIVATE = TARGET_STATE_DIM_PUBLIC + 2 + 2 * NUM_WAREHOUSES
OBSTACLE_STATE_DIM = 3
CAMERA_ACTION_DIM = 4
TARGET_ACTION_DIM = 2

_WAREHOUSE_SIGNS = ((+1.0, +1.0), (-1.0, +1.0), (+1.0, -1.0), (-1.0, -1.0))

_INF = float('inf')


def warehouses(
    device: torch.device = None,
    dtype: torch.dtype = torch.float32,
    terrain_size: float = TERRAIN_SIZE,
) -> torch.Tensor:

    signs = torch.tensor(_WAREHOUSE_SIGNS, device=device, dtype=dtype)
    return (float(terrain_size) - WAREHOUSE_RADIUS) * signs


def camera_observation_dim(num_cameras: int, num_targets: int, num_obstacles: int) -> int:

    return (
        PRESERVED_DIM
        + CAMERA_STATE_DIM_PRIVATE
        + num_targets * (TARGET_STATE_DIM_PUBLIC + 1)
        + num_obstacles * (OBSTACLE_STATE_DIM + 1)
        + num_cameras * (CAMERA_STATE_DIM_PUBLIC + 1)
    )


def target_observation_dim(num_cameras: int, num_targets: int, num_obstacles: int) -> int:

    return (
        PRESERVED_DIM
        + TARGET_STATE_DIM_PRIVATE
        + num_cameras * (CAMERA_STATE_DIM_PUBLIC + 1)
        + num_obstacles * (OBSTACLE_STATE_DIM + 1)
        + num_targets * (TARGET_STATE_DIM_PUBLIC + 1)
    )


def camera_observation_indices(
    num_cameras: int, num_targets: int, num_obstacles: int
) -> Tuple[int, ...]:

    sizes = (
        PRESERVED_DIM,
        CAMERA_STATE_DIM_PRIVATE,
        num_targets * (TARGET_STATE_DIM_PUBLIC + 1),
        num_obstacles * (OBSTACLE_STATE_DIM + 1),
        num_cameras * (CAMERA_STATE_DIM_PUBLIC + 1),
    )
    indices = [0]
    for size in sizes:
        indices.append(indices[-1] + size)
    return tuple(indices)


def target_observation_indices(
    num_cameras: int, num_targets: int, num_obstacles: int
) -> Tuple[int, ...]:

    sizes = (
        PRESERVED_DIM,
        TARGET_STATE_DIM_PRIVATE,
        num_cameras * (CAMERA_STATE_DIM_PUBLIC + 1),
        num_obstacles * (OBSTACLE_STATE_DIM + 1),
        num_targets * (TARGET_STATE_DIM_PUBLIC + 1),
    )
    indices = [0]
    for size in sizes:
        indices.append(indices[-1] + size)
    return tuple(indices)


def _preserved_bounds(terrain_size: float = TERRAIN_SIZE) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    ts = float(terrain_size)
    low = (0.0,) * 4 + (-2.0 * ts,) * (2 * NUM_WAREHOUSES) + (0.0,)
    high = (_INF,) * 4 + (+2.0 * ts,) * (2 * NUM_WAREHOUSES) + (ts,)
    return low, high


def _camera_public_bounds(terrain_size: float = TERRAIN_SIZE) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    ts = float(terrain_size)
    tw = 2.0 * ts
    low = (-tw, -tw, 0.0, -tw, -tw, 0.0)
    high = (
        tw,
        tw,
        ts,
        tw,
        tw,
        MAX_CAMERA_VIEWING_ANGLE,
    )
    return low, high


def _camera_private_bounds(terrain_size: float = TERRAIN_SIZE) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    ts = float(terrain_size)
    tw = 2.0 * ts
    pub_low, pub_high = _camera_public_bounds(ts)
    low = pub_low + (0.0, 0.0, 0.0, 0.0)
    high = pub_high + (
        tw,
        MAX_CAMERA_VIEWING_ANGLE,
        MAX_CAMERA_VIEWING_ANGLE,
        tw,
    )
    return low, high


def _target_public_bounds(terrain_size: float = TERRAIN_SIZE) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    tw = 2.0 * float(terrain_size)
    low = (-tw, -tw, 0.0, -1.0, -1.0, 0.0)
    high = (tw, tw, tw, 1.0, 1.0, 1.0)
    return low, high


def _target_private_bounds(terrain_size: float = TERRAIN_SIZE) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    ts = float(terrain_size)
    tw = 2.0 * ts
    pub_low, pub_high = _target_public_bounds(ts)
    low = pub_low + (0.0, 1.0) + (0.0,) * NUM_WAREHOUSES + (-1.0,) * NUM_WAREHOUSES
    high = pub_high + (tw, 2.0) + (_INF,) * NUM_WAREHOUSES + (1.0,) * NUM_WAREHOUSES
    return low, high


def _obstacle_bounds(terrain_size: float = TERRAIN_SIZE) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    ts = float(terrain_size)
    tw = 2.0 * ts
    low = (-tw, -tw, 0.0)
    high = (tw, tw, ts)
    return low, high


def _flagged(bounds: Tuple[Tuple[float, ...], Tuple[float, ...]], reps: int):
    low, high = bounds
    return (low + (-1.0,)) * reps, (high + (1.0,)) * reps


def state_dim(num_cameras: int, num_targets: int, num_obstacles: int) -> int:
    """Width of ``TorchMultiAgentTracking.state()``.

    The global state keeps every camera / target / obstacle, but drops the per-entity flag
    column that observations carry (an entity that exists in the state is real by definition).
    Order matches ``state()``: preserved + cameras + targets + obstacles.
    """

    return (
        PRESERVED_DIM
        + num_cameras * CAMERA_STATE_DIM_PRIVATE
        + num_targets * TARGET_STATE_DIM_PRIVATE
        + num_obstacles * OBSTACLE_STATE_DIM
    )


def state_bounds(
    num_cameras: int,
    num_targets: int,
    num_obstacles: int,
    device: torch.device = None,
    dtype: torch.dtype = torch.float32,
    terrain_size: float = TERRAIN_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Physical bounds of ``state()``, laid out exactly like the concatenation in the env.

    Unlike the observation bounds there is no flag column and no relative re-centring: the
    state is already expressed in the absolute world frame, so only shift + scale is needed.
    Columns whose upper bound is ``inf`` (entity counts, target goal bits) fall into the
    ``shift_only`` branch of ``StatePipeline`` and are passed through unscaled.
    """

    ts = float(terrain_size)
    parts_low: Tuple[float, ...] = ()
    parts_high: Tuple[float, ...] = ()
    for bounds, reps in (
        (_preserved_bounds(ts), 1),
        (_camera_private_bounds(ts), num_cameras),
        (_target_private_bounds(ts), num_targets),
        (_obstacle_bounds(ts), num_obstacles),
    ):
        low, high = bounds
        parts_low += low * reps
        parts_high += high * reps
    return (
        torch.tensor(parts_low, device=device, dtype=dtype),
        torch.tensor(parts_high, device=device, dtype=dtype),
    )


def camera_observation_bounds(
    num_cameras: int,
    num_targets: int,
    num_obstacles: int,
    device: torch.device = None,
    dtype: torch.dtype = torch.float32,
    terrain_size: float = TERRAIN_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor]:

    ts = float(terrain_size)
    parts_low: Tuple[float, ...] = ()
    parts_high: Tuple[float, ...] = ()
    for bounds, reps in (
        (_preserved_bounds(ts), 1),
        (_camera_private_bounds(ts), 1),
    ):
        parts_low += bounds[0] * reps
        parts_high += bounds[1] * reps
    for bounds, reps in (
        (_target_public_bounds(ts), num_targets),
        (_obstacle_bounds(ts), num_obstacles),
        (_camera_public_bounds(ts), num_cameras),
    ):
        low, high = _flagged(bounds, reps)
        parts_low += low
        parts_high += high
    return (
        torch.tensor(parts_low, device=device, dtype=dtype),
        torch.tensor(parts_high, device=device, dtype=dtype),
    )


def target_observation_bounds(
    num_cameras: int,
    num_targets: int,
    num_obstacles: int,
    device: torch.device = None,
    dtype: torch.dtype = torch.float32,
    terrain_size: float = TERRAIN_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor]:

    ts = float(terrain_size)
    parts_low: Tuple[float, ...] = ()
    parts_high: Tuple[float, ...] = ()
    for bounds in (_preserved_bounds(ts), _target_private_bounds(ts)):
        parts_low += bounds[0]
        parts_high += bounds[1]
    for bounds, reps in (
        (_camera_public_bounds(ts), num_cameras),
        (_obstacle_bounds(ts), num_obstacles),
        (_target_public_bounds(ts), num_targets),
    ):
        low, high = _flagged(bounds, reps)
        parts_low += low
        parts_high += high
    return (
        torch.tensor(parts_low, device=device, dtype=dtype),
        torch.tensor(parts_high, device=device, dtype=dtype),
    )


def _coordinate_mask(
    self_dim: int,
    blocks: Tuple[Tuple[int, int], ...],
    device: torch.device = None,
) -> torch.Tensor:

    preserved = torch.zeros(PRESERVED_DIM, dtype=torch.bool, device=device)
    preserved[-1 - 2 * NUM_WAREHOUSES : -1] = True

    parts = [preserved, torch.zeros(self_dim, dtype=torch.bool, device=device)]
    for state_dim, reps in blocks:
        block = torch.zeros(state_dim + 1, dtype=torch.bool, device=device)
        block[:2] = True
        parts.append(block.repeat(reps))
    return torch.cat(parts)


def camera_coordinate_mask(
    num_cameras: int, num_targets: int, num_obstacles: int, device: torch.device = None
) -> torch.Tensor:

    return _coordinate_mask(
        CAMERA_STATE_DIM_PRIVATE,
        (
            (TARGET_STATE_DIM_PUBLIC, num_targets),
            (OBSTACLE_STATE_DIM, num_obstacles),
            (CAMERA_STATE_DIM_PUBLIC, num_cameras),
        ),
        device=device,
    )


def target_coordinate_mask(
    num_cameras: int, num_targets: int, num_obstacles: int, device: torch.device = None
) -> torch.Tensor:

    return _coordinate_mask(
        TARGET_STATE_DIM_PRIVATE,
        (
            (CAMERA_STATE_DIM_PUBLIC, num_cameras),
            (OBSTACLE_STATE_DIM, num_obstacles),
            (TARGET_STATE_DIM_PUBLIC, num_targets),
        ),
        device=device,
    )


def observation_slices(
    team: str, num_cameras: int, num_targets: int, num_obstacles: int
) -> Dict[str, slice]:

    if team == 'camera':
        indices = camera_observation_indices(num_cameras, num_targets, num_obstacles)
        opponent_dim, teammate_dim = TARGET_STATE_DIM_PUBLIC, CAMERA_STATE_DIM_PUBLIC
    elif team == 'target':
        indices = target_observation_indices(num_cameras, num_targets, num_obstacles)
        opponent_dim, teammate_dim = CAMERA_STATE_DIM_PUBLIC, TARGET_STATE_DIM_PUBLIC
    else:
        raise ValueError(f'Unknown team {team!r}. Expect "camera" or "target".')

    return {
        'preserved_data': slice(indices[0], indices[1]),
        'self_state': slice(indices[1], indices[2]),
        'opponent_states_with_mask': slice(indices[2], indices[3]),
        'opponent_mask': slice(indices[2] + opponent_dim, indices[3], opponent_dim + 1),
        'obstacle_states_with_mask': slice(indices[3], indices[4]),
        'obstacle_mask': slice(indices[3] + OBSTACLE_STATE_DIM, indices[4], OBSTACLE_STATE_DIM + 1),
        'teammate_states_with_mask': slice(indices[4], indices[5]),
        'teammate_mask': slice(indices[4] + teammate_dim, indices[5], teammate_dim + 1),
    }
