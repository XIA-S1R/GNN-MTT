from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from mate import constants as consts
from mate.config import MateConfig
from mate.geometry import normalize_angle

__all__ = ['PlacementResult', 'place_entities', 'init_cargoes']

NUM_CANDIDATES = 64
OVERLAP_TOLERANCE = 1.0 + 1e-6
CAMERA_SPACING_FACTOR = 0.1
WAREHOUSE_OBSTACLE_RADIUS = 0.75 * consts.WAREHOUSE_RADIUS
MAX_CARGO_ROUNDS = 100


@dataclass
class PlacementResult:

    camera_location: torch.Tensor
    camera_orientation: torch.Tensor
    camera_viewing_angle: torch.Tensor
    camera_sight_range: torch.Tensor
    obstacle_location: torch.Tensor
    obstacle_radius: torch.Tensor
    target_location: torch.Tensor


class _PlacedSet:

    def __init__(self, locations: torch.Tensor, radii: torch.Tensor) -> None:
        self.locations = [locations]
        self.radii = [radii]
        self.camera_slices: List[Tuple[int, torch.Tensor]] = []

    def add(self, location: torch.Tensor, radius: torch.Tensor) -> None:
        self.locations.append(location.unsqueeze(1))
        self.radii.append(radius.unsqueeze(1))

    def stacked(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.cat(self.locations, dim=1), torch.cat(self.radii, dim=1)


def _uniform(
    low: torch.Tensor, high: torch.Tensor, shape: Tuple[int, ...], generator: torch.Generator
) -> torch.Tensor:
    noise = torch.rand(shape, generator=generator, device=low.device, dtype=low.dtype)
    return low + noise * (high - low)


def _first_valid(valid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:

    first = valid & (valid.cumsum(dim=1) == 1)
    index = first.to(torch.int64).argmax(dim=1)
    any_valid = valid.any(dim=1)
    fallback = torch.full_like(index, valid.shape[1] - 1)
    return torch.where(any_valid, index, fallback), any_valid


def _overlap_any(
    candidates: torch.Tensor,
    candidate_radius: torch.Tensor,
    placed_locations: torch.Tensor,
    placed_radii: torch.Tensor,
    min_distance: float,
) -> torch.Tensor:

    diff = candidates.unsqueeze(2) - placed_locations.unsqueeze(1)
    dist = torch.linalg.vector_norm(diff, dim=-1)
    threshold = candidate_radius.unsqueeze(-1) + placed_radii.unsqueeze(1) + min_distance
    return (dist * OVERLAP_TOLERANCE < threshold).any(dim=-1)


def _entity_boxes_tensor(
    boxes, permutation: Optional[torch.Tensor], device, dtype
) -> Tuple[torch.Tensor, torch.Tensor]:

    low = torch.tensor(boxes.low, device=device, dtype=dtype)
    high = torch.tensor(boxes.high, device=device, dtype=dtype)
    if permutation is None:
        return low.unsqueeze(0), high.unsqueeze(0)
    batch = permutation.shape[0]
    low = low.unsqueeze(0).expand(batch, -1, -1).gather(1, permutation.unsqueeze(-1).expand(-1, -1, 2))
    high = high.unsqueeze(0).expand(batch, -1, -1).gather(1, permutation.unsqueeze(-1).expand(-1, -1, 2))
    return low, high



def place_entities(
    cfg: MateConfig,
    batch: int,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
    camera_permutation: Optional[torch.Tensor] = None,
    obstacle_permutation: Optional[torch.Tensor] = None,
    target_permutation: Optional[torch.Tensor] = None,
) -> PlacementResult:

    terrain_size = float(cfg.terrain_size)
    warehouses = consts.warehouses(device, dtype, terrain_size=terrain_size).unsqueeze(0).expand(batch, -1, -1)
    warehouse_radii = torch.full(
        (batch, consts.NUM_WAREHOUSES), WAREHOUSE_OBSTACLE_RADIUS, device=device, dtype=dtype
    )
    placed = _PlacedSet(warehouses.contiguous(), warehouse_radii)

    num_cameras, num_obstacles = cfg.num_cameras, cfg.num_obstacles
    min_distance = cfg.target_step_size


    cam_low, cam_high = _entity_boxes_tensor(cfg.camera_boxes, camera_permutation, device, dtype)
    cam_loc = torch.zeros(batch, num_cameras, 2, device=device, dtype=dtype)
    cam_orient = torch.zeros(batch, num_cameras, device=device, dtype=dtype)
    cam_view = torch.zeros(batch, num_cameras, device=device, dtype=dtype)
    cam_sight = torch.zeros(batch, num_cameras, device=device, dtype=dtype)

    num_orientations = max(1, int(360.0 / cfg.camera_rotation_step))
    margin = 1.2 * cfg.camera_radius
    placed_camera_sights: List[torch.Tensor] = []
    placed_camera_index: List[int] = []

    for slot in range(num_cameras):
        low = cam_low[:, slot % cam_low.shape[1], :].unsqueeze(1)
        high = cam_high[:, slot % cam_high.shape[1], :].unsqueeze(1)
        candidates = _uniform(low, high, (batch, NUM_CANDIDATES, 2), generator)
        candidates = candidates.clamp(
            min=-terrain_size + margin, max=terrain_size - margin
        )
        viewing = _uniform(
            torch.tensor(cfg.camera_min_viewing_angle, device=device, dtype=dtype),
            torch.tensor(consts.MAX_CAMERA_VIEWING_ANGLE, device=device, dtype=dtype),
            (batch, NUM_CANDIDATES),
            generator,
        )
        sight = (cfg.camera_area_product / viewing).sqrt()
        orientation = cfg.camera_rotation_step * torch.randint(
            0, num_orientations, (batch, NUM_CANDIDATES), generator=generator, device=device
        ).to(dtype)

        placed_locations, placed_radii = placed.stacked()
        radius = torch.full((batch, NUM_CANDIDATES), cfg.camera_radius, device=device, dtype=dtype)
        invalid = _overlap_any(candidates, radius, placed_locations, placed_radii, min_distance)
        for index, prev_sight in zip(placed_camera_index, placed_camera_sights):
            prev_loc = placed.locations[index].squeeze(1)
            dist = torch.linalg.vector_norm(candidates - prev_loc.unsqueeze(1), dim=-1)
            spacing = CAMERA_SPACING_FACTOR * torch.minimum(sight, prev_sight.unsqueeze(1))
            invalid |= dist < spacing

        index, _ = _first_valid(~invalid)
        gather = index.view(batch, 1, 1).expand(-1, -1, 2)
        cam_loc[:, slot] = candidates.gather(1, gather).squeeze(1)
        cam_orient[:, slot] = normalize_angle(orientation.gather(1, index.unsqueeze(1)).squeeze(1))
        cam_view[:, slot] = viewing.gather(1, index.unsqueeze(1)).squeeze(1)
        cam_sight[:, slot] = sight.gather(1, index.unsqueeze(1)).squeeze(1)

        placed.add(cam_loc[:, slot], torch.full((batch,), cfg.camera_radius, device=device, dtype=dtype))
        placed_camera_index.append(len(placed.locations) - 1)
        placed_camera_sights.append(cam_sight[:, slot])


    obs_low, obs_high = _entity_boxes_tensor(cfg.obstacle_boxes, obstacle_permutation, device, dtype)
    obst_loc = torch.zeros(batch, num_obstacles, 2, device=device, dtype=dtype)
    obst_rad = torch.zeros(batch, num_obstacles, device=device, dtype=dtype)
    radius_low, radius_high = cfg.obstacle_radius_range

    for slot in range(num_obstacles):
        low = obs_low[:, slot % max(1, obs_low.shape[1]), :].unsqueeze(1)
        high = obs_high[:, slot % max(1, obs_high.shape[1]), :].unsqueeze(1)
        radius = _uniform(
            torch.tensor(radius_low, device=device, dtype=dtype),
            torch.tensor(radius_high, device=device, dtype=dtype),
            (batch, NUM_CANDIDATES),
            generator,
        )
        candidates = _uniform(low, high, (batch, NUM_CANDIDATES, 2), generator)
        candidates = torch.minimum(
            torch.maximum(candidates, (-terrain_size + 1.2 * radius).unsqueeze(-1)),
            (terrain_size - 1.2 * radius).unsqueeze(-1),
        )

        placed_locations, placed_radii = placed.stacked()
        invalid = _overlap_any(candidates, radius, placed_locations, placed_radii, min_distance)
        index, any_valid = _first_valid(~invalid)

        gather = index.view(batch, 1, 1).expand(-1, -1, 2)
        obst_loc[:, slot] = candidates.gather(1, gather).squeeze(1)
        chosen_radius = radius.gather(1, index.unsqueeze(1)).squeeze(1)


        obst_rad[:, slot] = torch.where(any_valid, chosen_radius, torch.zeros_like(chosen_radius))

        placed.add(obst_loc[:, slot], obst_rad[:, slot])


    tgt_low, tgt_high = _entity_boxes_tensor(cfg.target_boxes, target_permutation, device, dtype)
    tgt_loc = torch.zeros(batch, cfg.num_targets, 2, device=device, dtype=dtype)

    for slot in range(cfg.num_targets):
        low = tgt_low[:, slot % tgt_low.shape[1], :].unsqueeze(1)
        high = tgt_high[:, slot % tgt_high.shape[1], :].unsqueeze(1)
        candidates = _uniform(low, high, (batch, NUM_CANDIDATES, 2), generator)
        candidates = candidates.clamp(min=-terrain_size, max=terrain_size)

        placed_locations, placed_radii = placed.stacked()
        radius = torch.full((batch, NUM_CANDIDATES), consts.TARGET_RADIUS, device=device, dtype=dtype)
        invalid = _overlap_any(candidates, radius, placed_locations, placed_radii, 0.0)
        index, _ = _first_valid(~invalid)

        gather = index.view(batch, 1, 1).expand(-1, -1, 2)
        tgt_loc[:, slot] = candidates.gather(1, gather).squeeze(1)
        placed.add(tgt_loc[:, slot], torch.zeros(batch, device=device, dtype=dtype))

    return PlacementResult(
        camera_location=cam_loc,
        camera_orientation=cam_orient,
        camera_viewing_angle=cam_view,
        camera_sight_range=cam_sight,
        obstacle_location=obst_loc,
        obstacle_radius=obst_rad,
        target_location=tgt_loc,
    )


def init_cargoes(
    num_cargoes: int,
    num_targets: int,
    batch: int,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:

    num_warehouses = consts.NUM_WAREHOUSES
    num_pairs = num_warehouses * (num_warehouses - 1)
    draws_per_round = num_cargoes * num_targets

    remaining = torch.zeros(
        batch, num_warehouses, num_warehouses, dtype=torch.int64, device=device
    )
    flat = remaining.view(batch, -1)
    active = torch.ones(batch, dtype=torch.bool, device=device)

    for _ in range(MAX_CARGO_ROUNDS):
        if not bool(active.any()):
            break
        draws = torch.randint(
            0, num_pairs, (batch, draws_per_round), generator=generator, device=device
        )
        sender = draws // (num_warehouses - 1)
        offset = draws % (num_warehouses - 1)
        recipient = offset + (offset >= sender).to(torch.int64)
        index = sender * num_warehouses + recipient
        ones = active.to(torch.int64).unsqueeze(1).expand(-1, draws_per_round)
        flat.scatter_add_(1, index, ones)
        active = active & ~(remaining.sum(dim=-1) > 0).all(dim=-1)

    if bool(active.any()):
        rows = remaining.sum(dim=-1) == 0
        sender_index = torch.arange(num_warehouses, device=device)
        recipient_index = (sender_index + 1) % num_warehouses
        fill = torch.zeros_like(remaining)
        fill[:, sender_index, recipient_index] = rows.to(torch.int64)
        remaining += fill * active.view(-1, 1, 1).to(torch.int64)

    return remaining
