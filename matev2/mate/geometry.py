from __future__ import annotations

import math
from typing import Optional

import torch

__all__ = [
    'normalize_angle',
    'polar2cartesian_deg',
    'arctan2_deg',
    'clip_norm',
    'occluded_ray_length',
    'camera_visibility',
    'obstruct_steps',
]

_EPS = 1e-12
_RAD2DEG = 180.0 / math.pi
_DEG2RAD = math.pi / 180.0


def normalize_angle(angle: torch.Tensor) -> torch.Tensor:

    return torch.remainder(angle + 180.0, 360.0) - 180.0


def arctan2_deg(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:

    return torch.atan2(y, x) * _RAD2DEG


def polar2cartesian_deg(rho: torch.Tensor, phi_deg: torch.Tensor) -> torch.Tensor:

    phi = phi_deg * _DEG2RAD
    return torch.stack([rho * torch.cos(phi), rho * torch.sin(phi)], dim=-1)


def clip_norm(vectors: torch.Tensor, max_norm: torch.Tensor) -> torch.Tensor:

    norm = torch.linalg.vector_norm(vectors, dim=-1)
    scale = torch.where(norm > max_norm, max_norm / norm.clamp_min(_EPS), torch.ones_like(norm))
    return vectors * scale.unsqueeze(-1)


def occluded_ray_length(
    origins: torch.Tensor,
    directions: torch.Tensor,
    circle_centers: torch.Tensor,
    circle_radii: torch.Tensor,
    max_length: float,
) -> torch.Tensor:

    num_obstacles = circle_centers.shape[1]
    shape = directions.shape[:-1]
    if num_obstacles == 0:
        return torch.full(shape, max_length, device=origins.device, dtype=origins.dtype)

    rel = circle_centers.unsqueeze(1) - origins.unsqueeze(2)
    center_dist = torch.linalg.vector_norm(rel, dim=-1)
    inner = torch.einsum('bcnd,bcod->bcno', directions, rel)

    center_dist = center_dist.unsqueeze(2)
    radii = circle_radii.unsqueeze(1).unsqueeze(2)


    perp_sq = (center_dist**2 - inner**2).clamp_min(0.0)
    half_chord = (radii**2 - perp_sq).clamp_min(0.0).sqrt()
    entry = (inner - half_chord).clamp_min(0.0)

    blocking = (
        (inner >= 0.0)
        & (radii**2 > perp_sq)
        & (center_dist >= radii)
        & (center_dist < max_length + radii)
    )
    lengths = torch.where(blocking, entry, torch.full_like(entry, max_length))
    lengths = lengths.amin(dim=-1).clamp(max=max_length)


    inside = (center_dist < radii).any(dim=-1)
    return torch.where(inside, torch.zeros_like(lengths), lengths)



def camera_visibility(
    camera_locations: torch.Tensor,
    camera_orientations: torch.Tensor,
    camera_viewing_angles: torch.Tensor,
    camera_sight_ranges: torch.Tensor,
    points: torch.Tensor,
    obstacle_locations: torch.Tensor,
    obstacle_radii: torch.Tensor,
    max_sight_range: float,
    see_through: Optional[torch.Tensor] = None,
) -> torch.Tensor:

    rel = points.unsqueeze(1) - camera_locations.unsqueeze(2)
    distance = torch.linalg.vector_norm(rel, dim=-1)
    in_range = distance <= camera_sight_ranges.unsqueeze(-1)

    angles = arctan2_deg(rel[..., 1], rel[..., 0])
    relative_angle = normalize_angle(camera_orientations.unsqueeze(-1) - angles).abs()
    in_fov = 2.0 * relative_angle <= camera_viewing_angles.unsqueeze(-1)

    directions = rel / distance.clamp_min(_EPS).unsqueeze(-1)
    ray_lengths = occluded_ray_length(
        camera_locations, directions, obstacle_locations, obstacle_radii, max_sight_range
    )
    unoccluded = distance <= ray_lengths * (1.0 + 1e-6)

    visible = in_range & in_fov
    if see_through is not None:
        return visible & (see_through | unoccluded)
    return visible & unoccluded


def _obstruct_steps_sequential(
    origins: torch.Tensor,
    steps: torch.Tensor,
    circle_centers: torch.Tensor,
    circle_radii: torch.Tensor,
) -> torch.Tensor:
    for k in range(circle_centers.shape[1]):
        center = circle_centers[:, k, :].unsqueeze(1)
        radius = circle_radii[:, k].unsqueeze(1)

        rel = center - origins
        center_dist = torch.linalg.vector_norm(rel, dim=-1)
        norm = torch.linalg.vector_norm(steps, dim=-1)

        inside = center_dist < radius

        inner = (rel * steps).sum(dim=-1)
        cos = (inner / (center_dist * norm).clamp_min(_EPS)).clamp(max=1.0)
        perp = center_dist * (1.0 - cos**2).clamp_min(0.0).sqrt()
        half_chord = (radius**2 - perp**2).clamp_min(0.0).sqrt()
        new_norm = (center_dist * cos - half_chord).clamp_min(0.0)

        apply = (
            ~inside
            & (norm > 0.0)
            & (inner >= 0.0)
            & (center_dist < norm + radius)
            & (radius > perp)
            & (new_norm < norm)
        )

        truncated = steps * (new_norm / norm.clamp_min(_EPS)).unsqueeze(-1)
        radius_vec = origins + truncated - center
        tangential = radius_vec * ((norm - new_norm) * half_chord / radius.clamp_min(_EPS) ** 2).unsqueeze(-1)
        adjusted = steps + tangential

        steps = torch.where(
            apply.unsqueeze(-1), adjusted, torch.where(inside.unsqueeze(-1), -steps, steps)
        )
    return steps


def obstruct_steps(
    origins: torch.Tensor,
    steps: torch.Tensor,
    circle_centers: torch.Tensor,
    circle_radii: torch.Tensor,
) -> torch.Tensor:
    if circle_centers.shape[1] == 0:
        return steps

    rel = circle_centers.unsqueeze(1) - origins.unsqueeze(2)
    center_dist = torch.linalg.vector_norm(rel, dim=-1)
    norm = torch.linalg.vector_norm(steps, dim=-1, keepdim=True)
    radius = circle_radii.unsqueeze(1)

    inside = center_dist < radius
    inner = (rel * steps.unsqueeze(2)).sum(dim=-1)
    cos = (inner / (center_dist * norm).clamp_min(_EPS)).clamp(max=1.0)
    perp = center_dist * (1.0 - cos.square()).clamp_min(0.0).sqrt()
    half_chord = (radius.square() - perp.square()).clamp_min(0.0).sqrt()
    new_norm = (center_dist * cos - half_chord).clamp_min(0.0)

    apply = (
        ~inside
        & (norm > 0.0)
        & (inner >= 0.0)
        & (center_dist < norm + radius)
        & (radius > perp)
        & (new_norm < norm)
    )
    active = inside | apply
    hit_count = active.sum(dim=-1)
    if bool((hit_count > 1).any()):
        return _obstruct_steps_sequential(origins, steps, circle_centers, circle_radii)

    batch, num_points, _ = origins.shape
    first_idx = active.to(torch.int64).argmax(dim=-1)
    b_idx = torch.arange(batch, device=origins.device).unsqueeze(1)
    p_idx = torch.arange(num_points, device=origins.device).unsqueeze(0)

    w_inside = inside[b_idx, p_idx, first_idx]
    w_apply = apply[b_idx, p_idx, first_idx]
    w_center = circle_centers[b_idx, first_idx]
    w_radius = circle_radii[b_idx, first_idx]
    w_new_norm = new_norm[b_idx, p_idx, first_idx]
    w_half_chord = half_chord[b_idx, p_idx, first_idx]

    norm_s = norm.squeeze(-1)
    truncated = steps * (w_new_norm / norm_s.clamp_min(_EPS)).unsqueeze(-1)
    radius_vec = origins + truncated - w_center
    tangential = radius_vec * (
        (norm_s - w_new_norm) * w_half_chord / w_radius.clamp_min(_EPS).square()
    ).unsqueeze(-1)
    adjusted = steps + tangential
    return torch.where(
        w_apply.unsqueeze(-1),
        adjusted,
        torch.where(w_inside.unsqueeze(-1), -steps, steps),
    )
