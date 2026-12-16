from __future__ import annotations

from typing import Optional, Union

import torch

__all__ = ['discrete_camera_actions']


def discrete_camera_actions(
    actions: torch.Tensor,
    rotation_step: Union[float, torch.Tensor],
    zooming_step: Union[float, torch.Tensor],
    *,
    movement_actions: Optional[torch.Tensor] = None,
    camera_step_size: Union[float, torch.Tensor] = 0.0,
    levels: int = 5,
    dtype: torch.dtype = torch.float32,
    validate: bool = True,
) -> torch.Tensor:
    """Convert discrete pan/zoom and translation actions to the MATE interface.

    Both categorical indices use ``i + levels * j``.  Pan/zoom use ``i`` and
    ``j`` for normalized angular changes; movement uses them for normalized
    x/y displacement.  The environment applies the final vector-norm limit.
    Omitting ``movement_actions`` preserves the original zero-translation API.
    """

    if levels < 2:
        raise ValueError(f'levels must be at least 2, got {levels}.')

    num_actions = levels * levels

    if validate:
        def validate_indices(value: torch.Tensor, name: str) -> torch.Tensor:
            value = torch.as_tensor(value)
            if value.ndim < 1:
                raise ValueError(f'{name} must have at least one dimension.')
            if value.is_floating_point():
                if not torch.all(value == value.round()):
                    raise ValueError(f'{name} must contain integer indices.')
                value = value.round().to(torch.int64)
            else:
                value = value.to(torch.int64)
            if bool((value < 0).any()) or bool((value >= num_actions).any()):
                raise ValueError(f'{name} must be in [0, {num_actions - 1}].')
            return value

        actions = validate_indices(actions, 'actions')
        if movement_actions is None:
            movement_actions = torch.zeros_like(actions)
        else:
            movement_actions = validate_indices(movement_actions, 'movement_actions').to(
                device=actions.device
            )
            if movement_actions.shape != actions.shape:
                raise ValueError(
                    f'movement_actions must have shape {tuple(actions.shape)}, '
                    f'got {tuple(movement_actions.shape)}.'
                )
    else:
        actions = actions.to(torch.int64)
        if movement_actions is None:
            movement_actions = torch.zeros_like(actions)
        else:
            movement_actions = movement_actions.to(device=actions.device, dtype=torch.int64)

    index_pan = actions.remainder(levels)
    index_zoom = actions.div(levels, rounding_mode='floor')
    index_x = movement_actions.remainder(levels)
    index_y = movement_actions.div(levels, rounding_mode='floor')
    inv_scale = 2.0 / float(levels - 1)
    pan = index_pan.to(dtype) * inv_scale - 1.0
    zoom = index_zoom.to(dtype) * inv_scale - 1.0
    move_x = index_x.to(dtype) * inv_scale - 1.0
    move_y = index_y.to(dtype) * inv_scale - 1.0

    if isinstance(rotation_step, torch.Tensor):
        rotation_step = rotation_step.to(device=actions.device, dtype=dtype)
    if isinstance(zooming_step, torch.Tensor):
        zooming_step = zooming_step.to(device=actions.device, dtype=dtype)
    if isinstance(camera_step_size, torch.Tensor):
        camera_step_size = camera_step_size.to(device=actions.device, dtype=dtype)
    return torch.stack(
        (
            pan * rotation_step,
            zoom * zooming_step,
            move_x * camera_step_size,
            move_y * camera_step_size,
        ),
        dim=-1,
    )
