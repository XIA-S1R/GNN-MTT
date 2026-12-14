from __future__ import annotations

from typing import Optional

import torch

from mate import constants as consts
from mate.env import TorchMultiAgentTracking
from mate.geometry import clip_norm

__all__ = ['TorchGreedyTargetPolicy']


class TorchGreedyTargetPolicy:

    def __init__(self, env: TorchMultiAgentTracking, noise_scale: float = 0.5) -> None:
        self.env = env
        self.noise_scale = float(noise_scale)

        batch, num_t = env.num_envs, env.num_targets
        num_w = consts.NUM_WAREHOUSES
        self.belief_goal_bits = torch.zeros(
            batch, num_t, num_w, dtype=torch.int64, device=env.device
        )
        self.non_empty = torch.ones(batch, num_w, dtype=torch.bool, device=env.device)
        self.prev_noise = torch.zeros(batch, num_t, 2, dtype=env.dtype, device=env.device)
        self.prev_location = torch.zeros(batch, num_t, 2, dtype=env.dtype, device=env.device)

    def reset(self, rows: Optional[torch.Tensor] = None) -> None:

        env = self.env
        if rows is None:
            rows = env._batch_index
        step = env.target_step_size[rows].unsqueeze(-1)
        noise = (2.0 * self._rand(rows.numel(), env.num_targets, 2) - 1.0) * step
        self.prev_noise[rows] = 0.5 * noise
        self.prev_location[rows] = env.target_location[rows]
        self.belief_goal_bits[rows] = env.target_goal_bits[rows]
        self.non_empty[rows] = True

    def _rand(self, *shape) -> torch.Tensor:
        env = self.env

        return torch.rand(shape, generator=env._generator, device=env.device, dtype=env.dtype)


    def act(self) -> torch.Tensor:

        env = self.env
        batch, num_t = env.num_envs, env.num_targets
        num_w = consts.NUM_WAREHOUSES
        step_size = env.target_step_size


        self.non_empty &= ~env.target_empty_bits.any(dim=1)


        env_bits = env.target_goal_bits
        has_cargo = env_bits.any(dim=-1)
        self.belief_goal_bits = torch.where(
            has_cargo.unsqueeze(-1), env_bits, self.belief_goal_bits
        )
        belief_valid = self.belief_goal_bits.any(dim=-1)
        goal_index = (self.belief_goal_bits != 0).to(torch.int64).argmax(dim=-1)
        goal_non_empty = self.non_empty.gather(
            1, goal_index.view(batch, num_t)
        )

        need_new = ~belief_valid | (~has_cargo & ~goal_non_empty)
        any_non_empty = self.non_empty.any(dim=-1, keepdim=True)

        probs = self.non_empty.to(env.dtype) + (~any_non_empty).to(env.dtype)
        new_goal = torch.multinomial(
            probs.repeat_interleave(num_t, dim=0),
            1,
            generator=env._generator,
        ).view(batch, num_t)
        new_bits = torch.nn.functional.one_hot(new_goal, num_w).to(torch.int64)
        chosen = need_new & any_non_empty
        cleared = need_new & ~any_non_empty
        self.belief_goal_bits = torch.where(
            chosen.unsqueeze(-1),
            new_bits,
            torch.where(
                cleared.unsqueeze(-1), torch.zeros_like(new_bits), self.belief_goal_bits
            ),
        )

        belief_valid = self.belief_goal_bits.any(dim=-1)
        goal_index = (self.belief_goal_bits != 0).to(torch.int64).argmax(dim=-1)
        goal_location = env.warehouses[goal_index]
        direction = torch.where(
            belief_valid.unsqueeze(-1),
            goal_location - env.target_location,
            torch.zeros_like(goal_location),
        )
        direction = clip_norm(direction, step_size)

        prev_actual = env.target_location - self.prev_location
        moved = torch.linalg.vector_norm(prev_actual, dim=-1) > 0.2 * step_size
        resample_prob = torch.where(
            moved,
            torch.full_like(step_size, 0.05),
            torch.full_like(step_size, 0.75),
        )
        resample = self._rand(batch, num_t) < resample_prob
        fresh = self.noise_scale * (2.0 * self._rand(batch, num_t, 2) - 1.0) * step_size.unsqueeze(-1)
        noise = torch.where(resample.unsqueeze(-1), fresh, self.prev_noise)

        bound = step_size.unsqueeze(-1)
        action = (direction + noise).clamp(min=-bound, max=bound)

        self.prev_noise = noise
        self.prev_location = env.target_location.clone()
        return action
