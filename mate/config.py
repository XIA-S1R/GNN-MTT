from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

from mate import constants as consts

__all__ = ['ASSETS_DIR', 'DEFAULT_CONFIG_FILE', 'EntityBoxes', 'MateConfig', 'load_config']

ASSETS_DIR = Path(__file__).resolve().parent / 'assets'

DEFAULT_CONFIG_FILE = ASSETS_DIR / 'MATE-8v8-9.yaml'

CAMERA_DEFAULTS = {
    'radius': 40.0,
    'min_viewing_angle': 90.0,
    'max_sight_range': 500.0,
    'safety_sense_range': 400.0,
    'rotation_step': 5.0,
    'zooming_step': 2.5,
}
TARGET_DEFAULTS = {
    'sight_range': 500.0,
    'step_size': 10.0,
}

Box2D = Tuple[Tuple[float, float], Tuple[float, float]]


@dataclass(frozen=True)
class EntityBoxes:

    low: Tuple[Tuple[float, float], ...]
    high: Tuple[Tuple[float, float], ...]

    def __len__(self) -> int:
        return len(self.low)


@dataclass(frozen=True)
class MateConfig:

    name: str
    max_episode_steps: int
    abnormal_probability: float
    checking_step: int
    reward_type: str
    num_cargoes_per_target: int
    high_capacity_target_split: float
    targets_start_with_cargoes: bool
    bounty_factor: float
    shuffle_entities: bool

    camera_boxes: EntityBoxes
    camera_radius: float
    camera_min_viewing_angle: float
    camera_max_sight_range: float
    camera_rotation_step: float
    camera_zooming_step: float
    camera_step_size: float
    camera_safety_sense_range: float

    target_boxes: EntityBoxes
    target_step_size: float
    target_sight_range: float

    obstacle_boxes: EntityBoxes
    obstacle_radius_range: Tuple[float, float]
    obstacle_transmittance: float

    terrain_size: float = consts.TERRAIN_SIZE
    raw: Dict[str, Any] = field(repr=False, default_factory=dict)

    @property
    def terrain_width(self) -> float:
        return 2.0 * self.terrain_size

    @property
    def num_cameras(self) -> int:
        return len(self.camera_boxes)

    @property
    def num_targets(self) -> int:
        return len(self.target_boxes)

    @property
    def num_obstacles(self) -> int:
        return len(self.obstacle_boxes)

    @property
    def num_high_capacity_targets(self) -> int:
        return int(self.num_targets * self.high_capacity_target_split)

    @property
    def camera_area_product(self) -> float:
        return self.camera_min_viewing_angle * self.camera_max_sight_range**2

    @property
    def freight_scale(self) -> float:
        return math.ceil(self.terrain_width / self.target_step_size)


def _read_mapping(config_or_path: Union[Dict[str, Any], str, os.PathLike, None]) -> Dict[str, Any]:
    if config_or_path is None:
        return {}
    if isinstance(config_or_path, Mapping):
        return dict(config_or_path)

    path = Path(config_or_path)
    if not path.exists():
        for candidate in (Path(os.getcwd()) / path, ASSETS_DIR / path):
            if candidate.is_file():
                path = candidate
                break
        else:
            raise ValueError(f'Cannot find the configuration file "{config_or_path}".')

    suffix = path.suffix.lower()
    with open(path, encoding='UTF-8') as file:
        if suffix == '.json':
            return json.load(file)
        if suffix in ('.yaml', '.yml'):
            import yaml

            return yaml.load(file, yaml.SafeLoader)
    raise ValueError(
        f'The configuration should be a dictionary mapping or a path to a readable '
        f'JSON/YAML file. Got {config_or_path!r}.'
    )


def _to_box(random_range: Any) -> Box2D:

    if isinstance(random_range, Mapping):
        low, high = random_range['low'], random_range['high']
    else:
        seq = tuple(float(value) for value in random_range)
        low, high = seq[0::2], seq[1::2]
    low = tuple(float(value) for value in low)
    high = tuple(float(value) for value in high)
    if len(low) != 2 or len(high) != 2:
        raise ValueError(f'Expect a 2D location range. Got {random_range!r}.')
    return low, high


def _entity_boxes(subconfig: Dict[str, Any]) -> EntityBoxes:

    lows, highs = [], []
    for location in subconfig.get('location', ()):
        point = (float(location[0]), float(location[1]))
        lows.append(point)
        highs.append(point)
    for random_range in subconfig.get('location_random_range', ()):
        low, high = _to_box(random_range)
        lows.append(low)
        highs.append(high)
    return EntityBoxes(low=tuple(lows), high=tuple(highs))


def _fill_entity_defaults(subconfig: Dict[str, Any], defaults: Dict[str, float]) -> None:
    for key, default in defaults.items():
        subconfig.setdefault(key, default)
        if not subconfig[key] > 0.0:
            raise ValueError(f'`{key}` must be a positive number. Got {subconfig[key]}.')


def _default_checking_step(
    camera: Dict[str, Any], target: Dict[str, Any], terrain_size: float = consts.TERRAIN_SIZE
) -> int:
    check_length = int(
        math.sqrt(camera['min_viewing_angle'] * camera['max_sight_range'] ** 2 / 180.0)
    )
    return int(
        min(
            1.4 * float(terrain_size) // target['step_size'],
            2 * check_length // target['step_size'],
        )
    )



def load_config(
    config_or_path: Union[Dict[str, Any], str, os.PathLike, None] = None, **kwargs
) -> MateConfig:

    if config_or_path is None and not kwargs:
        config_or_path = DEFAULT_CONFIG_FILE
    config = _read_mapping(config_or_path)
    config.update(kwargs)

    max_episode_steps = int(config.get('max_episode_steps', 10000))
    if max_episode_steps <= 0:
        raise ValueError('`max_episode_steps` must be a positive integer.')

    abnormal_probability = float(config.get('abnormal_probability', 0.5))
    if not 0.0 <= abnormal_probability <= 1.0:
        raise ValueError(
            f'`abnormal_probability` must be between 0 and 1. Got {abnormal_probability}.'
        )

    reward_type = config.get('reward_type', 'dense')
    if reward_type not in ('dense', 'sparse'):
        raise ValueError(f'Invalid reward type {reward_type}.')

    if 'target' not in config:
        raise ValueError('Missing key "target".')
    if 'num_cargoes_per_target' not in config:
        raise ValueError('Missing key "num_cargoes_per_target".')
    num_cargoes_per_target = int(config['num_cargoes_per_target'])
    if num_cargoes_per_target < consts.NUM_WAREHOUSES:
        raise ValueError(
            f'`num_cargoes_per_target` should be no less than {consts.NUM_WAREHOUSES}. '
            f'Got {num_cargoes_per_target}.'
        )

    high_capacity_target_split = float(config.get('high_capacity_target_split', 0.5))
    if not 0.0 <= high_capacity_target_split <= 1.0:
        raise ValueError('`high_capacity_target_split` must be between 0 and 1.')

    bounty_factor = float(config.get('bounty_factor', 1.0))
    if not bounty_factor >= 0.0:
        raise ValueError('`bounty_factor` must be a non-negative number.')

    camera = dict(config.get('camera', {}))
    target = dict(config.get('target', {}))
    obstacle = dict(config.get('obstacle', {}))
    _fill_entity_defaults(camera, CAMERA_DEFAULTS)
    _fill_entity_defaults(target, TARGET_DEFAULTS)
    camera.setdefault('step_size', target['step_size'])
    if not camera['step_size'] > 0.0:
        raise ValueError(f'`camera.step_size` must be a positive number. Got {camera["step_size"]}.')
    safety_sense_range = float(camera['safety_sense_range'])
    if safety_sense_range < 0.0:
        raise ValueError(
            f'`camera.safety_sense_range` must be non-negative. Got {safety_sense_range}.'
        )

    terrain_size = float(config.get('terrain_size', consts.TERRAIN_SIZE))
    if not (terrain_size > 0.0 and terrain_size > consts.WAREHOUSE_RADIUS):
        raise ValueError(
            f'`terrain_size` must exceed WAREHOUSE_RADIUS ({consts.WAREHOUSE_RADIUS}). '
            f'Got {terrain_size}.'
        )
    checking_step = int(
        config.get('checking_step', 0)
        or _default_checking_step(camera, target, terrain_size=terrain_size)
    )
    if checking_step <= 0:
        raise ValueError('`checking_step` must be a positive integer.')

    if 'radius_random_range' in obstacle:
        radius_range = _to_box_radius(obstacle['radius_random_range'])
    elif 'radius' in obstacle:
        radius = float(obstacle['radius'])
        radius_range = (radius, radius)
    else:
        radius_range = (1.0, 1.0)

    target_boxes = _entity_boxes(target)
    if len(target_boxes) == 0:
        raise ValueError('There must be at least one target in the environment.')

    return MateConfig(
        name=str(config.get('name', 'MultiAgentTracking')),
        max_episode_steps=max_episode_steps,
        abnormal_probability=abnormal_probability,
        checking_step=checking_step,
        reward_type=reward_type,
        num_cargoes_per_target=num_cargoes_per_target,
        high_capacity_target_split=high_capacity_target_split,
        targets_start_with_cargoes=bool(config.get('targets_start_with_cargoes', True)),
        bounty_factor=bounty_factor,
        shuffle_entities=bool(config.get('shuffle_entities', True)),
        camera_boxes=_entity_boxes(camera),
        camera_radius=float(camera['radius']),
        camera_min_viewing_angle=float(camera['min_viewing_angle']),
        camera_max_sight_range=float(camera['max_sight_range']),
        camera_rotation_step=float(camera['rotation_step']),
        camera_zooming_step=float(camera['zooming_step']),
        camera_step_size=float(camera['step_size']),
        camera_safety_sense_range=safety_sense_range,
        target_boxes=target_boxes,
        target_step_size=float(target['step_size']),
        target_sight_range=float(target['sight_range']),
        obstacle_boxes=_entity_boxes(obstacle),
        obstacle_radius_range=radius_range,
        obstacle_transmittance=min(max(0.0, float(obstacle.get('transmittance', 0.0))), 1.0),
        terrain_size=terrain_size,
        raw=config,
    )


def _to_box_radius(random_range: Sequence[float]) -> Tuple[float, float]:
    if isinstance(random_range, Mapping):
        return float(random_range['low']), float(random_range['high'])
    seq = tuple(float(value) for value in random_range)
    if len(seq) != 2:
        raise ValueError(f'Expect a scalar radius range. Got {random_range!r}.')
    return seq[0], seq[1]
