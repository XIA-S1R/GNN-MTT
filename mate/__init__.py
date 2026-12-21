from __future__ import annotations

import re
from typing import Any, Dict, Union

from mate import constants
from mate.config import ASSETS_DIR, DEFAULT_CONFIG_FILE, MateConfig, load_config
from mate.env import TorchMultiAgentTracking
from mate.greedy import TorchGreedyTargetPolicy
from mate.multicamera import TorchMultiCamera
from mate.version import __version__
from mate.wrappers import (
    AuxiliaryCameraRewards,
    ObservationPipeline,
    target_discrete_grid,
)

__all__ = [
    'ASSETS_DIR',
    'DEFAULT_CONFIG_FILE',
    'MateConfig',
    'load_config',
    'TorchMultiAgentTracking',
    'TorchMultiCamera',
    'TorchGreedyTargetPolicy',
    'ObservationPipeline',
    'AuxiliaryCameraRewards',
    'target_discrete_grid',
    'constants',
    '__version__',
    'make',
]

_ENV_ID_PATTERN = re.compile(r'^(?P<kind>MultiCamera|MATE|MultiAgentTracking)(-(?P<variant>\d+v\d+-\d+))?-v0$')


def make(
    id_or_config: Union[str, Dict[str, Any], MateConfig, None] = None, **kwargs
) -> Union[TorchMultiAgentTracking, TorchMultiCamera]:

    if isinstance(id_or_config, str):
        match = _ENV_ID_PATTERN.match(id_or_config)
        if match is not None:
            variant = match.group('variant')
            config = ASSETS_DIR / f'MATE-{variant}.yaml' if variant else DEFAULT_CONFIG_FILE
            if match.group('kind') == 'MultiCamera':
                return TorchMultiCamera(str(config), **kwargs)
            return TorchMultiAgentTracking(str(config), **kwargs)
    return TorchMultiAgentTracking(id_or_config, **kwargs)
