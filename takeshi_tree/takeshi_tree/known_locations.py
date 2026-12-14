"""Load the deployment's navigation locations."""

from math import isfinite
from pathlib import Path

import yaml


DEFAULT_KNOWN_LOCATIONS = '~/.takeshi/rc_2025_known_locations.yaml'


def load_known_locations(path=DEFAULT_KNOWN_LOCATIONS):
    """Read configured navigation poses from YAML."""
    locations = yaml.safe_load(Path(path).expanduser().read_text(encoding='utf-8'))
    if not isinstance(locations, dict):
        raise ValueError('Known locations must contain a mapping')
    return locations


def navigation_pose(locations, location):
    """Resolve a configured pose into finite coordinates and a frame."""
    try:
        entry = locations[location]
        x, y, yaw = float(entry['x']), float(entry['y']), float(entry.get('yaw', 0.0))
        frame = entry.get('frame', 'map')
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(f'Invalid navigation pose for {location!r}') from error
    if not all(isfinite(value) for value in (x, y, yaw)) or not isinstance(frame, str) or not frame:
        raise ValueError(f'Invalid navigation pose for {location!r}')
    return x, y, yaw, frame
