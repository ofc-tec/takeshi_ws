"""Observe a configured area with the head camera and YOLO."""

from math import isfinite
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
import py_trees
from robotino_bts.behaviors.init_blackboard import InitBlackboard
from robotino_bts.behaviors.yolo_detect import YoloDetectBehaviour
from takeshi_tree.behaviors.move_head import MoveHead
import yaml


class _InitObservationBlackboard(InitBlackboard):
    """Reset the detection log and results from the previous observation."""

    def __init__(self):
        super().__init__(target_object='any')
        self.bb.register_key('count', py_trees.common.Access.WRITE)
        self.bb.register_key('count_label', py_trees.common.Access.WRITE)
        self.bb.register_key('detection_result', py_trees.common.Access.WRITE)

    def update(self):
        """Clear prior results before observing a new area."""
        self.bb.unset('count')
        self.bb.unset('count_label')
        self.bb.unset('detection_result')
        return super().update()


class _ObserveYolo(YoloDetectBehaviour):
    """Require a complete response from the shared YOLO behavior."""

    def initialise(self):
        """Start detection only when the service is already available."""
        if self.cli.service_is_ready():
            super().initialise()
        else:
            self.future = None
            self._done = True
            self.node.get_logger().error('YOLO detection service is unavailable')

    def update(self):
        """Reject missing responses and check alignment before using the log."""
        status = super().update()
        if status != py_trees.common.Status.SUCCESS:
            return status

        # The shared behavior succeeds without a future when the service is
        # unavailable and truncates mismatched arrays before logging them.
        response = self.future.result() if self.future is not None else None
        classes = getattr(response, 'class_names', None)
        poses = getattr(response, 'poses', None)
        if classes is None or poses is None or len(classes) != len(poses):
            self.node.get_logger().error('Missing or incomplete YOLO response')
            return py_trees.common.Status.FAILURE

        # The server returns a default header if no RGB image was available.
        header = response.detections.header
        if not (header.frame_id or header.stamp.sec or header.stamp.nanosec):
            self.node.get_logger().error('YOLO response has no source image header')
            return py_trees.common.Status.FAILURE

        return status

    def terminate(self, new_status):
        """Drop a pending detection response when the subtree is stopped."""
        if self.future is not None and not self.future.done():
            self.future.cancel()


def load_observation_areas():
    """Read the configured areas shared by planner and executor."""
    config = Path(__file__).resolve().parents[2] / 'config' / 'known_areas.yaml'
    if not config.is_file():
        share = Path(get_package_share_directory('takeshi_tree'))
        config = share / 'config' / 'known_areas.yaml'

    return yaml.safe_load(config.read_text(encoding='utf-8'))['areas']


def observation_target(location):
    """Resolve the configured camera pose for the requested area."""
    areas = load_observation_areas()
    if not isinstance(location, str):
        raise ValueError(f'Unknown observation area {location!r}')
    if location not in areas:
        location_id = '_'.join(location.casefold().split())
        if location_id in areas:
            location = location_id
        else:
            matches = [
                name for name, area in areas.items()
                if area.get('navigation_location') == location_id
                and area.get('capabilities', {}).get('detect') is True
            ]
            if len(matches) > 1:
                raise ValueError(f'Ambiguous observation area {location!r}: {", ".join(matches)}')
            if not matches:
                raise ValueError(f'Unknown observation area {location!r}')
            location = matches[0]

    area = areas[location]
    if area.get('capabilities', {}).get('detect') is not True:
        raise ValueError(f'Observation area {location!r} does not support detection')

    observation = area.get('observation', {})
    try:
        target = [float(observation['head_pan']), float(observation['head_tilt'])]
    except KeyError as error:
        raise ValueError(f'Observation area {location!r} needs both head angles') from error
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f'Observation area {location!r} needs numeric head angles') from error
    if not all(isfinite(angle) for angle in target):
        raise ValueError(f'Observation area {location!r} needs finite head angles')
    return target


def create_observation(node, target):
    """Capture a fresh detection log using a validated head pose."""
    return py_trees.composites.Sequence(
        name='ObserveObjects',
        memory=True,
        children=[
            _InitObservationBlackboard(),
            MoveHead(name='MoveHead', node=node, target=target, server_wait_sec=0.0),
            py_trees.decorators.Timeout(
                name='DetectObjectsWithTimeout',
                child=_ObserveYolo('DetectObjects', node),
                duration=15.0,
            ),
        ],
    )
