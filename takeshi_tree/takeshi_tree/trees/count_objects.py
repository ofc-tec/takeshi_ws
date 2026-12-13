"""Build a single-observation object counting subtree."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
import py_trees
from robotino_bts.behaviors.init_blackboard import InitBlackboard
from robotino_bts.behaviors.yolo_detect import YoloDetectBehaviour
from takeshi_tree.behaviors.count_detections import CountDetections
from takeshi_tree.behaviors.move_head import MoveHead
import yaml


class _InitCountBlackboard(InitBlackboard):
    """Reset the previous count along with the detection log."""

    def __init__(self):
        super().__init__(target_object='any')
        self.bb.register_key('count', py_trees.common.Access.WRITE)

    def update(self):
        """Clear the count before starting another observation."""
        self.bb.unset('count')
        return super().update()


class _CountYoloDetection(YoloDetectBehaviour):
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


def _observation_target(location):
    config = Path(__file__).resolve().parents[2] / 'config' / 'known_areas.yaml'
    if not config.is_file():
        share = Path(get_package_share_directory('takeshi_tree'))
        config = share / 'config' / 'known_areas.yaml'

    areas = yaml.safe_load(config.read_text(encoding='utf-8'))['areas']
    if not isinstance(location, str) or location not in areas:
        raise ValueError(f'Unknown observation area {location!r}')

    area = areas[location]
    if area.get('capabilities', {}).get('detect') is not True:
        raise ValueError(f'Observation area {location!r} does not support detection')

    observation = area.get('observation', {})
    try:
        return [observation['head_pan'], observation['head_tilt']]
    except KeyError as error:
        raise ValueError(f'Observation area {location!r} needs both head angles') from error


def create_count_objects(node, category, location):
    """Create a counting sequence using the executor's node."""
    target = _observation_target(location)
    count = CountDetections(node, category)
    return py_trees.composites.Sequence(
        name='CountObjects',
        memory=True,
        children=[
            _InitCountBlackboard(),
            MoveHead(name='MoveHead', node=node, target=target, server_wait_sec=0.0),
            py_trees.decorators.Timeout(
                name='DetectObjectsWithTimeout',
                child=_CountYoloDetection('DetectObjects', node),
                duration=15.0,
            ),
            count,
        ],
    )
