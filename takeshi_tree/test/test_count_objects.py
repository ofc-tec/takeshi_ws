"""Exercise the counting subtree with a mocked ROS node and service."""

from pathlib import Path
from unittest.mock import Mock

from geometry_msgs.msg import PoseStamped
import py_trees
import pytest
from robotino_bts.behaviors.init_blackboard import InitBlackboard
from robotino_bts.behaviors.yolo_detect import YoloDetectBehaviour
from robotino_interfaces.srv import YoloDetect

from takeshi_tree.behaviors import move_to_named_pose, navigate_to_known_location
from takeshi_tree.behaviors.count_detections import CountDetections
from takeshi_tree.plan_to_bt import build_gpsr_tree
from takeshi_tree.trees import count_objects


@pytest.fixture
def blackboard():
    """Isolate shared blackboard state between tests."""
    py_trees.blackboard.Blackboard.clear()
    yield py_trees.blackboard.Blackboard
    py_trees.blackboard.Blackboard.clear()


@pytest.fixture
def node(monkeypatch):
    """Stub head movement and ROS client creation."""
    head = Mock(side_effect=lambda name, **kwargs: py_trees.behaviours.Success(name))
    monkeypatch.setattr(count_objects, 'MoveHead', head)
    monkeypatch.setattr(move_to_named_pose, 'ActionClient', Mock())
    monkeypatch.setattr(navigate_to_known_location, 'ActionClient', Mock())
    return Mock(known_locations={'living_room': {'x': 1, 'y': 0}})


@pytest.mark.parametrize(
    ('classes', 'expected'),
    [([' Apple ', 'BANANA', 'cup', 'apple'], 3), (['cup'], 0), ([], 0)],
)
def test_count_objects(node, blackboard, classes, expected):
    """Count individual fruit instances from one completed service request."""
    client = node.create_client.return_value
    client.wait_for_service.return_value = True
    client.service_is_ready.return_value = True
    future = client.call_async.return_value
    future.done.return_value = False
    response = YoloDetect.Response(
        class_names=classes, poses=[PoseStamped() for _ in classes],
    )
    response.detections.header.frame_id = 'camera_rgb_optical_frame'
    future.result.return_value = response

    tree = count_objects.create_count_objects(node, 'fruit', 'table')
    tree.tick_once()
    assert tree.status == py_trees.common.Status.RUNNING
    future.done.return_value = True
    tree.tick_once()

    assert tree.status == py_trees.common.Status.SUCCESS
    assert blackboard.get('count') == expected
    client.call_async.assert_called_once()


@pytest.mark.parametrize(
    'failure', ['unavailable', 'exception', 'missing', 'misaligned', 'no_image', 'timeout'],
)
def test_service_failure(node, blackboard, failure):
    """Reject failed, missing, incomplete and late replies even with stale data."""
    blackboard.set('detections_log', [{'classes': ['apple'], 'poses': [object()]}])
    blackboard.set('count', 99)
    client = node.create_client.return_value
    client.wait_for_service.return_value = failure != 'unavailable'
    client.service_is_ready.return_value = failure != 'unavailable'
    future = client.call_async.return_value
    future.done.return_value = failure != 'timeout'
    future.result.return_value = None
    if failure == 'exception':
        future.result.side_effect = RuntimeError('service failed')
    if failure == 'misaligned':
        future.result.return_value = YoloDetect.Response(class_names=['apple'])
    if failure == 'no_image':
        future.result.return_value = YoloDetect.Response()

    tree = count_objects.create_count_objects(node, 'fruit', 'table')
    tree.tick_once()
    if failure == 'timeout':
        assert tree.status == py_trees.common.Status.RUNNING
        tree.children[2].finish_time = 0.0
        tree.tick_once()

    assert tree.status == py_trees.common.Status.FAILURE
    with pytest.raises(KeyError):
        blackboard.get('count')


@pytest.mark.parametrize(
    'log',
    [None, [], [{}], [{'classes': 'apple', 'poses': [object()]}],
     [{'classes': [None], 'poses': [object()]}]],
)
def test_malformed_log(node, blackboard, log):
    """Fail when the leaf cannot read a valid class list."""
    if log is not None:
        blackboard.set('detections_log', log)

    leaf = CountDetections(node, 'fruit')
    leaf.tick_once()
    assert leaf.status == py_trees.common.Status.FAILURE


def test_unknown_area(node):
    """Reject unknown areas before constructing action or service clients."""
    with pytest.raises(ValueError, match='Unknown observation area'):
        count_objects.create_count_objects(node, 'fruit', 'unknown')
    node.create_client.assert_not_called()


def test_area_without_detection(node, monkeypatch):
    """Reject an area when detection is disabled."""
    monkeypatch.setattr(
        Path, 'read_text',
        lambda *args, **kwargs: 'areas: {table: {capabilities: {detect: false}}}',
    )
    with pytest.raises(ValueError, match='does not support detection'):
        count_objects.create_count_objects(node, 'fruit', 'table')


def test_factory_children(node, blackboard):
    """Build the expected memory sequence with a timeout around YOLO."""
    tree = count_objects.create_count_objects(node, 'fruit', 'table')
    assert tree.name == 'CountObjects'
    assert tree.memory is True
    init, head, timeout, count = tree.children
    assert isinstance(init, InitBlackboard)
    assert init.target_object == 'any'
    assert head.name == 'MoveHead'
    count_objects.MoveHead.assert_called_once_with(
        name='MoveHead', node=node, target=[0.0, -0.2], server_wait_sec=0.0,
    )
    assert isinstance(timeout, py_trees.decorators.Timeout)
    assert isinstance(timeout.decorated, YoloDetectBehaviour)
    assert isinstance(count, CountDetections)


def test_gpsr_registration(node, blackboard):
    """Translate navigation followed by counting through the public builder."""
    tree = build_gpsr_tree({'steps': [
        {'action': 'navigate_to', 'args': {'location': 'living_room'}},
        {'action': 'count_objects', 'args': {'category': 'fruit', 'location': 'table'}},
    ]}, node)
    assert [child.name for child in tree.children] == ['NavigateTo_living_room', 'CountObjects']
