"""Exercise the counting subtree with a mocked ROS node and service."""

import json
from pathlib import Path
from unittest.mock import Mock

from geometry_msgs.msg import PoseStamped
import py_trees
import pytest
from robotino_bts.behaviors.init_blackboard import InitBlackboard
from robotino_bts.behaviors.yolo_detect import YoloDetectBehaviour
from robotino_interfaces.srv import YoloDetect

from takeshi_tree.behaviors import move_to_named_pose, navigate_to_known_location
from takeshi_tree import skill_registry
from takeshi_tree.behaviors.count_detections import CountDetections
from takeshi_tree.counting_catalog import load_counting_catalog
from takeshi_tree.plan_to_bt import build_gpsr_tree
from takeshi_tree.trees import count_objects, observe_objects


@pytest.fixture
def blackboard():
    """Isolate shared blackboard state between tests."""
    py_trees.blackboard.Blackboard.clear()
    yield py_trees.blackboard.Blackboard
    py_trees.blackboard.Blackboard.clear()


@pytest.fixture
def node(monkeypatch, tmp_path):
    """Stub head movement and ROS client creation."""
    head = Mock(side_effect=lambda name, **kwargs: py_trees.behaviours.Success(name))
    monkeypatch.setattr(observe_objects, 'MoveHead', head)
    monkeypatch.setattr(move_to_named_pose, 'ActionClient', Mock())
    monkeypatch.setattr(navigate_to_known_location, 'ActionClient', Mock())
    objects = tmp_path / 'objects.md'
    objects.write_text(
        '# Class fruits (fruit)\n| apple | ![](apple.png) |\n'
        '| banana | ![](banana.png) |\n'
        '# Class snacks (snack)\n| pringles | ![](pringles.png) |\n'
        '# Class toys (toy)\n| tennis_ball | ![](tennis_ball.png) |\n'
        '| rubiks_cube | ![](rubiks_cube.png) |\n'
        '# Class dishes (dish)\n| cup | ![](cup.png) |\n| bowl | ![](bowl.png) |\n',
        encoding='utf-8',
    )
    return Mock(
        known_locations={'living_room': {'x': 1, 'y': 0}},
        counting_catalog=load_counting_catalog(objects),
    )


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
        tree.children[0].children[2].finish_time = 0.0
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


@pytest.mark.parametrize('location', ['table', 'living_room', 'living room'])
def test_factory_children(node, blackboard, location):
    """Build the expected memory sequence with a timeout around YOLO."""
    tree = count_objects.create_count_objects(node, 'fruit', location)
    assert tree.name == 'CountObjects'
    assert tree.memory is True
    observation, count = tree.children
    init, head, timeout = observation.children
    assert isinstance(init, InitBlackboard)
    assert init.target_object == 'any'
    assert head.name == 'MoveHead'
    observe_objects.MoveHead.assert_called_once_with(
        name='MoveHead', node=node, target=[0.0, -0.2], server_wait_sec=0.0,
    )
    assert isinstance(timeout, py_trees.decorators.Timeout)
    assert isinstance(timeout.decorated, YoloDetectBehaviour)
    assert isinstance(count, CountDetections)


def test_gpsr_registration(node, blackboard):
    """Translate navigation followed by counting through the public builder."""
    tree = build_gpsr_tree({'steps': [
        {'action': 'navigate_to', 'args': {'location': 'living_room'}},
        {'action': 'count_objects', 'args': {'category': 'fruit', 'location': 'living_room'}},
    ]}, node)
    assert [child.name for child in tree.children] == ['NavigateTo_living_room', 'CountObjects']


def test_report_result_after_return(node, blackboard):
    """Use the observed count when the reporting step starts."""
    node.known_locations['gpsr_instruction_point'] = {'x': 0, 'y': 0}
    tree = build_gpsr_tree({'steps': [
        {'action': 'navigate_to', 'args': {'location': 'living_room'}},
        {'action': 'count_objects', 'args': {'category': 'fruit', 'location': 'table'}},
        {'action': 'navigate_to', 'args': {'location': 'gpsr_instruction_point'}},
        {'action': 'report_results', 'args': {}},
    ]}, node)
    report = tree.children[-1]
    assert report.name == 'ReportResults'
    report.tick_once()
    assert report.status == py_trees.common.Status.FAILURE
    node.create_client.return_value.call_async.assert_not_called()
    blackboard.set('count', 0)
    blackboard.set('count_label', 'fruits')
    report.tick_once()
    request = node.create_client.return_value.call_async.call_args.args[0]
    assert request.text == 'I detected 0 fruits.'
    assert request.wait is True
    assert report.status == py_trees.common.Status.SUCCESS


@pytest.mark.parametrize('action, args, label', [
    ('detect_object', {'object': 'cup', 'location': 'table'}, 'cup'),
    ('detect_person', {'location': 'table'}, 'person'),
])
@pytest.mark.parametrize('found', [True, False])
def test_detection_reports_observation(node, blackboard, action, args, label, found):
    """Object and person presence use the same observation and report path."""
    classes = [label, 'bottle'] if found else ['bottle']
    node.known_locations['gpsr_instruction_point'] = {'x': 0, 'y': 0}
    tree = build_gpsr_tree({'steps': [
        {'action': action, 'args': args},
        {'action': 'navigate_to', 'args': {'location': 'gpsr_instruction_point'}},
        {'action': 'report_results', 'args': {}},
    ]}, node)
    detection, _, report = tree.children
    assert detection.children[0].name == 'ObserveObjects'
    client = node.create_client.return_value
    response = YoloDetect.Response(class_names=classes, poses=[PoseStamped() for _ in classes])
    response.detections.header.frame_id = 'camera'
    client.call_async.return_value.result.return_value = response
    detection.tick_once()
    assert detection.status == py_trees.common.Status.SUCCESS
    assert blackboard.get('detection_result') == (label, 'table', found)
    client.call_async.return_value.result.return_value = Mock(success=True)
    report.tick_once()
    text = client.call_async.call_args.args[0].text
    expected = 'I saw' if found else 'I did not see'
    assert text == f'{expected} the {label} at the table.'


def test_any_counts_competition_objects(node, blackboard):
    labels = ['apple', 'dining table', 'cup', 'BANANA', 'pringles']
    blackboard.set('detections_log', [{'classes': labels, 'poses': [object()] * len(labels)}])
    leaf = CountDetections(node, 'objects')
    leaf.tick_once()
    assert blackboard.get('count') == 4
    assert blackboard.get('count_label') == 'objects'


def test_count_exact_object_excludes_other_category_members(node, blackboard):
    labels = ['cup', 'bowl', 'CUP']
    observation = YoloDetect.Response(
        class_names=labels, poses=[PoseStamped() for _ in labels],
    )
    observation.detections.header.frame_id = 'camera'
    node.create_client.return_value.call_async.return_value.result.return_value = observation
    tree = build_gpsr_tree({'steps': [
        {'action': 'count_objects', 'args': {'object': 'cup', 'location': 'table'}},
    ]}, node)
    tree.tick_once()
    assert tree.status == py_trees.common.Status.SUCCESS
    assert blackboard.get('count') == 2
    assert blackboard.get('count_label') == 'objects labeled cup'


@pytest.mark.parametrize('selectors', [{}, {'category': 'dish', 'object': 'cup'}])
def test_count_requires_one_selector(node, selectors):
    with pytest.raises(ValueError, match='requires exactly one'):
        build_gpsr_tree({'steps': [
            {'action': 'count_objects', 'args': {'location': 'table', **selectors}},
        ]}, node)
    node.create_client.assert_not_called()


def test_snacks_use_competition_category(node, blackboard):
    labels = ['pringles', 'banana']
    blackboard.set('detections_log', [{'classes': labels, 'poses': [object()] * len(labels)}])
    leaf = CountDetections(node, 'snacks')
    leaf.tick_once()
    assert blackboard.get('count') == 1
    assert blackboard.get('count_label') == 'snack'


def test_toy_example_executes_and_reports(node, blackboard, monkeypatch):
    """Run the example through the real factory with simulated robot I/O."""
    node.known_locations['gpsr_instruction_point'] = {'x': 0, 'y': 0}
    visited = []

    def navigate(_node, location, *, pose):
        behavior = py_trees.behaviours.Success(name=location)
        behavior.initialise = lambda: visited.append(location)
        return behavior

    monkeypatch.setattr(skill_registry, 'create_navigation', navigate)
    client = node.create_client.return_value
    classes = ['tennis ball', 'cup', 'rubiks_cube']
    observation = YoloDetect.Response(
        class_names=classes, poses=[PoseStamped() for _ in classes],
    )
    observation.detections.header.frame_id = 'camera'
    client.call_async.side_effect = [
        Mock(done=Mock(return_value=True), result=Mock(return_value=observation)),
        Mock(done=Mock(return_value=True), result=Mock(return_value=Mock(success=True))),
    ]
    example = Path(__file__).resolve().parents[1] / 'examples/gpsr_count_toys.json'
    plan = json.loads(example.read_text(encoding='utf-8'))
    tree = build_gpsr_tree(plan, node)
    tree.tick_once()
    assert tree.status == py_trees.common.Status.SUCCESS
    assert visited == ['living_room', 'gpsr_instruction_point']
    assert blackboard.get('count') == 2
    assert client.call_async.call_args.args[0].text == 'I detected 2 toys.'


def test_ambiguous_room_requires_an_observation_area(node, monkeypatch):
    """Require a specific area when multiple places in a room support detection."""
    monkeypatch.setattr(
        Path, 'read_text',
        lambda *args, **kwargs: (
            'areas: {table: &area {navigation_location: living_room, '
            'capabilities: {detect: true}}, shelf: *area}'
        ),
    )
    with pytest.raises(ValueError, match='Ambiguous observation area'):
        count_objects.create_count_objects(node, 'fruit', 'living_room')
    node.create_client.assert_not_called()
