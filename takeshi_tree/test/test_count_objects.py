"""Exercise the counting subtree with a mocked ROS node and service."""

import json
from pathlib import Path
from unittest.mock import Mock

from geometry_msgs.msg import PoseStamped, TransformStamped
from tf2_ros import TransformException
from takeshi_tree.behaviors import human_to_tf
import py_trees
import pytest
from takeshi_utils import nav_utils, tf_utils
from robotino_bts.behaviors.init_blackboard import InitBlackboard
from robotino_bts.behaviors.yolo_detect import YoloDetectBehaviour
from robotino_interfaces.srv import YoloDetect

from takeshi_tree.behaviors import move_to_named_pose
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
    for resource in ('Buffer', 'TransformListener', 'TransformBroadcaster'):
        monkeypatch.setattr(tf_utils, resource, Mock())
    monkeypatch.setattr(nav_utils, 'ActionClient', Mock())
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


@pytest.fixture
def clock(node, monkeypatch):
    """Control view deadlines and supply a camera coincident with the base."""
    now = Mock(return_value=10.0)
    monkeypatch.setattr(human_to_tf, 'monotonic', now)
    transform = TransformStamped()
    transform.transform.rotation.w = 1.0
    buffer = Mock()
    buffer.lookup_transform.return_value = transform
    monkeypatch.setattr(tf_utils, 'Buffer', Mock(return_value=buffer))
    return now


def person_frame(*labels):
    response = YoloDetect.Response(class_names=list(labels), poses=[PoseStamped() for _ in labels])
    response.detections.header.frame_id = 'camera'
    response.detections.header.stamp.sec = 12
    for pose in response.poses:
        pose.header.frame_id = 'camera'
        pose.pose.position.x = 2.0
    return response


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
def test_detection_reports_observation(node, blackboard, clock, action, args, label, found):
    """Object and person presence use the same observation and report path."""
    classes = [label, 'bottle'] if found else ['bottle']
    node.known_locations['gpsr_instruction_point'] = {'x': 0, 'y': 0}
    tree = build_gpsr_tree({'steps': [
        {'action': action, 'args': args},
        {'action': 'navigate_to', 'args': {'location': 'gpsr_instruction_point'}},
        {'action': 'report_results', 'args': {}},
    ]}, node)
    detection, _, report = tree.children
    assert detection.children[0].name == ('LookForward' if label == 'person' else 'ObserveObjects')
    client = node.create_client.return_value
    client.call_async.return_value.result.return_value = person_frame(*classes)
    detection.tick_once()
    if label == 'person' and not found:
        clock.return_value += 4.1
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


@pytest.mark.parametrize('hit, views', [(0, 1), (1, 2), (2, 3), (None, 3)])
def test_find_person_in_kitchen(node, blackboard, clock, hit, views):
    """Scan only until the first person and report a completed negative search."""
    node.known_locations.update(kitchen={'x': 1, 'y': 2}, gpsr_instruction_point={'x': 0, 'y': 0})
    plan = json.loads((Path(__file__).parents[1] / 'examples/gpsr_find_person.json').read_text())
    _, search, _, report = build_gpsr_tree(plan, node).children
    client = node.create_client.return_value
    replies = []
    for index in range(views):
        classes = ['PERSON'] if hit == index else ['chair']
        replies.append(person_frame(*classes))
    blackboard.set('detection_result', ('person', 'kitchen', True))
    client.call_async.side_effect = [Mock(result=Mock(return_value=r)) for r in replies + [Mock(success=True)]]
    search.tick_once()
    for _ in range(views if hit is None else hit):
        assert search.status == py_trees.common.Status.RUNNING
        clock.return_value += 4.1
        search.tick_once()
    assert search.status == py_trees.common.Status.SUCCESS
    assert client.call_async.call_count == views
    assert blackboard.get('detection_result') == ('person', 'kitchen', hit is not None)
    report.tick_once()
    outcome = 'I saw' if hit is not None else 'I did not see'
    assert client.call_async.call_args.args[0].text == f'{outcome} a person in the kitchen.'


def test_find_person_service_error(node, blackboard, clock):
    """A camera failure must not be reported as an empty room."""
    search = build_gpsr_tree({'steps': [
        {'action': 'detect_person', 'args': {'location': 'living room'}},
    ]}, node)
    node.create_client.return_value.service_is_ready.return_value = False
    search.tick_once()
    assert search.status == py_trees.common.Status.RUNNING
    clock.return_value += 4.1
    search.tick_once()
    assert search.status == py_trees.common.Status.FAILURE
    assert not blackboard.exists('detection_result')


@pytest.mark.parametrize('room, tilt', [('bedroom', 0.0), ('kitchen', 0.0), ('living_room', -0.2)])
def test_room_observation_areas(node, clock, room, tilt):
    """Expose each room directly to the planner while keeping person scans level."""
    area = observe_objects.load_observation_areas()[room]
    assert area['navigation_location'] == room
    assert area['capabilities']['detect'] is True
    assert observe_objects.observation_target(room) == [0.0, tilt]
    node.known_locations[room] = {'x': 1, 'y': 2}
    tree = build_gpsr_tree({'steps': [
        {'action': 'detect_person', 'args': {'location': room}},
    ]}, node)
    assert tree.children[0].name == 'FindPerson'
    assert [call.kwargs['target'] for call in observe_objects.MoveHead.call_args_list] == [
        [0.0, 0.0], [0.75, 0.0], [-0.75, 0.0],
    ]


def test_human_tf_retries_and_selects_nearest(node, blackboard, clock):
    leaf = human_to_tf.HumanToTF(node, 'kitchen')
    frame = person_frame('person', 'chair', 'PERSON', 'person')
    frame.poses[0].pose.position.x = 4.0
    frame.poses[1].pose.position.x = 0.1
    frame.poses[2].pose.position.z = 1.2
    frame.poses[3].pose.position.x = float('nan')
    invalid = person_frame('person')
    invalid.poses[0].header.frame_id = ''
    client = node.create_client.return_value
    client.call_async.return_value.result.side_effect = [person_frame(), invalid, frame]
    base = TransformStamped()
    base.transform.rotation.w = 1.0
    world = TransformStamped()
    world.transform.rotation.w = 1.0
    world.transform.translation.x = 5.0
    leaf.frames.buffer.lookup_transform.side_effect = [
        TransformException('waiting'), base, base, world,
    ]
    for _ in range(3):
        leaf.tick_once()
        assert leaf.status == py_trees.common.Status.RUNNING
        leaf.frames.publisher.sendTransform.assert_not_called()
        clock.return_value += 0.25
    leaf.tick_once()
    assert leaf.status == py_trees.common.Status.SUCCESS
    assert client.call_async.call_count == 3
    tf = blackboard.get('human_tf')
    leaf.frames.publisher.sendTransform.assert_called_once_with(tf)
    assert (tf.header.frame_id, tf.child_frame_id, tf.header.stamp.sec) == ('map', 'human', 12)
    assert tf.transform.translation.x == 7.0
    assert tf.transform.translation.z == 1.2
    assert tf.transform.rotation.w == 1.0


def test_human_tf_timeout_cancels_request(node, blackboard, clock):
    leaf = human_to_tf.HumanToTF(node, 'kitchen')
    future = node.create_client.return_value.call_async.return_value
    future.done.return_value = False
    blackboard.set('human_tf', TransformStamped())
    leaf.tick_once()
    assert leaf.status == py_trees.common.Status.RUNNING
    assert not blackboard.exists('human_tf')
    clock.return_value += 4.1
    leaf.tick_once()
    assert leaf.status == py_trees.common.Status.RUNNING
    clock.return_value += 11.0
    leaf.tick_once()
    assert leaf.status == py_trees.common.Status.FAILURE
    future.cancel.assert_called_once()
    leaf.frames.publisher.sendTransform.assert_not_called()


@pytest.mark.parametrize('number, noun', [(0, 'people'), (1, 'person'), (2, 'people')])
def test_count_people_as_exact_label(node, blackboard, number, noun):
    """Use the same exact label advertised to the planner for kitchen counts."""
    from takeshi_tree.counting_catalog import countable_object_labels

    assert 'person' in countable_object_labels(node.counting_catalog)
    assert 'person' not in node.counting_catalog['any'].labels
    tree = build_gpsr_tree({'steps': [
        {'action': 'count_objects', 'args': {'object': 'person', 'location': 'kitchen'}},
    ]}, node)
    client = node.create_client.return_value
    client.call_async.return_value.result.return_value = person_frame('cup', *(['person'] * number))
    tree.tick_once()
    assert tree.status == py_trees.common.Status.SUCCESS
    client.call_async.assert_called_once()
    assert blackboard.get('count') == number
    assert blackboard.get('count_label') == noun


def test_pregrasp_and_person_use_same_frames(node, clock, blackboard):
    """Grasping uses latest TF while sharing the person's listener."""
    from takeshi_tree.behaviors.compute_pregrasp import ComputePregrasp
    from takeshi_utils import get_robot

    person = human_to_tf.HumanToTF(node, 'kitchen')
    frames = get_robot(node).tf
    assert person.frames is frames
    response = person_frame('cup', 'cup')
    for pose in response.poses:
        pose.header.stamp.sec = 12
    response.poses[1].pose.position.x = 0.5
    blackboard.set('detections_log', [{'classes': ['cup', 'cup'], 'poses': response.poses}])
    blackboard.set('target_object', 'cup')
    leaf = ComputePregrasp(node, frames, 0.2)
    leaf.tick_once()
    assert leaf.status == py_trees.common.Status.SUCCESS
    goal = blackboard.get('pregrasp_pose')
    assert goal.header.frame_id == 'odom'
    assert goal.pose.position.x == 0.5
    assert goal.pose.position.z == 0.2
    tf_utils.TransformListener.assert_called_once()


def test_approach_after_detection(node, clock, blackboard):
    """A positive search sends one standoff goal, even before TF loops back."""
    from concurrent.futures import Future
    from rclpy.time import Time

    node.known_locations['kitchen'] = {'x': 1, 'y': 2}
    node.get_clock.return_value.now.return_value = Time(seconds=13)
    plan = json.loads((Path(__file__).parents[1] / 'examples/gpsr_approach_person.json').read_text())
    _, search, approach = build_gpsr_tree(plan, node).children
    node.create_client.return_value.call_async.return_value.result.return_value = person_frame('person')
    client = approach.base.client
    result = Future()
    handle = Mock(accepted=True)
    handle.get_result_async.return_value = result
    client.send_goal_async.return_value.result.return_value = handle
    search.tick_once()
    assert search.status == py_trees.common.Status.SUCCESS
    client.send_goal_async.assert_not_called()
    approach.tick_once()
    assert approach.status == py_trees.common.Status.RUNNING
    goal = client.send_goal_async.call_args.args[0].pose
    assert goal.header.frame_id == 'map'
    assert goal.pose.position.x == pytest.approx(0.5)
    assert goal.pose.orientation.w == pytest.approx(1.0)
    result.set_result(Mock(status=4, result=Mock(error_code=0)))
    approach.tick_once()
    assert approach.status == py_trees.common.Status.SUCCESS
    client.send_goal_async.assert_called_once()
    handle.cancel_goal_async.assert_not_called()


@pytest.mark.parametrize('case', ['miss', 'missing', 'stale', 'wrong_frame'])
def test_approach_requires_fresh_person(node, blackboard, case):
    from rclpy.time import Time
    from takeshi_tree.behaviors.approach_person import ApproachPerson

    node.get_clock.return_value.now.return_value = Time(seconds=20)
    target = TransformStamped()
    target.child_frame_id = 'human'
    target.header.frame_id = 'odom' if case == 'wrong_frame' else 'map'
    target.header.stamp.sec = 10 if case == 'stale' else 19
    target.transform.translation.x = 3.0
    blackboard.set('detection_result', ('person', 'kitchen', case != 'miss'))
    if case != 'missing':
        blackboard.set('human_tf', target)
    approach = ApproachPerson(node)
    approach.tick_once()
    assert approach.status == py_trees.common.Status.FAILURE
    approach.base.client.send_goal_async.assert_not_called()


def test_approach_plan_requires_detection(node):
    with pytest.raises(ValueError, match='immediately follow detect_person'):
        build_gpsr_tree({'steps': [{'action': 'approach_person', 'args': {}}]}, node)
    nav_utils.ActionClient.assert_not_called()


@pytest.mark.parametrize('found, nav_status', [(True, 4), (True, 6), (False, 4)])
@pytest.mark.parametrize('speech_available', [True, False])
def test_follow_human_once(node, clock, blackboard, monkeypatch, found, nav_status, speech_available):
    """The standalone tree never drives on a miss or repeats a finished goal."""
    from rclpy.time import Time
    from takeshi_tree.task_manager import TREE_FACTORIES
    from takeshi_tree.trees import follow_human

    monkeypatch.setattr(follow_human, 'MoveToNamedPose',
                        lambda **kwargs: py_trees.behaviours.Success(name=kwargs['name']))
    node.get_clock.return_value.now.return_value = Time(seconds=13)
    node.known_locations = {}
    node.create_client.return_value.call_async.return_value.result.return_value = (
        person_frame('person') if found else person_frame('chair')
    )
    tts = Mock()
    tts.wait_for_service.return_value = speech_available
    tts.call_async.return_value.result.return_value = Mock(success=True)
    yolo = node.create_client.return_value
    node.create_client.side_effect = lambda _, name: {'/tts/talk': tts, 'yolo_detect': yolo}[name]
    blackboard.set('human_tf', TransformStamped())
    tree = TREE_FACTORIES['follow_human'](node)
    client = nav_utils.ActionClient.return_value
    handle = client.send_goal_async.return_value.result.return_value
    handle.get_result_async.return_value.result.return_value = Mock(status=nav_status, result=Mock(error_code=0))
    for _ in range(6):
        tree.tick()
        clock.return_value += 4.1
    expected = py_trees.common.Status.SUCCESS if found and nav_status == 4 else py_trees.common.Status.FAILURE
    assert tree.root.status == expected
    assert client.send_goal_async.call_count == int(found)
    assert yolo.call_async.call_count == (1 if found else 3)
    expected_lines = ['Looking for a person.']
    expected_lines.append('Human found.' if found else "I couldn't find anyone.")
    if found and nav_status == 4:
        expected_lines.append('Waiting for you to move.')
    spoken = [call.args[0].text for call in tts.call_async.call_args_list]
    assert spoken == (expected_lines if speech_available else [])
    assert all(call.args[0].wait for call in tts.call_async.call_args_list)


def test_human_tf_accepts_slow_first_inference(node, blackboard, clock):
    """Reproduce the simulator's 4.5 second first YOLO response."""
    leaf = human_to_tf.HumanToTF(node, 'kitchen')
    client = node.create_client.return_value
    future = client.call_async.return_value
    future.done.return_value = False
    leaf.tick_once()
    clock.return_value += 4.5
    future.done.return_value = True
    future.result.return_value = person_frame('person')
    leaf.tick_once()
    assert leaf.status == py_trees.common.Status.SUCCESS
    client.call_async.assert_called_once()
    leaf.frames.publisher.sendTransform.assert_called_once()


def test_human_tf_waits_for_same_image(node, blackboard, clock):
    """A lagging TF stream should not trigger another YOLO request."""
    leaf = human_to_tf.HumanToTF(node, 'kitchen')
    client = node.create_client.return_value
    client.call_async.return_value.result.return_value = person_frame('person')
    lookup = leaf.frames.buffer.lookup_transform
    lag = TransformException('extrapolation into the future')
    lookup.side_effect = [lag, lag, TransformStamped(), TransformStamped()]
    for _ in range(2):
        leaf.tick_once()
        assert leaf.status == py_trees.common.Status.RUNNING
        clock.return_value += 0.8
    leaf.tick_once()
    assert leaf.status == py_trees.common.Status.SUCCESS
    client.call_async.assert_called_once()
    assert all(call.args[2].nanoseconds == 12_000_000_000 for call in lookup.call_args_list)
