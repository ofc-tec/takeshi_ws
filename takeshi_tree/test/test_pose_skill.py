"""Exercise GPSR registration, delayed ROS responses and speech without hardware."""

from concurrent.futures import Future
import json
from pathlib import Path
from unittest.mock import Mock

from py_trees.common import Status
import pytest
from robotino_interfaces.srv import PoseDetect

from takeshi_tree.plan_to_bt import build_gpsr_tree, prepare_gpsr_plan
from takeshi_tree.skill_registry import skill_arguments


@pytest.fixture
def plan():
    path = Path(__file__).resolve().parents[1] / 'examples' / 'gpsr_pose.json'
    return json.loads(path.read_text())


def test_registration(plan):
    assert skill_arguments()['classify_pose'] == ['label']
    node = Mock()
    prepare_gpsr_plan(plan, node)
    plan['steps'][0]['args']['label'] = 'dancing'
    with pytest.raises(ValueError, match='pose label'):
        prepare_gpsr_plan(plan, node)
    node.create_client.assert_not_called()


def test_pose_to_speech(plan):
    node = Mock()
    pose, say = build_gpsr_tree(plan, node).children
    client = node.create_client.return_value
    future = Future()
    client.call_async.return_value = future
    pose.tick_once()
    pose.tick_once()
    assert pose.status == Status.RUNNING
    client.call_async.assert_called_once()
    assert not client.call_async.call_args.args[0].want_3d
    # Both hands raised on person 0. Person 1 has no visible joints.
    xy = [0.0]*68
    xy[10:22] = [80., 60., 40., 60., 80., 40., 40., 40., 80., 20., 40., 20.]
    future.set_result(PoseDetect.Response(success=True, num_people=2, keypoints=xy))
    pose.tick_once()
    assert pose.status == Status.SUCCESS
    assert len(pose.bb.pose_results) == 2
    assert say.render() == 'I see 1 person waving.'

    client.call_async.return_value = Future()
    client.call_async.return_value.set_result(PoseDetect.Response(success=True))
    pose.tick_once()
    assert say.render() == 'I see 0 people waving.'
    client.call_async.return_value = Future()
    pose.tick_once()
    pose.stop(Status.INVALID)
    assert client.call_async.return_value.cancelled()
    assert not pose.bb.exists('count')
    assert not pose.bb.exists('pose_results')


def test_require_pose_stops_dialogue_without_match():
    node = Mock()
    root = build_gpsr_tree({'steps': [
        {'action': 'require_pose', 'args': {'label': 'raising_right_arm'}},
        {'action': 'ask', 'args': {'prompt': 'What is your question?'}},
    ]}, node)
    client = node.create_client.return_value
    client.call_async.return_value.result.return_value = PoseDetect.Response(success=True)
    root.tick_once()
    assert root.status == Status.FAILURE
    client.call_async.assert_called_once()
