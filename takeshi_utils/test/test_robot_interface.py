"""Exercise the same robot API used by scripts and tree behaviors."""

from concurrent.futures import Future
from math import pi, sqrt
from types import SimpleNamespace
from unittest.mock import Mock

from geometry_msgs.msg import TransformStamped
import pytest
from rclpy.time import Time

from takeshi_utils import get_robot, nav_utils, tf_utils


def frame(x=0., y=0., stamp=0):
    result = TransformStamped()
    result.header.stamp.sec = stamp
    result.transform.translation.x = float(x)
    result.transform.translation.y = float(y)
    result.transform.rotation.w = 1.0
    return result


@pytest.fixture
def robot(monkeypatch):
    for cls in ('Buffer', 'TransformListener', 'TransformBroadcaster'):
        monkeypatch.setattr(tf_utils, cls, Mock())
    monkeypatch.setattr(nav_utils, 'ActionClient', Mock())
    node = Mock()
    node.get_clock.return_value.now.return_value = Time(seconds=10)
    return get_robot(node)


def test_resources_are_per_node(robot):
    tf_utils.Buffer.assert_not_called()
    assert get_robot(robot.node) is robot
    assert robot.base.tf is robot.tf
    assert get_robot(robot.node).base is robot.base
    assert get_robot(Mock()) is not robot
    tf_utils.TransformListener.assert_called_once()
    nav_utils.ActionClient.assert_called_once_with(
        robot.node, nav_utils.NavigateToPose, '/move_base/move',
    )
    assert robot.service_client(int, 'test') is robot.service_client(int, 'test')
    robot.node.create_client.assert_called_once()


def test_distance_and_bearing(robot):
    robot.tf.buffer.lookup_transform.return_value = frame(0, -3)
    assert robot.tf.distance_to('human') == 3
    assert robot.tf.angle_to('human') == pytest.approx(-pi / 2)
    assert robot.tf.buffer.lookup_transform.call_args.args[:2] == ('base_link', 'human')


@pytest.mark.parametrize('distance, expected', [(2., 4.), (6., 1.)])
def test_standoff_faces_target_without_backing_up(robot, distance, expected):
    robot.tf.buffer.lookup_transform.side_effect = [frame(1, 6, 9), frame(1, 1)]
    op = robot.base.move_d_to('human', distance)
    goal = op.goal.pose
    assert goal.header.frame_id == 'map'
    assert (goal.pose.position.x, goal.pose.position.y) == (1., expected)
    assert goal.pose.orientation.z == pytest.approx(sqrt(.5))


def test_alignment_uses_rotated_target_axis(robot):
    target = frame(2, 1)
    target.transform.rotation.z = target.transform.rotation.w = sqrt(.5)
    robot.tf.buffer.lookup_transform.side_effect = [target, frame(5, 4)]
    pose = robot.base.line_up_tf('shelf').goal.pose.pose
    assert (pose.position.x, pose.position.y) == pytest.approx((2., 4.))
    assert pose.orientation.z == pytest.approx(sqrt(.5))


@pytest.mark.parametrize('target, distance', [
    (frame(2, 3, 1), 1.), (frame(), 1.), (frame(1), -1.), (frame(1), float('nan')),
])
def test_bad_approach_never_sends_goal(robot, target, distance):
    robot.tf.buffer.lookup_transform.side_effect = [target, frame()]
    with pytest.raises(ValueError):
        robot.base.move_d_to('human', distance)
    robot.base.client.send_goal_async.assert_not_called()


@pytest.mark.parametrize('early', [True, False])
def test_cancel_pending_or_accepted(robot, early):
    accepted = Future()
    handle = Mock(accepted=True)
    handle.get_result_async.return_value = Future()
    robot.base.client.send_goal_async.return_value = accepted
    op = robot.base.move_base(1, 2, 0)
    if early:
        op.cancel()
    accepted.set_result(handle)
    if not early:
        assert not op.done()
        op.cancel()
    op.cancel()
    handle.cancel_goal_async.assert_called_once()
    assert op.done() and not op.succeeded()


@pytest.mark.parametrize('status, code, success', [(4, 0, True), (4, 1, False), (6, 0, False)])
def test_navigation_result(robot, status, code, success):
    handle = Mock(accepted=True)
    handle.get_result_async.return_value = Future()
    accepted = Future()
    accepted.set_result(handle)
    robot.base.client.send_goal_async.return_value = accepted
    op = robot.base.move_base(1, 2, 0)
    assert not op.done()
    handle.get_result_async.return_value.set_result(
        SimpleNamespace(status=status, result=SimpleNamespace(error_code=code)),
    )
    assert op.done() and op.succeeded() == success
    op.cancel()
    handle.cancel_goal_async.assert_not_called()


def test_server_discovery_does_not_block(robot, monkeypatch):
    clock = Mock(return_value=1.)
    monkeypatch.setattr(nav_utils, 'monotonic', clock)
    robot.base.client.server_is_ready.return_value = False
    op = robot.base.move_base(1, 2, 0)
    assert not op.done()
    clock.return_value = 2.1
    assert op.done() and not op.succeeded()
    robot.base.client.send_goal_async.assert_not_called()
