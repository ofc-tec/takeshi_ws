"""Exercise head-motion timeout recovery without a running ROS graph."""

from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

from action_msgs.msg import GoalStatus
from moveit_msgs.msg import MoveItErrorCodes
from py_trees.common import Status
import pytest

from takeshi_tree.behaviors import move_head


@pytest.mark.parametrize("confirmed", [True, False])
def test_timeout_waits_for_terminal_result(monkeypatch, confirmed):
    clock = Mock(return_value=0.0)
    monkeypatch.setattr(move_head.time, "monotonic", clock)
    monkeypatch.setattr(move_head, "ActionClient", Mock())
    head = move_head.MoveHead("ObserveHead", Mock(), timeout_sec=60.0)
    accepted = Future()
    result = Future()
    handle = Mock(accepted=True)
    handle.get_result_async.return_value = result
    accepted.set_result(handle)
    head._client.send_goal_async.return_value = accepted

    head.tick_once()
    clock.return_value = 60.0
    head.tick_once()
    assert head.status == Status.RUNNING
    handle.cancel_goal_async.assert_called_once()

    if confirmed:
        clock.return_value = 62.0
        result.set_result(SimpleNamespace(
            status=GoalStatus.STATUS_CANCELED,
            result=SimpleNamespace(error_code=MoveItErrorCodes(val=MoveItErrorCodes.PREEMPTED)),
        ))
    else:
        clock.return_value = 70.0

    head.tick_once()
    assert head.status == Status.FAILURE
    handle.cancel_goal_async.assert_called_once()
    if confirmed:
        head.node.get_logger().info.assert_any_call(
            "ObserveHead: MoveIt goal reached terminal status after timeout",
        )
    else:
        head.node.get_logger().error.assert_any_call(
            "ObserveHead: MoveIt goal stop unconfirmed after 10 seconds",
        )
