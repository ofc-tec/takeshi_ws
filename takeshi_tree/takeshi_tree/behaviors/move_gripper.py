import math
import time

import py_trees
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from tmc_control_msgs.action import GripperApplyEffort
from trajectory_msgs.msg import JointTrajectoryPoint


class MoveGripper(py_trees.behaviour.Behaviour):
    """Open the HSR hand or close it using the gripper's effort action."""

    def __init__(self, name, node, *, open_hand):
        super().__init__(name)
        self.node = node
        self.goal_future = None
        self.result_future = None
        if open_hand:
            self.goal = FollowJointTrajectory.Goal()
            self.goal.trajectory.joint_names = ["hand_motor_joint"]
            self.goal.trajectory.points = [
                JointTrajectoryPoint(
                    positions=[math.radians(71)],
                    time_from_start=Duration(sec=1),
                )
            ]
            self.client = ActionClient(
                node, FollowJointTrajectory, "/gripper_controller/follow_joint_trajectory"
            )
        else:
            self.goal = GripperApplyEffort.Goal(effort=-0.05, do_control_stop=True)
            self.client = ActionClient(node, GripperApplyEffort, "/gripper_controller/grasp")

    def initialise(self):
        self.goal_future = None
        self.goal_handle = None
        self.result_future = None
        self.deadline = time.monotonic() + 60.0

    def update(self):
        status = py_trees.common.Status
        if time.monotonic() >= self.deadline:
            self.node.get_logger().error(f"{self.name} timed out")
            return status.FAILURE
        try:
            if self.goal_future is None:
                if self.client.server_is_ready():
                    self.goal_future = self.client.send_goal_async(self.goal)
                return status.RUNNING
            if self.goal_handle is None:
                if not self.goal_future.done():
                    return status.RUNNING
                self.goal_handle = self.goal_future.result()
                if not self.goal_handle.accepted:
                    self.node.get_logger().error(f"{self.name} goal rejected")
                    return status.FAILURE
                self.result_future = self.goal_handle.get_result_async()
            if not self.result_future.done():
                return status.RUNNING
            result = self.result_future.result()
            error_code = getattr(result.result, "error_code", 0)
            if result.status == GoalStatus.STATUS_SUCCEEDED and error_code == 0:
                self.node.get_logger().info(f"{self.name} succeeded")
                return status.SUCCESS
            self.node.get_logger().error(
                f"{self.name} failed with action status {result.status}, error {error_code}"
            )
            return status.FAILURE
        except Exception as error:
            self.node.get_logger().error(f"{self.name} failed: {error}")
            return status.FAILURE

    def terminate(self, new_status):
        if self.result_future is not None and self.result_future.done():
            return
        if self.goal_future is not None:
            self.goal_future.add_done_callback(self._cancel_goal)

    @staticmethod
    def _cancel_goal(future):
        if not future.cancelled() and future.exception() is None:
            handle = future.result()
            if handle.accepted:
                handle.cancel_goal_async()
