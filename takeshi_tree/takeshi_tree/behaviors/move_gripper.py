import time

import py_trees
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from tmc_control_msgs.action import GripperApplyEffort
from trajectory_msgs.msg import JointTrajectoryPoint


class MoveGripper(py_trees.behaviour.Behaviour):
    """Position the HSR hand, then apply grasp effort when closing."""

    def __init__(self, name, node, *, open_hand, position_before_effort=True):
        super().__init__(name)
        self.node = node
        self.goal_future = None
        self.result_future = None
        self.commands = []
        if open_hand or position_before_effort:
            position_goal = FollowJointTrajectory.Goal()
            position_goal.trajectory.joint_names = ["hand_motor_joint"]
            position_goal.trajectory.points = [
                JointTrajectoryPoint(
                    positions=[1.0 if open_hand else 0.0],
                    time_from_start=Duration(sec=1),
                )
            ]
            position_client = ActionClient(
                node, FollowJointTrajectory, "/gripper_controller/follow_joint_trajectory"
            )
            self.commands.append((position_client, position_goal))
        if not open_hand:
            effort_goal = GripperApplyEffort.Goal(effort=-0.21, do_control_stop=False)
            effort_client = ActionClient(node, GripperApplyEffort, "/gripper_controller/grasp")
            self.commands.append((effort_client, effort_goal))

    def initialise(self):
        self.command_index = 0
        self.deadline = time.monotonic() + 60.0
        self._reset_goal()

    def _reset_goal(self):
        self.goal_future = None
        self.goal_handle = None
        self.result_future = None

    def update(self):
        status = py_trees.common.Status
        if time.monotonic() >= self.deadline:
            self.node.get_logger().error(f"{self.name} timed out")
            return status.FAILURE
        try:
            if self.goal_future is None:
                client, goal = self.commands[self.command_index]
                if client.server_is_ready():
                    self.goal_future = client.send_goal_async(goal)
                    if isinstance(goal, GripperApplyEffort.Goal):
                        self.node.get_logger().info(f"{self.name} commanded grasp effort={goal.effort}")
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
            if isinstance(result.result, GripperApplyEffort.Result):
                self.node.get_logger().info(
                    f"{self.name} grasp result effort={result.result.effort}, "
                    f"stalled={result.result.stalled}"
                )
            error_code = getattr(result.result, "error_code", 0)
            if result.status == GoalStatus.STATUS_SUCCEEDED and error_code == 0:
                self.command_index += 1
                if self.command_index < len(self.commands):
                    self.node.get_logger().info(f"{self.name} position reached, applying grasp effort")
                    self._reset_goal()
                    return status.RUNNING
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
