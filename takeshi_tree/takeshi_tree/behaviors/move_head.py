#!/usr/bin/env python3

import math
import time
import py_trees

from rclpy.action import ActionClient
from action_msgs.msg import GoalStatus
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes

from .moveit_result import describe_moveit_result


class MoveHead(py_trees.behaviour.Behaviour):

    def __init__(self, name, node, target=(0.0, 0.0), timeout_sec=60.0, *,
                 server_wait_sec=10.0):
        super().__init__(name)

        self.node = node
        self.target = target
        self.timeout_sec = timeout_sec
        self.server_wait_sec = server_wait_sec

        self._client = ActionClient(
            node, MoveGroup, "/move_action"
        )

        self._goal_future = None
        self._goal_handle = None
        self._result_future = None
        self._start_time = None
        self._cancel_deadline = None
        self._cancel_requested = False

    def initialise(self):
        self._goal_future = None
        self._goal_handle = None
        self._result_future = None
        self._cancel_deadline = None
        self._cancel_requested = False

        if not self._client.wait_for_server(timeout_sec=self.server_wait_sec):
            self.node.get_logger().error(
                "MoveIt action server not available"
            )
            return

        try:
            target = tuple(float(value) for value in self.target)
        except (TypeError, ValueError):
            self.node.get_logger().error(
                "Head target must contain two numeric joint positions"
            )
            return

        if len(target) != 2 or not all(math.isfinite(value) for value in target):
            self.node.get_logger().error(
                "Head target must contain two finite joint positions"
            )
            return

        # Wall-clock timeout, independent of simulation time
        self._start_time = time.monotonic()

        constraints = Constraints()

        for joint_name, position in zip(
            ("head_pan_joint", "head_tilt_joint"), target
        ):
            joint_constraint = JointConstraint()
            joint_constraint.joint_name = joint_name
            joint_constraint.position = position
            joint_constraint.tolerance_above = 0.01
            joint_constraint.tolerance_below = 0.01
            joint_constraint.weight = 1.0
            constraints.joint_constraints.append(joint_constraint)

        goal = MoveGroup.Goal()
        goal.request.group_name = "head"
        goal.request.start_state.is_diff = True
        goal.request.goal_constraints = [constraints]

        goal.request.num_planning_attempts = 10
        goal.request.allowed_planning_time = 10.0
        goal.request.max_velocity_scaling_factor = 0.5
        goal.request.max_acceleration_scaling_factor = 0.5

        goal.planning_options.plan_only = False
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True

        self._goal_future = self._client.send_goal_async(
            goal,
            feedback_callback=self._feedback_callback,
        )

        self.node.get_logger().info(
            f"MoveIt: head -> {target}"
        )

    def update(self):
        status = py_trees.common.Status

        if self._goal_future is None:
            return status.FAILURE

        try:
            now = time.monotonic()
            # RECOVERY: After a timeout, wait for the goal to finish before returning failure.
            if self._cancel_deadline is None and now - self._start_time >= self.timeout_sec:
                self.node.get_logger().warn(f"{self.name}: MoveIt timeout. Waiting for goal to stop.")
                self._cancel_deadline = now + 10.0

            if self._goal_handle is None:
                if not self._goal_future.done():
                    return self._wait_for_result(now)

                self._goal_handle = self._goal_future.result()

                if not self._goal_handle.accepted:
                    self.node.get_logger().error("MoveIt goal rejected")
                    return status.FAILURE

                self.node.get_logger().info("MoveIt goal accepted")
                self._result_future = (
                    self._goal_handle.get_result_async()
                )

            if not self._result_future.done():
                if self._cancel_deadline is not None:
                    self._request_cancel()
                return self._wait_for_result(now)

            result = self._result_future.result()
            result_status = result.status
            error_code = result.result.error_code
            error = error_code.val

            self.node.get_logger().info(
                f"MoveIt result: status={result_status}, error={error}"
            )
            self.node.get_logger().info(
                f"MoveIt result details: {describe_moveit_result(result_status, error_code)}"
            )

            if self._cancel_deadline is not None:
                if result_status in (
                    GoalStatus.STATUS_CANCELED, GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_SUCCEEDED,
                ):
                    self.node.get_logger().info(
                        f"{self.name}: MoveIt goal reached terminal status after timeout",
                    )
                else:
                    self.node.get_logger().error(
                        f"{self.name}: MoveIt goal stop unconfirmed (status={result_status})",
                    )
                return status.FAILURE

            if (
                result_status == GoalStatus.STATUS_SUCCEEDED
                and error == MoveItErrorCodes.SUCCESS
            ):
                return status.SUCCESS

            return status.FAILURE

        except Exception as error:
            self.node.get_logger().error(f"MoveIt exception: {error}")
            return status.FAILURE

    def _wait_for_result(self, now):
        if self._cancel_deadline is not None and now >= self._cancel_deadline:
            self.node.get_logger().error(
                f"{self.name}: MoveIt goal stop unconfirmed after 10 seconds",
            )
            return py_trees.common.Status.FAILURE
        return py_trees.common.Status.RUNNING

    def _request_cancel(self):
        if not self._cancel_requested:
            self._cancel_requested = True
            self.node.get_logger().info("Cancelling MoveIt goal")
            try:
                self._goal_handle.cancel_goal_async()
            except Exception as error:
                self.node.get_logger().error(f"{self.name}: MoveIt cancel request failed: {error}")

    def _feedback_callback(self, feedback_msg):
        self.node.get_logger().info(
            f"MoveIt feedback: {feedback_msg.feedback.state}"
        )

    def terminate(self, new_status):
        if self._goal_handle is not None:
            if (
                self._goal_handle.accepted
                and (
                    self._result_future is None
                    or not self._result_future.done()
                )
            ):
                self._request_cancel()

        elif self._goal_future is not None and not self._cancel_requested:
            self._cancel_requested = True

            def cancel_pending(future):
                try:
                    handle = future.result()

                    if handle.accepted:
                        handle.cancel_goal_async()

                except Exception:
                    pass

            self._goal_future.add_done_callback(cancel_pending)
