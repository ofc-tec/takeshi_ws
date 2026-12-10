from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from py_trees_ros.action_clients import FromCallback
from trajectory_msgs.msg import JointTrajectoryPoint


class SetJointValues(FromCallback):
    """Send joint positions to a FollowJointTrajectory controller."""

    def __init__(self, name, action_name, joint_names, joint_values):
        super().__init__(
            name=name,
            action_type=FollowJointTrajectory,
            action_name=action_name,
            wait_for_server_timeout_sec=0.0,
        )
        self.joint_names = joint_names
        self.joint_values = joint_values

    def get_goal(self):
        if not self.action_client.server_is_ready():
            self.node.get_logger().error(f"{self.name}: joint trajectory controller is unavailable")
            return None
        try:
            positions = self.joint_values()
        except ValueError as error:
            self.node.get_logger().error(f"{self.name}: {error}")
            return None
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = self.joint_names
        goal.trajectory.points = [
            JointTrajectoryPoint(positions=positions, time_from_start=Duration(sec=2))
        ]
        return goal

    def send_goal_request(self, goal):
        self.node.get_logger().info(f"{self.name}: sending trajectory to {self.action_name}")
        super().send_goal_request(goal)

    def goal_response_callback(self, future):
        super().goal_response_callback(future)
        if self.goal_handle is not None and self.goal_handle.accepted:
            self.node.get_logger().info(f"{self.name}: trajectory accepted, waiting for result")
        else:
            self.node.get_logger().error(f"{self.name}: controller did not accept the trajectory")

    def get_result_callback(self, future):
        super().get_result_callback(future)
        result = self.result_message.result
        self.node.get_logger().info(
            f"{self.name}: trajectory result {self.result_status_string}, "
            f"error_code={result.error_code}, error_string={result.error_string!r}"
        )
