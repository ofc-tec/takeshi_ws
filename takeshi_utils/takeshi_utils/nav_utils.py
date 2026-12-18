"""Planar goal geometry and cancellable Toyota navigation operations."""

from math import atan2, cos, hypot, isfinite, sin
from time import monotonic

from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.time import Time


def approach_pose(base, target, distance):
    """Face the target and stop short. Never back away if already close."""
    if not isfinite(distance) or distance < 0:
        raise ValueError('Expected a finite nonnegative standoff')
    dx, dy = target.x - base.x, target.y - base.y
    radius = hypot(dx, dy)
    if radius < 1e-6:
        raise ValueError('Cannot determine bearing at the target origin')
    travel = max(0.0, radius - distance)
    return base.x + travel * dx / radius, base.y + travel * dy / radius, atan2(dy, dx)


def alignment_pose(base, target):
    """Project the base onto the target X axis and match its heading."""
    p, q = target.translation, target.rotation
    yaw = atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
    along = (base.x - p.x) * cos(yaw) + (base.y - p.y) * sin(yaw)
    return p.x + along * cos(yaw), p.y + along * sin(yaw), yaw


class Navigation:
    """Poll done() while spinning the node. Cancellation includes late acceptance."""

    def __init__(self, node, client, goal, server_wait_sec):
        self.node = node
        self.client = client
        self.goal = goal
        self.deadline = monotonic() + server_wait_sec
        self.acceptance = None
        self.result = None
        self.handle = None
        self.success = None
        self.done()

    def done(self):
        if self.success is not None:
            return True
        try:
            if self.acceptance is None:
                if not self.client.server_is_ready():
                    if monotonic() < self.deadline:
                        return False
                    raise RuntimeError('Navigation server unavailable')
                self.goal.pose.header.stamp = self.node.get_clock().now().to_msg()
                self.acceptance = self.client.send_goal_async(self.goal)
            if not self.acceptance.done():
                return False
            if self.handle is None:
                self.handle = self.acceptance.result()
                if not self.handle.accepted:
                    raise RuntimeError('Navigation goal rejected')
                self.result = self.handle.get_result_async()
            if not self.result.done():
                return False
            reply = self.result.result()
            code = reply.result.error_code
            self.node.get_logger().info(f'Nav result: status={reply.status}, error={code}')
            self.success = reply.status == GoalStatus.STATUS_SUCCEEDED and code == 0
        except Exception as error:
            self.node.get_logger().error(f'Navigation failed: {error}')
            self.cancel()
        return True

    def succeeded(self):
        return self.success is True

    def cancel(self):
        if self.success is not None:
            return
        self.success = False
        if self.acceptance is None:
            return

        def stop(future):
            try:
                handle = future.result()
                if handle.accepted:
                    handle.cancel_goal_async()
            except Exception as error:
                self.node.get_logger().warning(f'Navigation cancellation failed: {error}')

        if self.acceptance.done():
            stop(self.acceptance)
        else:
            self.acceptance.add_done_callback(stop)


class Base:
    def __init__(self, node, frames):
        self.node = node
        self.tf = frames
        self.client = ActionClient(node, NavigateToPose, '/move_base/move')

    def move_base(self, x, y, yaw, frame='map', *, server_wait_sec=1.0):
        if not frame or not all(map(isfinite, (x, y, yaw))):
            raise ValueError('Invalid navigation goal')
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = frame
        pose = goal.pose.pose
        pose.position.x, pose.position.y = float(x), float(y)
        pose.orientation.z, pose.orientation.w = sin(yaw / 2), cos(yaw / 2)
        return Navigation(self.node, self.client, goal, server_wait_sec)

    def _poses(self, target, max_age, snapshot=None):
        frame = self.tf.get_tf(target) if snapshot is None else snapshot
        if snapshot is not None and (
            frame.header.frame_id != 'map' or frame.child_frame_id != target
            or not (frame.header.stamp.sec or frame.header.stamp.nanosec)
        ):
            raise ValueError(f'Expected a stamped map -> {target} observation')
        stamp = Time.from_msg(frame.header.stamp)
        if stamp.nanoseconds and max_age is not None:
            age = (self.node.get_clock().now().nanoseconds - stamp.nanoseconds) / 1e9
            if not 0 <= age <= max_age:
                raise ValueError(f'{target} transform age {age:.2f}s outside allowed range')
        return self.tf.get_tf('base_link').transform.translation, frame.transform

    def move_d_to(self, target, distance=1.5, *, max_age=5.0, snapshot=None):
        """Use an exact observation when provided, otherwise look up the latest TF."""
        base, frame = self._poses(target, max_age, snapshot)
        return self.move_base(*approach_pose(base, frame.translation, distance))

    def line_up_tf(self, target, *, max_age=5.0):
        """Align with an oriented target using the navigation planner."""
        base, frame = self._poses(target, max_age)
        return self.move_base(*alignment_pose(base, frame))
