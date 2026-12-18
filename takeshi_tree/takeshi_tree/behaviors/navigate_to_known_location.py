"""Run a named navigation operation on the executor's shared base interface."""

import py_trees
from py_trees.common import Status
from takeshi_utils import get_robot

from takeshi_tree.known_locations import navigation_pose


class NavToKnownLocation(py_trees.behaviour.Behaviour):
    def __init__(self, name, node, location_name, timeout_sec=60.0, *,
                 server_wait_sec=1.0, pose=None):
        super().__init__(name)
        self.node = node
        self.base = get_robot(node).base
        self.location_name = location_name
        self.pose = pose
        self.timeout_sec = float(timeout_sec)
        self.server_wait_sec = server_wait_sec
        self.operation = None

    def initialise(self):
        self.operation = None
        self.started = self.node.get_clock().now()
        try:
            pose = self.pose or navigation_pose(
                getattr(self.node, 'known_locations', {}), self.location_name,
            )
            self.operation = self.base.move_base(*pose, server_wait_sec=self.server_wait_sec)
            self.node.get_logger().info(f'NavTo {self.location_name!r} → {pose}')
        except ValueError as error:
            self.node.get_logger().error(str(error))

    def update(self):
        if self.operation is None:
            return Status.FAILURE
        elapsed = (self.node.get_clock().now() - self.started).nanoseconds / 1e9
        if elapsed > self.timeout_sec:
            self.node.get_logger().warning('Navigation timeout')
            return Status.FAILURE
        if not self.operation.done():
            return Status.RUNNING
        return Status.SUCCESS if self.operation.succeeded() else Status.FAILURE

    def terminate(self, new_status):
        if self.operation is not None and new_status != Status.SUCCESS:
            self.operation.cancel()
