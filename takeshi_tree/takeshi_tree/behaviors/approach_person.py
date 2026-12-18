"""Approach the last confirmed human once, without continuous tracking."""

import py_trees
from py_trees.common import Access, Status
from takeshi_utils import get_robot
from tf2_ros import TransformException


class ApproachPerson(py_trees.behaviour.Behaviour):
    """Use the exact map -> human observation from the preceding search."""

    def __init__(self, node, distance=1.5, timeout_sec=60.0):
        super().__init__('ApproachPerson')
        self.node = node
        self.base = get_robot(node).base
        self.distance = distance
        self.timeout_sec = timeout_sec
        self.bb = self.attach_blackboard_client()
        for key in ('human_tf', 'detection_result'):
            self.bb.register_key(key, Access.READ)
        self.operation = None

    def initialise(self):
        self.operation = None
        self.started = self.node.get_clock().now()
        result = self.bb.detection_result if self.bb.exists('detection_result') else None
        if not (result and result[0] == 'person' and result[2] and self.bb.exists('human_tf')):
            self.node.get_logger().warning('No localized person to approach')
            return
        try:
            # Publication and this tick can precede delivery to our TF listener.
            self.operation = self.base.move_d_to(
                'human', self.distance, snapshot=self.bb.human_tf,
            )
            self.node.get_logger().info(f'Approaching human with {self.distance:.2f} m standoff')
        except (TransformException, ValueError) as error:
            self.node.get_logger().warning(f'Cannot approach human: {error}')

    def update(self):
        if self.operation is None:
            return Status.FAILURE
        if (self.node.get_clock().now() - self.started).nanoseconds / 1e9 >= self.timeout_sec:
            self.node.get_logger().warning('Human approach timed out')
            return Status.FAILURE
        if not self.operation.done():
            return Status.RUNNING
        return Status.SUCCESS if self.operation.succeeded() else Status.FAILURE

    def terminate(self, new_status):
        if self.operation is not None and new_status != Status.SUCCESS:
            self.operation.cancel()
