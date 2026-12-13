"""Execute a validated GPSR plan on the task manager's ROS node."""

import json

import py_trees
from py_trees.common import Access, Status

from takeshi_tree.plan_to_bt import build_gpsr_tree


class ExecuteGpsrPlan(py_trees.behaviour.Behaviour):
    """Build a subtree from the blackboard and tick it once per outer tick."""

    def __init__(self, node):
        super().__init__("ExecuteGpsrPlan")
        self.node = node
        self.bb = self.attach_blackboard_client()
        self.bb.register_key(key="gpsr_plan_json", access=Access.READ)
        self.subtree = None

    def initialise(self):
        """Set up a fresh subtree before allowing any action to tick."""
        self._reset_subtree()
        try:
            plan = json.loads(self.bb.gpsr_plan_json)
            root = build_gpsr_tree(plan, self.node)
        except (KeyError, TypeError, ValueError) as error:
            self.node.get_logger().error(f"Invalid GPSR plan: {error}")
            return

        self.subtree = py_trees.trees.BehaviourTree(root)
        try:
            self.subtree.setup(node=self.node)
        except Exception as error:
            self.node.get_logger().error(f"GPSR subtree setup failed: {error}")
            self._reset_subtree()

    def update(self):
        """Advance the subtree while the task manager continues spinning ROS."""
        if self.subtree is None:
            return Status.FAILURE
        try:
            self.subtree.tick()
        except Exception as error:
            self.node.get_logger().error(f"GPSR subtree tick failed: {error}")
            self._reset_subtree()
            return Status.FAILURE
        status = self.subtree.root.status
        if status in (Status.SUCCESS, Status.FAILURE):
            self.node.get_logger().info(f"GPSR execution finished with {status.name}")
        return status

    def terminate(self, new_status):
        """Propagate interruption to the active skill."""
        if new_status == Status.INVALID:
            self._reset_subtree()

    def shutdown(self):
        """Invalidate the subtree before the shared ROS node shuts down."""
        self._reset_subtree()

    def _reset_subtree(self):
        if self.subtree is not None:
            subtree, self.subtree = self.subtree, None
            subtree.root.stop(Status.INVALID)
            subtree.shutdown()
