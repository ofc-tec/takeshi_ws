"""Count matching instances in the latest YOLO observation."""

import py_trees


from takeshi_tree.behaviors.detection_result import observed_labels
from takeshi_tree.counting_catalog import CountingCategory, resolve_category


class CountDetections(py_trees.behaviour.Behaviour):
    """Store the number of matching detections on the shared blackboard."""

    def __init__(self, node, category):
        super().__init__('CountDetections')
        self.node = node
        self.category = (
            category if isinstance(category, CountingCategory)
            else resolve_category(node.counting_catalog, category)
        )
        self.bb = self.attach_blackboard_client()
        self.bb.register_key('detections_log', py_trees.common.Access.READ)
        self.bb.register_key('count', py_trees.common.Access.WRITE)
        self.bb.register_key('count_label', py_trees.common.Access.WRITE)

    def update(self):
        """Count each matching class in a completed, well-formed observation."""
        labels = observed_labels(self.bb)
        if labels is None:
            self.bb.unset('count')
            self.bb.unset('count_label')
            self.node.get_logger().error('Missing or malformed YOLO detection results')
            return py_trees.common.Status.FAILURE

        matches = [label for label in labels if label in self.category.labels]
        self.bb.count = len(matches)
        label = self.category.singular if len(matches) == 1 else self.category.plural
        self.bb.count_label = label
        self.node.get_logger().info(f'Counted {len(matches)} {label}: {matches}')
        return py_trees.common.Status.SUCCESS
