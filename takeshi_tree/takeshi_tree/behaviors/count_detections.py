"""Count matching instances in the latest YOLO observation."""

import py_trees


FRUITS = {
    'apple', 'banana', 'lemon', 'pear',
    'plum', 'orange', 'strawberry', 'peach',
}
CATEGORIES = {'fruit': FRUITS}


class CountDetections(py_trees.behaviour.Behaviour):
    """Store the number of matching detections on the shared blackboard."""

    def __init__(self, node, category):
        super().__init__('CountDetections')
        if not isinstance(category, str) or category.strip().casefold() not in CATEGORIES:
            raise ValueError(f'Unknown detection category {category!r}')

        self.node = node
        self.category = category.strip().casefold()
        self.bb = self.attach_blackboard_client()
        self.bb.register_key('detections_log', py_trees.common.Access.READ)
        self.bb.register_key('count', py_trees.common.Access.WRITE)

    def update(self):
        """Count each matching class in a completed, well-formed observation."""
        log = self.bb.detections_log if self.bb.exists('detections_log') else None
        entry = log[-1] if isinstance(log, list) and log else None
        classes = entry.get('classes') if isinstance(entry, dict) else None
        poses = entry.get('poses') if isinstance(entry, dict) else None

        if (
            not isinstance(classes, list)
            or not isinstance(poses, list)
            or len(classes) != len(poses)
            or any(not isinstance(label, str) or not label.strip() for label in classes)
        ):
            self.bb.unset('count')
            self.node.get_logger().error('Missing or malformed YOLO detection results')
            return py_trees.common.Status.FAILURE

        labels = [label.strip().casefold() for label in classes]
        matches = [label for label in labels if label in CATEGORIES[self.category]]
        self.bb.count = len(matches)
        self.node.get_logger().info(f'Counted {len(matches)} {self.category}: {matches}')
        return py_trees.common.Status.SUCCESS
