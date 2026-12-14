"""Interpret the shared detector's latest observation."""

import py_trees

from takeshi_tree.counting_catalog import spoken_label


def observed_labels(blackboard):
    """Return normalized instance labels, or None for a malformed observation."""
    log = blackboard.detections_log if blackboard.exists('detections_log') else None
    entry = log[-1] if isinstance(log, list) and log else None
    classes = entry.get('classes') if isinstance(entry, dict) else None
    poses = entry.get('poses') if isinstance(entry, dict) else None
    if (
        not isinstance(classes, list)
        or not isinstance(poses, list)
        or len(classes) != len(poses)
        or any(not isinstance(label, str) or not label.strip() for label in classes)
    ):
        return None
    return [spoken_label(label) for label in classes]


class FindDetection(py_trees.behaviour.Behaviour):
    """Record whether the requested object was seen in a successful observation."""

    def __init__(self, node, object_name, location):
        super().__init__('FindDetection')
        self.node = node
        self.object_name = object_name
        self.location = location
        self.bb = self.attach_blackboard_client()
        self.bb.register_key('detections_log', py_trees.common.Access.READ)
        self.bb.register_key('detection_result', py_trees.common.Access.WRITE)

    def update(self):
        labels = observed_labels(self.bb)
        if labels is None:
            self.bb.unset('detection_result')
            self.node.get_logger().error('Missing or malformed YOLO detection results')
            return py_trees.common.Status.FAILURE

        found = self.object_name in labels
        self.bb.detection_result = (self.object_name, self.location, found)
        self.node.get_logger().info(
            f'Looked for {self.object_name} at {self.location}: found={found}',
        )
        return py_trees.common.Status.SUCCESS
