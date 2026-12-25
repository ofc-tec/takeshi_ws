"""Classify the current camera view once, without blocking the GPSR tree."""

from time import monotonic

import py_trees
from py_trees.common import Access, Status
from robotino_interfaces.srv import PoseDetect
from takeshi_utils import get_robot

from takeshi_tree.pose_classifier import classify


LABELS = {
    'standing': 'standing', 'sitting': 'sitting', 'lying': 'lying down',
    'raising_left_arm': 'raising their left arm',
    'raising_right_arm': 'raising their right arm',
    'pointing_left': 'pointing left', 'pointing_right': 'pointing right',
    'waving': 'waving',
}


class ClassifyPose(py_trees.behaviour.Behaviour):
    """Store all classifications and count people matching one GPSR label."""

    def __init__(self, node, label, *, require_match=False):
        super().__init__(f'ClassifyPose_{label}')
        self.node = node
        self.label = label
        self.require_match = require_match
        self.client = get_robot(node).service_client(PoseDetect, '/pose_detect')
        self.future = None
        self.bb = self.attach_blackboard_client()
        for key in ('pose_results', 'count', 'count_label', 'detection_result'):
            self.bb.register_key(key, Access.WRITE)

    def initialise(self):
        for key in ('pose_results', 'count', 'count_label', 'detection_result'):
            self.bb.unset(key)
        self.deadline = monotonic() + 30.0

    def update(self):
        if monotonic() >= self.deadline:
            self.node.get_logger().error('/pose_detect timed out')
            return Status.FAILURE
        try:
            if self.future is None:
                if not self.client.service_is_ready():
                    return Status.RUNNING
                request = PoseDetect.Request(min_confidence=0.3, want_3d=False)
                self.future = self.client.call_async(request)
            if not self.future.done():
                return Status.RUNNING
            people = classify(self.future.result())
        except Exception as error:
            self.node.get_logger().error(f'Pose classification failed: {error}')
            return Status.FAILURE

        self.bb.pose_results = people
        count = sum(self.label == p.posture or self.label in p.gestures for p in people)
        self.bb.count = count
        noun = 'person' if count == 1 else 'people'
        self.bb.count_label = f'{noun} {LABELS[self.label]}'
        self.node.get_logger().info(f'Counted {count} {self.bb.count_label}')
        if self.require_match and not count:
            return Status.FAILURE
        return Status.SUCCESS

    def terminate(self, new_status):
        if self.future is not None and not self.future.done():
            self.future.cancel()
        self.future = None
