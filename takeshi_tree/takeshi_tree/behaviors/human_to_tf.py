"""Localize one or all YOLO people during a bounded, stationary head view."""

import math
from time import monotonic

from geometry_msgs.msg import PointStamped, TransformStamped
import py_trees
from py_trees.common import Access, Status
from rclpy.time import Time
from robotino_interfaces.srv import YoloDetect
from takeshi_utils import get_robot
from tf2_ros import TransformException


class HumanToTF(py_trees.behaviour.Behaviour):
    """Retry YOLO and TF without blocking tree ticks or moving the head."""

    def __init__(self, node, location, timeout_sec=4.0, *, collect=False):
        super().__init__('HumanToTF')
        self.node = node
        self.location = location
        self.collect = collect
        self.timeout_sec = timeout_sec
        robot = get_robot(node)
        self.frames = robot.tf
        self.client = robot.service_client(YoloDetect, 'yolo_detect')
        self.bb = self.attach_blackboard_client()
        for key in ('detection_result', 'detections_log', 'human_tf'):
            self.bb.register_key(key, Access.WRITE)
        self.future = None

    def _localize(self, response):
        # YOLO stamps poses at inference completion. Use the source image time
        # for both transforms so subsequent head motion cannot shift the target.
        stamp = response.detections.header.stamp
        when = Time.from_msg(stamp)
        candidates = []
        for label, pose in zip(response.class_names, response.poses):
            if label.strip().lower() != 'person' or not pose.header.frame_id:
                continue
            p = pose.pose.position
            if not all(map(math.isfinite, (p.x, p.y, p.z))) or not any((p.x, p.y, p.z)):
                continue
            candidates.append((label, PointStamped(header=pose.header, point=p)))
        if not candidates:
            return None
        if self.collect:
            return [self._snapshot(point, when, stamp, f'human_{i}')
                    for i, (_, point) in enumerate(candidates)]
        _, _, nearest = self.frames.closest_point(candidates, when=when)
        return self._snapshot(nearest, when, stamp, 'human')

    def _snapshot(self, nearest, when, stamp, name):
        position = self.frames.transform_point(nearest, 'map', when=when).point
        result = TransformStamped()
        result.header.frame_id = 'map'
        result.header.stamp = stamp
        result.child_frame_id = name
        translation = result.transform.translation
        translation.x, translation.y, translation.z = position.x, position.y, position.z
        result.transform.rotation.w = 1.0
        return result

    def initialise(self):
        self.candidates = []
        self.bb.unset('human_tf')
        self.bb.unset('detection_result')
        self.deadline = monotonic() + self.timeout_sec
        self.retry_at = 0.0
        self.pending = None
        self.empty_view = False
        self.problem = 'YOLO service unavailable'
        self.first_request = True
        self.first_reply_deadline = self.deadline

    def update(self):
        now = monotonic()
        # Cold model startup can take longer than an entire empty-view scan.
        # Only extend the first in-flight request, never subsequent misses.
        deadline = self.deadline
        if self.future is not None:
            deadline = max(deadline, self.first_reply_deadline)
        if self.pending is not None:
            deadline = max(deadline, self.tf_retry_until)
        if now >= deadline:
            if self.empty_view:
                self.bb.detection_result = ('person', self.location, False)
            else:
                self.node.get_logger().warning(f'HumanToTF timed out: {self.problem}')
            return Status.FAILURE

        if self.pending is None:
            if self.future is None:
                if now < self.retry_at or not self.client.service_is_ready():
                    return Status.RUNNING
                self.future = self.client.call_async(YoloDetect.Request())
                if self.first_request:
                    self.first_request = False
                    self.first_reply_deadline = now + 15.0
                    self.problem = 'still waiting for the first /yolo_detect reply'
                self.retry_at = now + 0.2
            if not self.future.done():
                return Status.RUNNING
            try:
                self.first_reply_deadline = self.deadline
                response = self.future.result()
            except Exception as error:
                self.problem = str(error)
                return Status.RUNNING
            finally:
                self.future = None
            if response is None or len(response.class_names) != len(response.poses):
                self.problem = 'missing or misaligned YOLO response'
                return Status.RUNNING
            header = response.detections.header
            if not header.frame_id or not (header.stamp.sec or header.stamp.nanosec):
                self.problem = 'missing camera frame or timestamp'
                return Status.RUNNING
            self.bb.detections_log = [
                {'classes': list(response.class_names), 'poses': list(response.poses)}
            ]
            if not any(label.strip().lower() == 'person' for label in response.class_names):
                self.empty_view = True
                return Status.RUNNING
            self.empty_view = False
            self.pending = response
            # Keep this image while TF catches up. Replacing it with a newer
            # frame on every retry can keep the lookup ahead of the buffer.
            self.tf_retry_until = max(self.deadline, now + 2.0)

        try:
            target = self._localize(self.pending)
        except TransformException as error:
            self.problem = str(error)
            return Status.RUNNING
        self.pending = None
        if target is None:
            self.problem = 'person without valid depth'
            return Status.RUNNING

        if self.collect:
            self.candidates = target
            for candidate in target:
                self.frames.publish_tf(candidate)
            return Status.SUCCESS
        self.frames.publish_tf(target)
        self.bb.human_tf = target
        self.bb.detection_result = ('person', self.location, True)
        p = target.transform.translation
        self.node.get_logger().info(f'map -> human: ({p.x:.2f}, {p.y:.2f}, {p.z:.2f}) m')
        return Status.SUCCESS

    def terminate(self, new_status):
        if self.future is not None and not self.future.done():
            self.future.cancel()
        self.future = None
        self.pending = None
