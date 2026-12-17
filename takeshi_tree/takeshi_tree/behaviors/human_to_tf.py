"""Localize the nearest YOLO person during a bounded, stationary head view."""

import math
from time import monotonic

from geometry_msgs.msg import PointStamped, TransformStamped
import py_trees
from py_trees.common import Access, Status
from rclpy.time import Time
from robotino_interfaces.srv import YoloDetect
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener


class HumanFrames:
    """Share one listener, broadcaster and YOLO client across views and plans."""

    def __init__(self, node):
        self.buffer = Buffer(node=node)
        self.listener = TransformListener(self.buffer, node)
        self.publisher = TransformBroadcaster(node)
        self.client = node.create_client(YoloDetect, 'yolo_detect')

    def closest(self, response):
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
            transform = self.buffer.lookup_transform('base_link', pose.header.frame_id, when)
            point = do_transform_point(PointStamped(header=pose.header, point=p), transform)
            candidates.append(point)
        if not candidates:
            return None
        nearest = min(candidates, key=lambda p: math.hypot(p.point.x, p.point.y))
        transform = self.buffer.lookup_transform('map', 'base_link', when)
        position = do_transform_point(nearest, transform).point
        result = TransformStamped()
        result.header.frame_id = 'map'
        result.header.stamp = stamp
        result.child_frame_id = 'human'
        translation = result.transform.translation
        translation.x, translation.y, translation.z = position.x, position.y, position.z
        result.transform.rotation.w = 1.0
        return result


class HumanToTF(py_trees.behaviour.Behaviour):
    """Retry YOLO and TF without blocking tree ticks or moving the head."""

    def __init__(self, node, location, timeout_sec=4.0):
        super().__init__('HumanToTF')
        self.node = node
        self.location = location
        self.timeout_sec = timeout_sec
        if '_human_frames' not in vars(node):
            node._human_frames = HumanFrames(node)
        self.frames = node._human_frames
        self.bb = self.attach_blackboard_client()
        for key in ('detection_result', 'detections_log', 'human_tf'):
            self.bb.register_key(key, Access.WRITE)
        self.future = None

    def initialise(self):
        self.bb.unset('human_tf')
        self.bb.unset('detection_result')
        self.deadline = monotonic() + self.timeout_sec
        self.retry_at = 0.0
        self.pending = None
        self.empty_view = False
        self.problem = 'no usable camera response'

    def update(self):
        now = monotonic()
        if now >= self.deadline:
            if self.empty_view:
                self.bb.detection_result = ('person', self.location, False)
            else:
                self.node.get_logger().warning(f'HumanToTF timed out: {self.problem}')
            return Status.FAILURE

        if self.pending is None:
            if self.future is None:
                if now < self.retry_at or not self.frames.client.service_is_ready():
                    return Status.RUNNING
                self.future = self.frames.client.call_async(YoloDetect.Request())
                self.retry_at = now + 0.2
            if not self.future.done():
                return Status.RUNNING
            try:
                response = self.future.result()
            except Exception as error:
                self.problem = str(error)
                return Status.RUNNING
            finally:
                self.future = None
            if response is None or len(response.class_names) != len(response.poses):
                return Status.RUNNING
            header = response.detections.header
            if not header.frame_id or not (header.stamp.sec or header.stamp.nanosec):
                return Status.RUNNING
            self.bb.detections_log = [
                {'classes': list(response.class_names), 'poses': list(response.poses)}
            ]
            if not any(label.strip().lower() == 'person' for label in response.class_names):
                self.empty_view = True
                return Status.RUNNING
            self.empty_view = False
            self.pending = response
            self.tf_retry_until = now + 0.5

        try:
            target = self.frames.closest(self.pending)
        except TransformException as error:
            self.problem = str(error)
            if now >= self.tf_retry_until:
                self.pending = None
            return Status.RUNNING
        self.pending = None
        if target is None:
            self.problem = 'person without valid depth'
            return Status.RUNNING

        self.frames.publisher.sendTransform(target)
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
