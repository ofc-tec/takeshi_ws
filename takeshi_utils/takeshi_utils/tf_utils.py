"""Frame operations in meters and radians, with nonblocking TF lookups."""

from math import atan2, hypot

from rclpy.time import Time
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformBroadcaster, TransformListener


class Frames:
    def __init__(self, node):
        self.node = node
        self.buffer = Buffer(node=node)
        self.listener = TransformListener(self.buffer, node)
        self.publisher = TransformBroadcaster(node)

    def get_tf(self, target, reference='map', *, when=None):
        """Return target expressed in reference at a ROS time, or latest."""
        return self.buffer.lookup_transform(
            reference, target, Time() if when is None else when,
        )

    def transform_point(self, point, reference, *, when=None):
        transform = self.get_tf(point.header.frame_id, reference, when=when)
        return do_transform_point(point, transform)

    def closest_point(self, candidates, *, reference='base_link', when=None):
        """Rank (label, PointStamped) pairs by planar distance in one frame."""
        ranked = []
        for label, point in candidates:
            local = self.transform_point(point, reference, when=when)
            ranked.append((hypot(local.point.x, local.point.y), label, local))
        return min(ranked, key=lambda entry: entry[0])

    def publish_tf(self, transform):
        self.publisher.sendTransform(transform)

    def distance_to(self, target, reference='base_link'):
        p = self.get_tf(target, reference).transform.translation
        return hypot(p.x, p.y)

    def angle_to(self, target, reference='base_link'):
        p = self.get_tf(target, reference).transform.translation
        return atan2(p.y, p.x)
