#!/usr/bin/env python3

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy,
)

from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformException, TransformListener


INPUT_TOPIC = '/head_rgbd_sensor/depth_registered/rectified_points'
OUTPUT_TOPIC = '/takeshi/octomap_points'
FLOOR_FRAME = 'base_footprint'
FLOOR_CLEARANCE_M = 0.03


class CloudRepublisher(Node):

    def __init__(self):
        super().__init__('cloud_republisher')

        qos_in = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE
        )

        qos_out = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE
        )

        self.pub = self.create_publisher(
            PointCloud2,
            OUTPUT_TOPIC,
            qos_out
        )

        self.tf_buffer = Buffer(node=self)
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.pending_cloud = None
        self.retry_timer = self.create_timer(
            0.02, self.publish_pending, clock=Clock(clock_type=ClockType.STEADY_TIME)
        )

        self.sub = self.create_subscription(
            PointCloud2,
            INPUT_TOPIC,
            self.callback,
            qos_in
        )

        self.get_logger().info(
            f'Cloud republisher ready: {INPUT_TOPIC} -> {OUTPUT_TOPIC}, '
            f'keeping points above {FLOOR_CLEARANCE_M:.2f} m in {FLOOR_FRAME}'
        )

    def callback(self, msg):
        self.pending_cloud = msg
        self.publish_pending()

    def publish_pending(self):
        msg = self.pending_cloud
        if msg is None:
            return

        try:
            transform = self.tf_buffer.lookup_transform(
                FLOOR_FRAME, msg.header.frame_id, Time.from_msg(msg.header.stamp)
            ).transform
        except TransformException as error:
            self.get_logger().debug(
                f'Waiting for floor-filter TF: {error}', throttle_duration_sec=5.0
            )
            return

        self.pending_cloud = None
        xyz = point_cloud2.read_points_numpy(
            msg,
            field_names=("x", "y", "z"),
            skip_nans=True,
        )

        # Compute only the Z row of the rotation. Keep the original sensor
        # frame and timestamp so OctoMap still raycasts from the camera.
        q = transform.rotation
        height = (
            2.0 * (q.x * q.z - q.w * q.y) * xyz[:, 0]
            + 2.0 * (q.y * q.z + q.w * q.x) * xyz[:, 1]
            + (1.0 - 2.0 * (q.x * q.x + q.y * q.y)) * xyz[:, 2]
            + transform.translation.z
        )
        cloud = point_cloud2.create_cloud_xyz32(
            msg.header, xyz[height > FLOOR_CLEARANCE_M]
        )
        self.pub.publish(cloud)


def main(args=None):

    rclpy.init(args=args)

    node = CloudRepublisher()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
