"""ROS2 node: map-relative localization.

Thin shell over datum_core.LocalizationPipeline. All math lives in
datum_core so this file is pure plumbing: subscriptions in, fused
pose out. Requires ROS2 Jazzy (rclpy); everything it wraps runs and
is tested without ROS.

Topics
------
subscribes:
  /odom                nav_msgs/Odometry        body-frame increments
  /datum/features      sensor_msgs/PointCloud2  ground-plane feature points
  /datum/dynamic_mask  sensor_msgs/Image        mono8, nonzero = dynamic
publishes:
  /datum/pose          geometry_msgs/PoseWithCovarianceStamped
  /datum/diagnostics   diagnostic_msgs/DiagnosticArray

The pose topic is shaped for Nav2: point amcl_pose or the controller
server's localization source at /datum/pose and the rest of the Nav2
stack is unchanged.
"""

from __future__ import annotations

import math

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2
from sensor_msgs_py import point_cloud2

from datum_core import LocalizationPipeline, LocalTileStore, PoseEKF, TileClient


class DatumLocalizationNode(Node):
    def __init__(self):
        super().__init__("datum_localization")
        self.declare_parameter("tile_dir", "/opt/datum/tiles")
        self.declare_parameter("tile_backend", "local")  # local | s3
        self.declare_parameter("s3_bucket", "")
        self.declare_parameter("ddb_table", "")

        backend = self.get_parameter("tile_backend").value
        if backend == "s3":
            from datum_core.map_client import S3TileStore

            store = S3TileStore(
                bucket=self.get_parameter("s3_bucket").value,
                table=self.get_parameter("ddb_table").value,
            )
        else:
            store = LocalTileStore(self.get_parameter("tile_dir").value)

        self.pipeline = LocalizationPipeline(TileClient(store), PoseEKF())
        self._last_odom = None
        self._latest_mask: np.ndarray | None = None

        self.create_subscription(Odometry, "/odom", self.on_odom, 20)
        self.create_subscription(Image, "/datum/dynamic_mask", self.on_mask, 5)
        self.create_subscription(PointCloud2, "/datum/features", self.on_features, 5)
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, "/datum/pose", 10)
        self.diag_pub = self.create_publisher(DiagnosticArray, "/datum/diagnostics", 5)

    def on_odom(self, msg: Odometry):
        if self._last_odom is not None:
            dx = msg.pose.pose.position.x - self._last_odom.pose.pose.position.x
            dy = msg.pose.pose.position.y - self._last_odom.pose.pose.position.y
            dyaw = _yaw(msg.pose.pose.orientation) - _yaw(self._last_odom.pose.pose.orientation)
            self.pipeline.on_odometry(dx, dy, dyaw)
        self._last_odom = msg

    def on_mask(self, msg: Image):
        self._latest_mask = (
            np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width) > 0
        )

    def on_features(self, msg: PointCloud2):
        points = np.array(
            [[p[0], p[1]] for p in point_cloud2.read_points(msg, field_names=("x", "y"))]
        )
        result = self.pipeline.process_frame(points, self._latest_mask, pixel_points=None)

        out = PoseWithCovarianceStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = "map"
        out.pose.pose.position.x = float(result.pose[0])
        out.pose.pose.position.y = float(result.pose[1])
        out.pose.pose.orientation.z = math.sin(result.pose[2] / 2)
        out.pose.pose.orientation.w = math.cos(result.pose[2] / 2)
        self.pose_pub.publish(out)

        status = DiagnosticStatus(
            name="datum/localization",
            level=DiagnosticStatus.OK if result.matched else DiagnosticStatus.WARN,
            message=result.reason,
        )
        status.values = [
            KeyValue(key="static_points", value=str(result.static_points)),
            KeyValue(key="dynamic_points_rejected", value=str(result.dynamic_points)),
            KeyValue(key="match_rmse_m", value=f"{result.rmse:.3f}"),
        ]
        arr = DiagnosticArray()
        arr.status = [status]
        self.diag_pub.publish(arr)


def _yaw(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def main():
    rclpy.init()
    node = DatumLocalizationNode()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
