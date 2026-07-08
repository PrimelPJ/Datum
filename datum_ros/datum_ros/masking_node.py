"""ROS2 node: dynamic-object masking.

Runs the ONNX segmentation model on each camera frame and publishes
the dynamic-object mask that the localization node subtracts before
map matching. Model file arrives from the cloud training pipeline
(cloud/sagemaker/train.py exports it); the node watches the file
mtime and hot-swaps the session when a new model lands, so a fleet
update is just replacing one file.

Topics
------
subscribes: /camera/image_raw   sensor_msgs/Image (rgb8)
publishes:  /datum/dynamic_mask sensor_msgs/Image (mono8, 255 = dynamic)
"""

from __future__ import annotations

import os

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

from datum_core.masking import DYNAMIC_CLASS_IDS


class DatumMaskingNode(Node):
    def __init__(self):
        super().__init__("datum_masking")
        self.declare_parameter("model_path", "/opt/datum/models/masker.onnx")
        self.declare_parameter("input_size", 384)
        self._model_path = self.get_parameter("model_path").value
        self._model_mtime = 0.0
        self._session = None
        self._load_model()

        self.create_subscription(Image, "/camera/image_raw", self.on_image, 5)
        self.mask_pub = self.create_publisher(Image, "/datum/dynamic_mask", 5)
        self.create_timer(10.0, self._maybe_reload)

    def _load_model(self):
        if not os.path.exists(self._model_path):
            self.get_logger().warn(f"model not found at {self._model_path}, masking disabled")
            return
        import onnxruntime as ort

        self._session = ort.InferenceSession(
            self._model_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        self._model_mtime = os.path.getmtime(self._model_path)
        self.get_logger().info(f"loaded masking model {self._model_path}")

    def _maybe_reload(self):
        """Hot-swap when the fleet update replaces the model file."""
        if os.path.exists(self._model_path) and os.path.getmtime(self._model_path) > self._model_mtime:
            self.get_logger().info("new model detected, reloading")
            self._load_model()

    def on_image(self, msg: Image):
        if self._session is None:
            return
        size = self.get_parameter("input_size").value
        frame = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)

        # Letterbox-free simple resize; production would preserve aspect.
        import cv2

        small = cv2.resize(frame, (size, size)).astype(np.float32) / 255.0
        inp = small.transpose(2, 0, 1)[None]
        logits = self._session.run(None, {self._session.get_inputs()[0].name: inp})[0][0]
        classes = logits.argmax(axis=0)
        dynamic = np.isin(classes, list(DYNAMIC_CLASS_IDS)).astype(np.uint8) * 255
        dynamic = cv2.resize(dynamic, (msg.width, msg.height), interpolation=cv2.INTER_NEAREST)

        out = Image()
        out.header = msg.header
        out.height, out.width = msg.height, msg.width
        out.encoding = "mono8"
        out.step = msg.width
        out.data = dynamic.tobytes()
        self.mask_pub.publish(out)


def main():
    rclpy.init()
    node = DatumMaskingNode()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
