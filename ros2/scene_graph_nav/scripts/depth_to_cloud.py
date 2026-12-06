#!/usr/bin/env python3
"""Depth image -> sparse PointCloud2 for Nav2's voxel layer.

Keeps every `stride`-th pixel in both directions (160 x 90 points of the ZED's
1280 x 720 at stride 8) with depth between `min_range` and `max_range`, in the
camera's optical frame; the costmap transforms the cloud into its own frame.
Expects 32FC1 depth in metres.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField


class DepthToCloud(Node):
    def __init__(self):
        super().__init__("depth_to_cloud")
        self.stride = self.declare_parameter("stride", 8).value
        self.min_range = self.declare_parameter("min_range", 0.2).value
        self.max_range = self.declare_parameter("max_range", 4.0).value
        depth_topic = self.declare_parameter("depth_topic", "/zed2i/zed_node/depth/depth_registered").value
        info_topic = self.declare_parameter("camera_info_topic", "/zed2i/zed_node/left/camera_info").value
        cloud_topic = self.declare_parameter("cloud_topic", "/scene_graph_nav/depth_points").value
        self.K = None
        self.rays = None
        self.pub = self.create_publisher(PointCloud2, cloud_topic, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, info_topic, self.on_info, 10)
        self.create_subscription(Image, depth_topic, self.on_depth, 10)

    def on_info(self, msg):
        if self.K is None:
            self.K = np.array(msg.k).reshape(3, 3)

    def on_depth(self, msg):
        if self.K is None:
            return
        if msg.encoding != "32FC1":
            self.get_logger().warn(f"depth encoding {msg.encoding}, expected 32FC1", once=True)
            return
        s = self.stride
        d = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width)[::s, ::s]
        if self.rays is None or self.rays[0].shape != d.shape:
            v, u = np.mgrid[0:msg.height:s, 0:msg.width:s].astype(np.float32)
            self.rays = ((u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1])
        ok = np.isfinite(d) & (d > self.min_range) & (d < self.max_range)
        z = d[ok]
        pts = np.stack([self.rays[0][ok] * z, self.rays[1][ok] * z, z], 1).astype(np.float32)
        cloud = PointCloud2()
        cloud.header = msg.header
        cloud.height, cloud.width = 1, len(pts)
        cloud.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                        for i, n in enumerate("xyz")]
        cloud.is_bigendian, cloud.point_step, cloud.row_step, cloud.is_dense = False, 12, 12 * len(pts), True
        cloud.data = pts.tobytes()
        self.pub.publish(cloud)


def main():
    rclpy.init()
    rclpy.spin(DepthToCloud())


if __name__ == "__main__":
    main()
