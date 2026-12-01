#!/usr/bin/env python3
"""Record the Go2's onboard camera and pose while it drives in Isaac Sim.

Runs INSIDE the isaac-go2-ros2 container, with ROS 2 Humble's own Python
(/usr/bin/python3, not the conda one; see sim_record_run.sh). It needs only
rclpy and the standard library. Until it gets SIGINT or SIGTERM, it writes:

    <out>/frames/000000.jpg ...   the compressed camera frames, as published
    <out>/frames.csv              frame, stamp (sim s), x, y, yaw of the latest odom (sim frame)
    <out>/odom.csv                every odom message: stamp, x, y, yaw

scripts/make_sim_video.py turns this into the side-by-side video.
"""
import argparse
import csv
import math
import os
import signal

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage


def stamp_s(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


class Recorder(Node):
    def __init__(self, out, image_topic, odom_topic):
        super().__init__("sim_camera_recorder")
        self.out = out
        os.makedirs(os.path.join(out, "frames"), exist_ok=True)
        self.frames_f = open(os.path.join(out, "frames.csv"), "w", newline="")
        self.odom_f = open(os.path.join(out, "odom.csv"), "w", newline="")
        self.frames_csv = csv.writer(self.frames_f)
        self.odom_csv = csv.writer(self.odom_f)
        self.frames_csv.writerow(["frame", "stamp", "x", "y", "yaw"])
        self.odom_csv.writerow(["stamp", "x", "y", "yaw"])
        self.pose = None
        self.n = 0
        self.create_subscription(CompressedImage, image_topic, self.on_image, qos_profile_sensor_data)
        self.create_subscription(Odometry, odom_topic, self.on_odom, 50)
        self.get_logger().info(f"recording {image_topic} + {odom_topic} -> {out}")

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.pose = (p.x, p.y, yaw)
        self.odom_csv.writerow([f"{stamp_s(msg):.3f}", f"{p.x:.4f}", f"{p.y:.4f}", f"{yaw:.4f}"])
        self.odom_f.flush()

    def on_image(self, msg):
        if self.pose is None:          # no pose yet: the frame could not be placed on the map
            return
        with open(os.path.join(self.out, "frames", f"{self.n:06d}.jpg"), "wb") as f:
            f.write(bytes(msg.data))
        x, y, yaw = self.pose
        self.frames_csv.writerow([self.n, f"{stamp_s(msg):.3f}", f"{x:.4f}", f"{y:.4f}", f"{yaw:.4f}"])
        self.frames_f.flush()          # sim_record_run.sh watches this file to know recording started
        self.n += 1

    def close(self):
        self.frames_f.close()
        self.odom_f.close()
        self.get_logger().info(f"saved {self.n} frames")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--image_topic", default="/zed2i/zed_node/left/image_rect_color/compressed")
    ap.add_argument("--odom_topic", default="/unitree_go2/odom")
    args = ap.parse_args()

    rclpy.init()
    node = Recorder(args.out, args.image_topic, args.odom_topic)
    stop = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.append(1))
    try:
        while rclpy.ok() and not stop:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
