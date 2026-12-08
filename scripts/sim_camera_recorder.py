#!/usr/bin/env python3
"""Record the Go2's onboard camera and pose while it drives in Isaac Sim.

Runs INSIDE the isaac-go2-ros2 container, with ROS 2 Humble's own Python
(/usr/bin/python3, not the conda one; see sim_record_run.sh). It needs only
rclpy and the standard library (numpy and cv2 too with --depth). Until it gets
SIGINT or SIGTERM, or until --spin_deg is done, it writes:

    <out>/frames/000000.jpg ...   the compressed camera frames, as published
    <out>/frames.csv              frame, stamp (sim s), x, y, yaw, z, roll, pitch of the latest odom (sim frame)
    <out>/odom.csv                every odom message: stamp, x, y, yaw
    <out>/depth/000000.png ...    with --depth: the depth image nearest every --depth_every'th frame, uint16 mm
    <out>/camera.json             with --depth: fx fy cx cy width height of the left camera

--spin_deg D turns the robot in place by D degrees (counter-clockwise) while
recording and then stops: the robot looks all around the place it stands at
(scripts/sim_go_to.sh --search). --drive_m D walks it straight by D metres
instead (negative: backwards), e.g. to back away from furniture it got stuck on.

scripts/make_sim_video.py turns this into the side-by-side video.
"""
import argparse
import csv
import json
import math
import os
import signal

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image


def stamp_s(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Recorder(Node):
    def __init__(self, out, image_topic, odom_topic, depth_topic=None, info_topic=None,
                 cmd_topic=None, spin_deg=0.0, spin_rate=0.6, depth_every=5, drive_m=0.0, drive_speed=0.3,
                 spin_accel=0.8):
        super().__init__("sim_camera_recorder")
        self.out = out
        os.makedirs(os.path.join(out, "frames"), exist_ok=True)
        self.frames_f = open(os.path.join(out, "frames.csv"), "w", newline="")
        self.odom_f = open(os.path.join(out, "odom.csv"), "w", newline="")
        self.frames_csv = csv.writer(self.frames_f)
        self.odom_csv = csv.writer(self.odom_f)
        self.frames_csv.writerow(["frame", "stamp", "x", "y", "yaw", "z", "roll", "pitch"])
        self.odom_csv.writerow(["stamp", "x", "y", "yaw"])
        self.pose = None
        self.n = 0
        self.depth = None              # latest depth message
        self.with_depth = bool(depth_topic)
        self.depth_every = max(1, depth_every)
        self.create_subscription(CompressedImage, image_topic, self.on_image, qos_profile_sensor_data)
        self.create_subscription(Odometry, odom_topic, self.on_odom, 50)
        if depth_topic:
            os.makedirs(os.path.join(out, "depth"), exist_ok=True)
            self.create_subscription(Image, depth_topic, self.on_depth, qos_profile_sensor_data)
            self.create_subscription(CameraInfo, info_topic, self.on_info, 10)
        # look around: turn in place by spin_deg, then stop
        self.spin_left = math.radians(spin_deg)
        self.spin_rate = spin_rate
        # the turn rate ramps up at spin_accel rad/s2: a step to the full rate rolls the Go2
        # (up to 0.36 rad at 0.6 rad/s) and it fell in two of three starts
        self.spin_accel, self.spin_cmd = spin_accel, 0.0
        self.last_yaw = None
        # or walk straight by drive_m (negative: backwards), then stop
        self.drive_m, self.drive_speed, self.drive_from = drive_m, drive_speed, None
        self.done = False
        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10) if (spin_deg > 0 or drive_m) else None
        if self.cmd_pub is not None:
            self.create_timer(0.1, self.on_spin_timer)
        self.get_logger().info(f"recording {image_topic} + {odom_topic} -> {out}"
                               + (f", turning {spin_deg:.0f} deg" if spin_deg > 0 else ""))

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        roll = math.atan2(2.0 * (q.w * q.x + q.y * q.z), 1.0 - 2.0 * (q.x * q.x + q.y * q.y))
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x))))
        self.pose = (p.x, p.y, yaw, p.z, roll, pitch)
        if self.drive_from is None:
            self.drive_from = (p.x, p.y)
        self.odom_csv.writerow([f"{stamp_s(msg):.3f}", f"{p.x:.4f}", f"{p.y:.4f}", f"{yaw:.4f}"])
        self.odom_f.flush()
        if self.last_yaw is not None:
            self.spin_left -= wrap(yaw - self.last_yaw)   # counter-clockwise turn is positive
        self.last_yaw = yaw

    def on_info(self, msg):
        path = os.path.join(self.out, "camera.json")
        if not os.path.exists(path):
            with open(path, "w") as f:
                json.dump({"fx": msg.k[0], "fy": msg.k[4], "cx": msg.k[2], "cy": msg.k[5],
                           "width": msg.width, "height": msg.height, "frame_id": msg.header.frame_id}, f)

    def on_depth(self, msg):
        self.depth = msg

    def save_depth(self, image_stamp):
        if self.depth is None or abs(stamp_s(self.depth) - image_stamp) > 0.2:
            return
        import cv2
        import numpy as np
        d = np.frombuffer(bytes(self.depth.data), dtype=np.float32).reshape(self.depth.height, self.depth.width)
        mm = np.nan_to_num(d * 1000.0, nan=0.0, posinf=0.0, neginf=0.0).clip(0, 65535).astype(np.uint16)
        cv2.imwrite(os.path.join(self.out, "depth", f"{self.n:06d}.png"), mm)

    def on_image(self, msg):
        if self.pose is None:          # no pose yet: the frame could not be placed on the map
            return
        with open(os.path.join(self.out, "frames", f"{self.n:06d}.jpg"), "wb") as f:
            f.write(bytes(msg.data))
        if self.with_depth and self.n % self.depth_every == 0:
            self.save_depth(stamp_s(msg))
        x, y, yaw, z, roll, pitch = self.pose
        self.frames_csv.writerow([self.n, f"{stamp_s(msg):.3f}", f"{x:.4f}", f"{y:.4f}", f"{yaw:.4f}", f"{z:.4f}",
                                  f"{roll:.4f}", f"{pitch:.4f}"])
        self.frames_f.flush()          # sim_record_run.sh watches this file to know recording started
        self.n += 1

    def on_spin_timer(self):
        if self.done:
            return
        cmd = Twist()
        if self.drive_m:
            if self.pose is None:
                return
            if math.hypot(self.pose[0] - self.drive_from[0], self.pose[1] - self.drive_from[1]) >= abs(self.drive_m):
                self.cmd_pub.publish(cmd)  # stop
                self.done = True
                return
            cmd.linear.x = math.copysign(self.drive_speed, self.drive_m)
            self.cmd_pub.publish(cmd)
            return
        if self.last_yaw is not None and self.spin_left <= 0:
            self.cmd_pub.publish(cmd)  # stop
            self.done = True
            return
        # ramp up only: slowing down below ~0.4 rad/s the Go2 stops turning and the turn never ends
        self.spin_cmd = min(self.spin_cmd + self.spin_accel * 0.1, self.spin_rate)   # 10 Hz timer
        cmd.angular.z = self.spin_cmd
        self.cmd_pub.publish(cmd)

    def stop_robot(self):
        if self.cmd_pub is not None:
            for _ in range(3):
                self.cmd_pub.publish(Twist())

    def close(self):
        self.frames_f.close()
        self.odom_f.close()
        self.get_logger().info(f"saved {self.n} frames")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--image_topic", default="/zed2i/zed_node/left/image_rect_color/compressed")
    ap.add_argument("--odom_topic", default="/unitree_go2/odom")
    ap.add_argument("--depth", action="store_true", help="also save depth images and the camera intrinsics")
    ap.add_argument("--depth_every", type=int, default=5, help="save depth for every n-th frame (~1 MB each)")
    ap.add_argument("--depth_topic", default="/zed2i/zed_node/depth/depth_registered")
    ap.add_argument("--info_topic", default="/zed2i/zed_node/left/camera_info")
    ap.add_argument("--spin_deg", type=float, default=0.0,
                    help="turn in place by this many degrees while recording, then exit (0: record until SIGINT)")
    ap.add_argument("--spin_rate", type=float, default=0.6, help="rad/s while turning")
    ap.add_argument("--spin_accel", type=float, default=0.8, help="rad/s2 to ramp the turn up")
    ap.add_argument("--drive_m", type=float, default=0.0,
                    help="walk straight by this many metres (negative: backwards) while recording, then exit")
    ap.add_argument("--cmd_topic", default="/unitree_go2/cmd_vel")
    args = ap.parse_args()

    rclpy.init()
    node = Recorder(args.out, args.image_topic, args.odom_topic,
                    depth_topic=args.depth_topic if args.depth else None, info_topic=args.info_topic,
                    cmd_topic=args.cmd_topic, spin_deg=args.spin_deg, spin_rate=args.spin_rate,
                    depth_every=args.depth_every, drive_m=args.drive_m, spin_accel=args.spin_accel)
    stop = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.append(1))
    try:
        while rclpy.ok() and not stop and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.stop_robot()
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
