#!/usr/bin/env python3
"""
nav2_escape_drive.py — Drive the Go2 straight to a nearby point, without Nav2.
==============================================================================
Runs inside the sim container with the system python (rclpy):

    nav2_escape_drive.py X Y [TIMEOUT_S] [SPEED]

X, Y in the odometry (= sim = Nav2 map) frame. The robot keeps its heading and
walks there with a body-frame velocity (forward / sideways / backward), so it
does not have to turn next to the furniture it stands against. Exit 0 when
within 8 cm, 3 on TIMEOUT_S wall seconds. scripts/sim_explore.py (Nav2.go)
uses it when the robot stands so close to an obstacle that Nav2 cannot plan
from its position.
"""
import math
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry


def main() -> int:
    x, y = float(sys.argv[1]), float(sys.argv[2])
    timeout = float(sys.argv[3]) if len(sys.argv) > 3 else 60.0
    speed = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3     # the Go2 does not step at 0.15 m/s (measured)
    rclpy.init()
    node = rclpy.create_node("nav2_escape_drive")
    pose = {}

    def on_odom(m):
        q = m.pose.pose.orientation
        pose["p"] = (m.pose.pose.position.x, m.pose.pose.position.y,
                     math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    node.create_subscription(Odometry, "/unitree_go2/odom", on_odom, 10)
    pub = node.create_publisher(Twist, "/unitree_go2/cmd_vel", 10)
    end, rc = time.time() + timeout, 3
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
        if "p" not in pose:
            continue
        px, py, yaw = pose["p"]
        dx, dy = x - px, y - py
        d = math.hypot(dx, dy)
        if d < 0.08:
            rc = 0
            break
        v = speed                               # full speed to the end: slower, it stands still
        cmd = Twist()
        cmd.linear.x = v * (math.cos(yaw) * dx + math.sin(yaw) * dy) / d
        cmd.linear.y = v * (-math.sin(yaw) * dx + math.cos(yaw) * dy) / d
        pub.publish(cmd)
    for _ in range(3):
        pub.publish(Twist())
        time.sleep(0.05)
    node.destroy_node()
    rclpy.shutdown()
    return rc


if __name__ == "__main__":
    sys.exit(main())
