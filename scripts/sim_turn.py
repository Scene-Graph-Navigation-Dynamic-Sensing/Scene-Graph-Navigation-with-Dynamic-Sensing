#!/usr/bin/env python3
"""
sim_turn.py — Turn the Go2 in place to a heading, without Nav2.
===============================================================
Runs inside the sim container with the system python (rclpy):

    sim_turn.py YAW [TIMEOUT_S] [RATE]

YAW in the odometry (= sim = Nav2 map) frame, radians. Turns the short way at
RATE rad/s (default 0.8), ramped up at 0.8 rad/s2 (the Go2 rolled when the turn
rate jumped), and stops within 0.12 rad. Exit 0 on reaching the heading, 3 on
TIMEOUT_S wall seconds.

Why not a Nav2 goal at the same x, y: the Go2 drifts 0.1-0.3 m per 90 deg when
it turns in place; once outside the goal checker's 0.3 m, RPP drives back to the
point instead of turning, then turns and drifts out again, until the goal times
out (room_0, 2026-12-07). scripts/sim_go_to.sh uses this for its look-around.
"""
import math
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry


def main() -> int:
    goal = float(sys.argv[1])
    timeout = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0
    rate = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8
    rclpy.init()
    node = rclpy.create_node("sim_turn")
    yaw = {}

    def on_odom(m):
        q = m.pose.pose.orientation
        yaw["v"] = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    node.create_subscription(Odometry, "/unitree_go2/odom", on_odom, 10)
    pub = node.create_publisher(Twist, "/unitree_go2/cmd_vel", 10)
    end, rc, w, last = time.time() + timeout, 3, 0.4, time.time()
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
        if "v" not in yaw:
            continue
        err = math.atan2(math.sin(goal - yaw["v"]), math.cos(goal - yaw["v"]))
        if abs(err) < 0.12:
            rc = 0
            break
        now = time.time()
        w = min(rate, w + 0.8 * (now - last))   # ramp up only: below ~0.4 rad/s the Go2 stops turning
        last = now
        cmd = Twist()
        cmd.angular.z = math.copysign(w, err)
        pub.publish(cmd)
    for _ in range(3):
        pub.publish(Twist())
        time.sleep(0.05)
    node.destroy_node()
    rclpy.shutdown()
    return rc


if __name__ == "__main__":
    sys.exit(main())
