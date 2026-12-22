#!/usr/bin/env python3
"""
sim_turn.py — Turn the Go2 in place to a heading, without Nav2.
===============================================================
Runs inside the sim container with the system python (rclpy):

    sim_turn.py YAW [TIMEOUT_S] [RATE]

YAW in the odometry (= sim = Nav2 map) frame, radians. Turns the short way at
RATE rad/s (default 0.8), ramped up at 0.8 rad/s2 (the Go2 rolled when the turn
rate jumped), and stops within 0.12 rad. Exit 0 on reaching the heading, 3 on
TIMEOUT_S wall seconds, 4 when STALL_S of them passed without turning 0.1 rad nearer:
the body is against something.

It holds its start point while it turns: the locomotion policy takes vx, vy as
well as wz, so the drift (in the odometry frame) is driven back in the body
frame at HOLD_GAIN 1/s, capped at HOLD_MAX m/s. Without it four 90 deg turns
carried the Go2 0.84 m into room_0's coffee table (dyn5, 2026-12-07).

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

HOLD_GAIN = 1.0
HOLD_MAX = 0.25
STALL_S = 12.0      # wall time; the sim runs at ~0.22x, so ~2.6 s of robot time, 2 rad at full rate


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
        yaw["xy"] = (m.pose.pose.position.x, m.pose.pose.position.y)
        yaw.setdefault("start", yaw["xy"])

    node.create_subscription(Odometry, "/unitree_go2/odom", on_odom, 10)
    pub = node.create_publisher(Twist, "/unitree_go2/cmd_vel", 10)
    end, rc, w, last = time.time() + timeout, 3, 0.4, time.time()
    best, best_t = math.inf, time.time()
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
        if "v" not in yaw:
            continue
        err = math.atan2(math.sin(goal - yaw["v"]), math.cos(goal - yaw["v"]))
        if abs(err) < 0.12:
            rc = 0
            break
        now = time.time()
        if abs(err) < best - 0.1:
            best, best_t = abs(err), now
        elif now - best_t > STALL_S:
            rc = 4
            break
        w = min(rate, w + 0.8 * (now - last))   # ramp up only: below ~0.4 rad/s the Go2 stops turning
        last = now
        cmd = Twist()
        cmd.angular.z = math.copysign(w, err)
        dx, dy = yaw["start"][0] - yaw["xy"][0], yaw["start"][1] - yaw["xy"][1]   # back to the start, odometry frame
        c, s_ = math.cos(yaw["v"]), math.sin(yaw["v"])
        vx, vy = HOLD_GAIN * (c * dx + s_ * dy), HOLD_GAIN * (-s_ * dx + c * dy)  # in the body frame
        n = math.hypot(vx, vy)
        if n > HOLD_MAX:
            vx, vy = vx * HOLD_MAX / n, vy * HOLD_MAX / n
        cmd.linear.x, cmd.linear.y = vx, vy
        pub.publish(cmd)
    for _ in range(3):
        pub.publish(Twist())
        time.sleep(0.05)
    node.destroy_node()
    rclpy.shutdown()
    return rc


if __name__ == "__main__":
    sys.exit(main())
