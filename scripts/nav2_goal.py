#!/usr/bin/env python3
"""
nav2_goal.py — Send one NavigateToPose goal and wait for the result.
====================================================================
Runs inside the sim container with the system python (rclpy):

    nav2_goal.py X Y YAW [TIMEOUT_S]

The pose is in Nav2's global frame (map = the sim frame). Exit 0 when Nav2
reports SUCCEEDED, 2 when it rejects, aborts or cancels the goal, 3 when
TIMEOUT_S wall seconds pass first (the goal is cancelled), 4 when the robot
gets no NAV2_PROGRESS_M (0.25) m nearer the goal in NAV2_STALL_S (25) sim
seconds (cancelled too), 1 when no navigate_to_pose server answers.
scripts/sim_explore.py --nav2 uses it.

The stall test: in room_0 test U3_basket (2026-12-09) Nav2 pushed the robot
along a sofa under a side table's top for 4 minutes of a goal it could not
reach, and the Go2 tipped over. Distance is Nav2's own distance_remaining.
"""
import math
import os
import sys
import time

import rclpy
from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.parameter import Parameter


def main() -> int:
    x, y, yaw = (float(v) for v in sys.argv[1:4])
    timeout = float(sys.argv[4]) if len(sys.argv) > 4 else 300.0
    rclpy.init()
    node = rclpy.create_node("explore_nav2_goal", parameter_overrides=[Parameter("use_sim_time", value=True)])
    client = ActionClient(node, NavigateToPose, "navigate_to_pose")
    if not client.wait_for_server(timeout_sec=30):
        print("no navigate_to_pose server")
        return 1
    goal = NavigateToPose.Goal()
    goal.pose.header.frame_id = "map"
    goal.pose.pose.position.x, goal.pose.pose.position.y = x, y
    goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    progress_m = float(os.environ.get("NAV2_PROGRESS_M", 0.25))
    stall_s = float(os.environ.get("NAV2_STALL_S", 25))
    best = {"d": math.inf, "t": None}      # nearest distance_remaining so far and when (sim time)

    def on_feedback(msg):
        d = float(msg.feedback.distance_remaining)
        now = node.get_clock().now().nanoseconds * 1e-9
        if now <= 0:                                  # no /clock message yet
            return
        if best["t"] is None:
            best["t"] = now
        if d > 0 and d < best["d"] - progress_m:      # 0 before Nav2 has a path
            best["d"], best["t"] = d, now
    sent = client.send_goal_async(goal, feedback_callback=on_feedback)
    rclpy.spin_until_future_complete(node, sent, timeout_sec=15)
    handle = sent.result()
    if handle is None or not handle.accepted:
        print("goal rejected")
        return 2
    result = handle.get_result_async()
    t0 = time.time()
    stalled = False
    while not result.done() and time.time() - t0 < timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
        if best["t"] is not None and node.get_clock().now().nanoseconds * 1e-9 - best["t"] > stall_s:
            stalled = True
            break
    if stalled and not result.done():
        handle.cancel_goal_async()
        rclpy.spin_once(node, timeout_sec=1.0)
        print(f"no progress: not {progress_m} m nearer in {stall_s:.0f} sim s (at {best['d']:.2f} m), "
              f"cancelled after {time.time() - t0:.0f} s")
        return 4
    if not result.done():
        handle.cancel_goal_async()
        rclpy.spin_once(node, timeout_sec=1.0)
        print(f"timeout after {timeout:.0f} s")
        return 3
    status = result.result().status
    print({GoalStatus.STATUS_SUCCEEDED: "SUCCEEDED", GoalStatus.STATUS_ABORTED: "ABORTED",
           GoalStatus.STATUS_CANCELED: "CANCELED"}.get(status, str(status)), f"in {time.time() - t0:.0f} s")
    return 0 if status == GoalStatus.STATUS_SUCCEEDED else 2


if __name__ == "__main__":
    sys.exit(main())
