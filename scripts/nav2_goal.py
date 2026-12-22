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
seconds, or stands still for NAV2_STILL_S (10) sim seconds (cancelled too), 1
when no navigate_to_pose server answers. scripts/sim_explore.py --nav2 uses it.

With NAV2_TRAIL=FILE the robot's position is appended to FILE every 5 cm
("x y" lines), also across goals: Nav2.go drives back along it after exit 4.

The stall test: in room_0 test U3_basket (2026-12-09) Nav2 pushed the robot
along a sofa under a side table's top for 4 minutes of a goal it could not
reach, and the Go2 tipped over. Distance is Nav2's own distance_remaining.

The stand-still test: in 58 normal walks of the 2026-12-10 runs the robot never
stood still (within 5 cm and 10 deg) longer than 5.8 sim s; in all 11 recorded
stuck walks it did for 15 s or more. On exit 4 the speed commands of the last
NAV2_STILL_S are printed: they tell a robot that pushes from one without a command.
"""
import collections
import math
import os
import sys
import time


class StandStill:
    """How long the robot has stayed within move_m and turn_rad of one pose."""

    def __init__(self, move_m: float = 0.05, turn_rad: float = math.radians(10)):
        self.move_m, self.turn_rad = move_m, turn_rad
        self.ref = None                    # (x, y, yaw, time) of the pose it stands at

    def update(self, x: float, y: float, yaw: float, t: float) -> float:
        """Seconds stood still at time t."""
        r = self.ref
        if (r is None or math.hypot(x - r[0], y - r[1]) > self.move_m
                or abs(math.atan2(math.sin(yaw - r[2]), math.cos(yaw - r[2]))) > self.turn_rad):
            self.ref = (x, y, yaw, t)
        return t - self.ref[3]


def describe_commands(cmds) -> str:
    """cmds: [(time, forward, sideways, turn), ...] -> one line about the speeds that were asked for."""
    if not cmds:
        return "no speed command"
    push = sum(math.hypot(c[1], c[2]) > 0.05 for c in cmds) / len(cmds)
    turn = sum(abs(c[3]) > 0.1 for c in cmds) / len(cmds)
    mean = [sum(c[i] for c in cmds) / len(cmds) for i in (1, 2, 3)]
    return (f"{len(cmds)} speed commands: {push:.0%} walk, {turn:.0%} turn, "
            f"mean {mean[0]:.2f} m/s forward, {mean[1]:.2f} m/s sideways, {mean[2]:.2f} rad/s")


def main() -> int:
    import rclpy
    from action_msgs.msg import GoalStatus
    from geometry_msgs.msg import Twist
    from nav2_msgs.action import NavigateToPose
    from rclpy.action import ActionClient
    from rclpy.parameter import Parameter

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
    still_s = float(os.environ.get("NAV2_STILL_S", 10))
    best = {"d": math.inf, "t": None}      # nearest distance_remaining so far and when (sim time)
    still = StandStill()
    stood = {"s": 0.0}
    cmds = collections.deque()
    trail = open(os.environ["NAV2_TRAIL"], "a", buffering=1) if os.environ.get("NAV2_TRAIL") else None
    last = {"xy": None}

    def on_cmd(m):
        now = node.get_clock().now().nanoseconds * 1e-9
        cmds.append((now, m.linear.x, m.linear.y, m.angular.z))
        while cmds and cmds[0][0] < now - still_s:
            cmds.popleft()

    node.create_subscription(Twist, "/unitree_go2/cmd_vel", on_cmd, 10)

    def on_feedback(msg):
        d = float(msg.feedback.distance_remaining)
        now = node.get_clock().now().nanoseconds * 1e-9
        if now <= 0:                                  # no /clock message yet
            return
        if best["t"] is None:
            best["t"] = now
        if d > 0 and d < best["d"] - progress_m:      # 0 before Nav2 has a path
            best["d"], best["t"] = d, now
        p, q = msg.feedback.current_pose.pose.position, msg.feedback.current_pose.pose.orientation
        stood["s"] = still.update(p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)), now)
        if trail and (last["xy"] is None or math.dist(last["xy"], (p.x, p.y)) > 0.05):
            last["xy"] = (p.x, p.y)
            trail.write(f"{p.x:.3f} {p.y:.3f}\n")
    sent = client.send_goal_async(goal, feedback_callback=on_feedback)
    rclpy.spin_until_future_complete(node, sent, timeout_sec=15)
    handle = sent.result()
    if handle is None or not handle.accepted:
        print("goal rejected")
        return 2
    result = handle.get_result_async()
    t0 = time.time()
    stalled = None
    while not result.done() and time.time() - t0 < timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
        if best["t"] is not None and node.get_clock().now().nanoseconds * 1e-9 - best["t"] > stall_s:
            stalled = f"not {progress_m} m nearer in {stall_s:.0f} sim s"
            break
        if stood["s"] > still_s:
            stalled = f"stood still for {still_s:.0f} sim s"
            break
    if stalled and not result.done():
        handle.cancel_goal_async()
        rclpy.spin_once(node, timeout_sec=1.0)
        now = node.get_clock().now().nanoseconds * 1e-9
        recent = [c for c in cmds if c[0] >= now - still_s]
        print(f"   no progress: {stalled} (nearest {best['d']:.2f} m), cancelled after {time.time() - t0:.0f} s; "
              f"last {still_s:.0f} sim s: {describe_commands(recent)}")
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
