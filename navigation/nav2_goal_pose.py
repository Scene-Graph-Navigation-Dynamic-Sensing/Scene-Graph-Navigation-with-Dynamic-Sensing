"""The Nav2 goal pose for a planned walk: stop short of the target, facing it.

scripts/sim_go_to.sh --nav2 still plans with A* (run_navigation.py), which
gives the path and the target's position (goal_xyz) in the scene-graph map
frame. Nav2 only needs where to stand: the first point along that path that
is within stop_distance of the target (what waypoint_follower.py's
trim_to_standoff does), facing the target. The pose is then moved into the
sim frame with the follower's alignment file (transform = sim -> map, so
p_sim = inv(transform) p_map; see navigation/sim_alignment.py).

    python -m navigation.nav2_goal_pose PLAN.json ALIGN.json STOP_DISTANCE
    -> "x y yaw" in the sim frame
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np


def standoff_pose(waypoints, goal_xy, stop_distance: float):
    """(x, y, yaw) in the plan's frame. waypoints: [(x, y, theta), ...];
    goal_xy: the target, or None (then the last waypoint and its heading).
    The first point on the path within stop_distance of the goal, facing it;
    the last waypoint when the path never gets that close."""
    pts = [(float(w[0]), float(w[1])) for w in waypoints]
    if goal_xy is None or stop_distance <= 0:
        x, y = pts[-1]
        if goal_xy is not None:
            return x, y, math.atan2(goal_xy[1] - y, goal_xy[0] - x)
        return x, y, float(waypoints[-1][2])
    gx, gy = goal_xy
    stop = pts[-1]
    if math.hypot(gx - pts[0][0], gy - pts[0][1]) <= stop_distance:
        stop = pts[0]
    else:
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            if math.hypot(gx - bx, gy - by) > stop_distance:
                continue
            # first point on a->b at stop_distance from the goal
            dx, dy, fx, fy = bx - ax, by - ay, ax - gx, ay - gy
            qa, qb, qc = dx * dx + dy * dy, 2 * (fx * dx + fy * dy), fx * fx + fy * fy - stop_distance ** 2
            disc = max(qb * qb - 4 * qa * qc, 0.0)
            t = (-qb - math.sqrt(disc)) / (2 * qa) if qa > 0 else 1.0
            t = min(max(t, 0.0), 1.0)
            stop = (ax + t * dx, ay + t * dy)
            break
    return stop[0], stop[1], math.atan2(gy - stop[1], gx - stop[0])


def map_pose_to_sim(pose, transform) -> tuple[float, float, float]:
    """(x, y, yaw) in the map frame -> sim frame, transform = sim -> map (4x4)."""
    Ti = np.linalg.inv(np.asarray(transform, dtype=float))
    x, y, yaw = pose
    p = Ti[:3, :3] @ np.array([x, y, 0.0]) + Ti[:3, 3]
    d = Ti[:3, :3] @ np.array([math.cos(yaw), math.sin(yaw), 0.0])
    return float(p[0]), float(p[1]), math.atan2(d[1], d[0])


def main() -> int:
    plan = json.load(open(sys.argv[1]))
    T = json.load(open(sys.argv[2]))["transform"]
    stop = float(sys.argv[3])
    goal = plan.get("goal_xyz")
    pose = standoff_pose(plan["waypoints"], goal[:2] if goal else None, stop)
    print(" ".join(f"{v:.4f}" for v in map_pose_to_sim(pose, T)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
