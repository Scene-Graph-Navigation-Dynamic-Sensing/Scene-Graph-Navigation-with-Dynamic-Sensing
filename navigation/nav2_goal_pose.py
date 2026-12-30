"""The Nav2 goal pose for a planned walk: stop short of the target, facing it.

scripts/sim_go_to.sh --nav2 still plans with A* (run_navigation.py), which
gives the path and the target's position (goal_xyz) in the scene-graph map
frame. Nav2 only needs where to stand: the first point along that path that
is within stop_distance of the target (what waypoint_follower.py's
trim_to_standoff does), facing the target. The pose is then moved into the
sim frame with the follower's alignment file (transform = sim -> map, so
p_sim = inv(transform) p_map; see navigation/sim_alignment.py).

When A* stops well short of the target (its clearance closes a gap the Go2
fits through, so it returns the nearest reachable cell), the pose is instead
picked on a ring around the target in Nav2's own map (MAP_YAML, sim frame):
a free cell with clearance, about stop_distance from the target, nearest the
robot. Nav2 then finds its own way there with the real footprint.

NAV2_LOOK_SIGHT=1: a pose with something of the map between it and the target gives way to the nearest one on the
ring with a free line to it, when there is one (the map knows no heights, so a low thing counts as in the way too).

    python -m navigation.nav2_goal_pose PLAN.json ALIGN.json STOP_DISTANCE [MAP_YAML]
    -> "x y yaw" in the sim frame
"""
from __future__ import annotations

import json
import math
import os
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


def load_nav2_map(yaml_path):
    """(free bool grid, row 0 = lowest y), resolution, origin (x, y) of a nav2_map.py map."""
    from pathlib import Path
    meta = dict(line.split(":", 1) for line in Path(yaml_path).read_text().splitlines() if ":" in line)
    res = float(meta["resolution"])
    origin = [float(v) for v in meta["origin"].strip(" []").split(",")[:2]]
    raw = (Path(yaml_path).parent / meta["image"].strip()).read_bytes()
    parts = raw.split(b"\n", 3)                       # P5, "w h", 255, data
    w, h = (int(v) for v in parts[1].split())
    img = np.frombuffer(parts[3][: w * h], dtype=np.uint8).reshape(h, w)[::-1]
    return img > 250, res, origin


def sees(free, res, origin, xy, goal_xy, near_m: float = 0.35) -> bool:
    """A free line on the map from xy to near_m short of goal_xy (the target itself, or what it leans on, is not free)."""
    d = math.hypot(goal_xy[0] - xy[0], goal_xy[1] - xy[1])
    if d <= near_m:
        return True
    t = np.arange(0.0, (d - near_m) / d, 0.5 * res / d)
    c = ((xy[0] + t * (goal_xy[0] - xy[0]) - origin[0]) / res).astype(int)
    r = ((xy[1] + t * (goal_xy[1] - xy[1]) - origin[1]) / res).astype(int)
    ok = (r >= 0) & (r < free.shape[0]) & (c >= 0) & (c < free.shape[1])
    return bool(ok.all() and free[r, c].all())


def ring_pose(free, res, origin, goal_xy, robot_xy, stop_distance: float, clearance: float = 0.3,
              avoid=None, avoid_m: float = 0.8, sight: bool = False):
    """A free pose about stop_distance from goal_xy with clearance m to the nearest
    non-free cell, nearest robot_xy, facing the goal. None when there is none.
    avoid: (x, y) of a goal the robot could not reach; nothing within avoid_m of it is picked.
    sight: only poses with a free line to the goal (sees)."""
    from scipy.ndimage import distance_transform_edt
    clear = distance_transform_edt(free) * res
    best = None
    for r in (stop_distance, stop_distance + 0.25, stop_distance - 0.25, stop_distance + 0.5, stop_distance + 0.75):
        if r <= 0.3:
            continue
        for a in np.linspace(-math.pi, math.pi, 72, endpoint=False):
            x, y = goal_xy[0] + r * math.cos(a), goal_xy[1] + r * math.sin(a)
            c, rw = int((x - origin[0]) / res), int((y - origin[1]) / res)
            if not (0 <= rw < free.shape[0] and 0 <= c < free.shape[1]) or clear[rw, c] < clearance:
                continue
            if avoid is not None and math.hypot(x - avoid[0], y - avoid[1]) < avoid_m:
                continue
            if sight and not sees(free, res, origin, (x, y), goal_xy):
                continue
            d = math.hypot(x - robot_xy[0], y - robot_xy[1])
            if best is None or d < best[0]:
                best = (d, x, y)
        if best is not None:
            break
    if best is None:
        return None
    _, x, y = best
    return x, y, math.atan2(goal_xy[1] - y, goal_xy[0] - x)


def safe_pose(free, res, origin, pose, goal_xy, clearance: float = 0.45, search_m: float = 1.5):
    """pose moved to the nearest free cell with clearance m to the nearest non-free cell (within
    search_m), facing goal_xy. The look-around turns the Go2 in place without any collision check, and
    its body (0.72 x 0.38 m) sweeps a 0.41 m circle: turning closer to furniture wedged it twice."""
    from scipy.ndimage import distance_transform_edt
    clear = distance_transform_edt(free) * res
    c, r = int((pose[0] - origin[0]) / res), int((pose[1] - origin[1]) / res)
    if 0 <= r < free.shape[0] and 0 <= c < free.shape[1] and clear[r, c] >= clearance:
        return pose
    n = int(search_m / res)
    r0, r1, c0, c1 = max(r - n, 0), min(r + n + 1, free.shape[0]), max(c - n, 0), min(c + n + 1, free.shape[1])
    rr, cc = np.nonzero(clear[r0:r1, c0:c1] >= clearance)
    if len(rr) == 0:
        return pose
    d = np.hypot(rr + r0 - r, cc + c0 - c)
    i = int(np.argmin(d))
    x, y = origin[0] + (cc[i] + c0 + 0.5) * res, origin[1] + (rr[i] + r0 + 0.5) * res
    gx, gy = goal_xy if goal_xy is not None else (x + math.cos(pose[2]), y + math.sin(pose[2]))
    return x, y, math.atan2(gy - y, gx - x)


def ways_out(pose, trail, clear_at=None, back_m: float = 0.5, side_m: float = 0.4):
    """Points to drive a stuck robot to, best first: [(x, y, name), ...].

    pose: (x, y, yaw); trail: [(x, y), ...] it walked, oldest first; clear_at(x, y): metres to the nearest
    obstacle of the map, or None. First the trail's newest point at least back_m away (the robot
    came from there, so it is free), unless the trail is too far off to be where it came from.
    Then back, left, right and forward of the body, the one with most room in the map first."""
    x, y, yaw = pose
    out = []
    for tx, ty in reversed(list(trail)):
        d = math.hypot(tx - x, ty - y)
        if d >= back_m:
            if d <= 2 * back_m:
                out.append((tx, ty, "the way it came"))
            break
    sides = []
    for name, a in (("back", math.pi), ("left", math.pi / 2), ("right", -math.pi / 2), ("forward", 0.0)):
        sx, sy = x + side_m * math.cos(yaw + a), y + side_m * math.sin(yaw + a)
        room = clear_at(sx, sy) if clear_at else 1.0
        if room >= 0.2:                 # nearer, the body (0.38 m wide) does not fit
            sides.append((min(room, 1.0), sx, sy, name))
    sides.sort(key=lambda s: -s[0])     # stable: equal room keeps back, left, right, forward
    return out + [(sx, sy, name) for _, sx, sy, name in sides]


def main() -> int:
    plan = json.load(open(sys.argv[1]))
    T = json.load(open(sys.argv[2]))["transform"]
    stop = float(sys.argv[3])
    goal = plan.get("goal_xyz")
    pose = map_pose_to_sim(standoff_pose(plan["waypoints"], goal[:2] if goal else None, stop), T)
    if len(sys.argv) > 4:
        free, res, origin = load_nav2_map(sys.argv[4])
        clearance = float(os.environ.get("NAV2_LOOK_CLEARANCE", 0.45))
        g = map_pose_to_sim((goal[0], goal[1], 0.0), T) if goal else None
        if goal:
            end = map_pose_to_sim(tuple(plan["waypoints"][-1]), T)
            avoid = os.environ.get("NAV2_AVOID_GOAL")      # "x y" (sim frame): the goal the last walk did not reach
            avoid = tuple(float(v) for v in avoid.split()[:2]) if avoid else None
            if avoid or math.hypot(end[0] - g[0], end[1] - g[1]) > stop + 0.3:
                robot = map_pose_to_sim(tuple(plan["waypoints"][0]), T)
                ring = ring_pose(free, res, origin, g[:2], robot[:2], stop, clearance=clearance,
                                 avoid=avoid)
                if ring is None and avoid:
                    return 1        # no other side to stand on
                if ring is not None:
                    print("another side of the target" if avoid else
                          f"A* stopped {math.hypot(end[0] - g[0], end[1] - g[1]):.1f} m from the target; "
                          "goal picked on a ring in the Nav2 map", file=sys.stderr)
                    pose = ring
        moved = safe_pose(free, res, origin, pose, g[:2] if g else None, clearance)
        if moved != pose:
            print(f"goal moved {math.hypot(moved[0] - pose[0], moved[1] - pose[1]):.2f} m to {clearance} m "
                  "clearance (room to turn)", file=sys.stderr)
            pose = moved
        if g and os.environ.get("NAV2_LOOK_SIGHT") == "1" and not sees(free, res, origin, pose, g[:2]):
            robot = map_pose_to_sim(tuple(plan["waypoints"][0]), T)
            ring = ring_pose(free, res, origin, g[:2], robot[:2], stop, clearance=clearance, avoid=avoid, sight=True)
            print("something stands between the goal and the target: " + ("no place sees it" if ring is None else
                  f"{math.hypot(ring[0] - pose[0], ring[1] - pose[1]):.2f} m further round it"), file=sys.stderr)
            pose = ring or pose
    print(" ".join(f"{v:.4f}" for v in pose))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
