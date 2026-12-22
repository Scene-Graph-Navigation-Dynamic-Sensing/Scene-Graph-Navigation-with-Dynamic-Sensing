#!/usr/bin/env python3
"""Walks past a low object that is not in Nav2's map, scored by how many get stuck.

    python evaluation/nav2/low_object_walks.py OUT.json [--repo CODE_DIR]

Runs on the lab server (conda env scene_graph). It restarts the sim, puts the white pot
(pot_43, about 0.25 m high) on the floor and the gold vase at the spots of test C1/C2, and starts
Nav2 with the exploration grid, which knows neither. Then it walks to the goals of C2_pot
(2026-12-10), where 5 walks got stuck beside the pot, each once and in a fixed order; a walk
starts where the one before ended. --repo takes another checkout, to compare code versions.
No planner, camera check or memory is involved.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

TESTS = Path("/mnt/ravindu/rvk_HDD/Ravindu/explore_tests")
SIM_DIR = Path.home() / "isaac_ws/src/isaac-go2-ros2"
MOVES = {"vase_45": (2.23, -0.02), "pot_43": (0.90, 1.20)}
GOALS = [(2.83, 1.62, -0.78), (0.42, 1.51, -2.51), (2.57, 0.81, 0.09), (0.58, 0.65, 2.88),
         (2.58, 1.62, -0.45), (0.20, 1.09, 2.46), (1.45, -0.54, -0.38), (0.93, 1.74, 3.14)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo))
    os.chdir(args.repo)
    from scripts.sim_explore import SHARED, Nav2, robot_pose

    r = subprocess.run(["bash", str(TESTS / "restart_until_colour.sh")], capture_output=True, text=True)
    print(r.stdout, flush=True)
    if r.returncode:
        return 1
    mv = subprocess.run(["./sim_objects.sh", "move"] + [a for k, (x, y) in MOVES.items() for a in ("--move", f"{k}={x},{y},0")],
                        cwd=SIM_DIR, capture_output=True, text=True)
    print(mv.stdout[-1500:], mv.stderr[-500:], flush=True)
    if mv.returncode or "skip:" in mv.stdout:
        return 1
    run = f"lowobj_{time.strftime('%Y%m%d_%H%M%S')}"
    if subprocess.run([sys.executable, "scripts/nav2_task_start.py", run, "-", "-", "auto",
                       str(TESTS / "pipe1/grid.npz")], cwd=args.repo).returncode:
        return 1
    os.environ["NAV2_MAP_YAML"] = str(SHARED / f"{run}_nav2" / "map.yaml")
    rows = []
    try:
        for i, (x, y, yaw) in enumerate(GOALS, 1):
            a = robot_pose()
            t0 = time.time()
            rc = Nav2.go(None, x, y, yaw, 240)
            wall = time.time() - t0
            b = robot_pose()
            rows.append({"walk": i, "goal": [x, y], "start": a[:2], "end": b[:2], "exit": rc, "wall_s": round(wall, 1),
                         "left_m": round(math.hypot(b[0] - x, b[1] - y), 2), "z": round(b[2], 2)})
            print(f"walk {i}: exit {rc}, {wall:.0f} s, ({a[0]:.2f}, {a[1]:.2f}) to ({b[0]:.2f}, {b[1]:.2f}), "
                  f"goal ({x}, {y}), {rows[-1]['left_m']} m left", flush=True)
            args.out.write_text(json.dumps({"repo": str(args.repo), "run": run, "walks": rows}, indent=1))
    finally:
        Nav2.stop(None)
    bad = [w for w in rows if w["exit"]]
    print(f"{len(rows)} walks: {len(rows) - len(bad)} reached, {sum(w['exit'] == 4 for w in bad)} stuck (exit 4), "
          f"{sum(w['exit'] == 2 for w in bad)} given up by Nav2 (exit 2), {sum(w['exit'] == 3 for w in bad)} timeout; "
          f"{sum(w['wall_s'] for w in rows):.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
