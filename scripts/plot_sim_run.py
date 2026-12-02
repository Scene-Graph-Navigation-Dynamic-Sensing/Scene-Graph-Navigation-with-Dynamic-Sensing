#!/usr/bin/env python3
"""Plot a simulated run over the map it was planned on: the occupancy grid A*
used, the planned waypoints, and the path the Go2 actually walked in Isaac Sim
(waypoint_follower.py's <plan>_executed.csv, converted from the sim frame back
into the map frame). Prints how far the walked path strayed from the plan and
how much of it crossed cells A* treats as blocked.

    python scripts/plot_sim_run.py \\
        --scene_graph results/replica_final/room_2/scene_graph/replica_room_2_final.pkl \\
        --plan /home/ravindu/dataset/navigation_plans/<plan>.json \\
        --alignment /home/ravindu/dataset/navigation_plans/<scene>_map_to_sim.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from navigation.core.occupancy import build_occupancy_map  # noqa: E402
from navigation.sim_alignment import apply  # noqa: E402
from navigation.voxel_map import PersistedVoxelMap  # noqa: E402
from scene_graph.storage.serializer import load_scene_graph  # noqa: E402


def cross_track(points: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Distance from each point to the nearest segment of the polyline `path`."""
    best = np.full(len(points), np.inf)
    for a, b in zip(path[:-1], path[1:]):
        d = b - a
        u = np.clip(((points - a) @ d) / max(d @ d, 1e-9), 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(points - (a + u[:, None] * d), axis=1))
    return best


def plan_occupancy(scene_graph_path, plan: dict, config_path) -> tuple[np.ndarray, tuple[float, float], float]:
    """The 2D occupancy grid A* planned `plan` on (grid[y, x] True = obstacle or
    within the robot-radius margin), its (x, y) origin and its resolution."""
    nav = yaml.safe_load(Path(config_path).read_text()).get("navigation", {})
    # plan values win: they are what A* actually ran with
    res = plan.get("resolution", nav.get("resolution", 0.05))
    occ = build_occupancy_map(
        PersistedVoxelMap.from_dict(load_scene_graph(scene_graph_path)["voxel_map"]),
        min_height=plan.get("min_height", nav.get("min_height", 0.2)),
        max_height=plan.get("max_height", nav.get("max_height", 1.4)),
        resolution=res,
        occ_threshold=nav.get("occ_threshold", 100),
        conservative=nav.get("conservative", False),
        occ_avoid=int(np.ceil(plan.get("occ_avoid_radius", nav.get("occ_avoid_radius", 0.4)) / res)),
    )
    return np.asarray(occ.grid).squeeze(), tuple(occ.origin), res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene_graph", required=True)
    ap.add_argument("--plan", required=True, help="navigation plan json (from run_navigation.py)")
    ap.add_argument("--alignment", required=True, help="<scene>_map_to_sim.json from navigation/sim_alignment.py")
    ap.add_argument("--log", default="", help="default: <plan>_executed.csv")
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/pipeline.yaml"))
    ap.add_argument("--out", default="", help="default: <plan>_executed_map.png")
    args = ap.parse_args()

    plan = json.loads(Path(args.plan).read_text())
    stem = str(Path(args.plan).with_suffix(""))
    log = Path(args.log or stem + "_executed.csv")
    out = Path(args.out or stem + "_executed_map.png")

    sim_to_map = np.asarray(json.loads(Path(args.alignment).read_text())["transform"], dtype=float)
    rows = np.genfromtxt(log, delimiter=",", names=True, dtype=None, encoding=None)
    walked_sim = np.stack([rows["x"], rows["y"], np.zeros(len(rows))], 1)
    walked = apply(sim_to_map, walked_sim)[:, :2]

    grid, (ox, oy), res = plan_occupancy(args.scene_graph, plan, args.config)

    wps = np.asarray([w[:2] for w in plan["waypoints"]])
    ct = cross_track(walked, wps)
    ix = np.floor((walked[:, 0] - ox + res / 2) / res).astype(int)
    iy = np.floor((walked[:, 1] - oy + res / 2) / res).astype(int)
    inside = (ix >= 0) & (iy >= 0) & (ix < grid.shape[1]) & (iy < grid.shape[0])
    blocked = np.zeros(len(walked), bool)
    blocked[inside] = grid[iy[inside], ix[inside]]
    goal = np.asarray(plan["goal_xyz"][:2])
    final = walked[-1]

    fig, ax = plt.subplots(figsize=(9, 7))
    extent = (ox - res / 2, ox + (grid.shape[1] - 0.5) * res, oy - res / 2, oy + (grid.shape[0] - 0.5) * res)
    ax.imshow(grid, origin="lower", extent=extent, cmap="Greys", vmin=0, vmax=1.6, interpolation="nearest")
    ax.plot(wps[:, 0], wps[:, 1], "o--", c="tab:blue", label="A* plan")
    ax.plot(walked[:, 0], walked[:, 1], "-", c="tab:red", lw=1.5, label="Go2 in Isaac Sim")
    ax.plot(*walked[0], "s", c="tab:green", ms=9, label="start")
    ax.plot(*final, "^", c="tab:red", ms=10, label="stop")
    ax.plot(*goal, "*", c="gold", mec="k", ms=18, label=f"goal {plan.get('receptacle_id') or ''}".strip())
    ax.set_aspect("equal")
    ax.set_xlabel("x (m, map frame)")
    ax.set_ylabel("y (m, map frame)")
    ax.set_title(f"{plan.get('room', '')}: planned vs walked (grey = obstacle + robot-radius margin)")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=130)

    print(f"walked path   : {len(walked)} samples, {np.linalg.norm(np.diff(walked, axis=0), axis=1).sum():.2f} m")
    print(f"planned path  : {np.linalg.norm(np.diff(wps, axis=0), axis=1).sum():.2f} m")
    print(f"cross-track   : median {np.median(ct):.3f} m, p95 {np.percentile(ct, 95):.3f} m, max {ct.max():.3f} m")
    print(f"inside the A* safety margin (within occ_avoid_radius of an obstacle, not a collision): "
          f"{100 * blocked.mean():.1f}% of samples")
    print(f"stop -> last waypoint {np.linalg.norm(final - wps[-1]):.2f} m, stop -> goal centroid {np.linalg.norm(final - goal):.2f} m")
    print(f"plot          : {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
