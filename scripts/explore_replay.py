#!/usr/bin/env python3
"""
explore_replay.py — Run the frontier explorer on recorded frames.
=================================================================
Feeds every frame with depth of one or more sim_camera_recorder runs (made
with --depth) into an ExplorationGrid (navigation/exploration.py), then asks
plan_next() where the robot should go next, from the pose of the last frame.
Draws the grid, the frontier or quality targets, the tour of viewpoints and
the path to the first one, and prints the coverage.

    python scripts/explore_replay.py REC_DIR [REC_DIR ...] --out explore.png

Use it to check the grid on real sim depth before running the explorer live
(scripts/sim_explore.sh).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from navigation.exploration import (FREE, OCCUPIED, UNKNOWN, ExplorationGrid, ExploreParams, coverage,  # noqa: E402
                                    frame_to_grid, plan_next)


def load_recording(rec_dir: Path):
    """(K, [(pose, depth in m), ...]) of the frames with depth, in order."""
    c = json.loads((rec_dir / "camera.json").read_text())
    views = []
    for r in csv.DictReader(open(rec_dir / "frames.csv")):
        dp = rec_dir / "depth" / f"{int(r['frame']):06d}.png"
        if not dp.exists() or "z" not in r:
            continue
        pose = (float(r["x"]), float(r["y"]), float(r["yaw"]), float(r["z"]))
        if r.get("roll") and r.get("pitch"):
            pose += (float(r["roll"]), float(r["pitch"]))
        views.append((pose, np.asarray(Image.open(dp), dtype=np.float32) / 1000.0))
    return (c["fx"], c["fy"], c["cx"], c["cy"]), views


def draw(grid: ExplorationGrid, plan, poses, out: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = grid.state()
    img = np.zeros(s.shape + (3,))
    img[s == UNKNOWN] = 0.55
    img[s == FREE] = 1.0
    img[s == OCCUPIED] = 0.0
    img[(s == OCCUPIED) & grid.close_seen] = (0.1, 0.1, 0.7)
    if plan is not None:
        img[plan.debug["mask"]] = (1.0, 0.6, 0.0)
    ys, xs = np.nonzero(s != UNKNOWN)
    pad = 10
    y0, y1, x0, x1 = max(ys.min() - pad, 0), ys.max() + pad, max(xs.min() - pad, 0), xs.max() + pad
    r = grid.resolution
    ext = (grid.origin[0] + x0 * r, grid.origin[0] + (x1 + 1) * r, grid.origin[1] + y0 * r, grid.origin[1] + (y1 + 1) * r)
    fig, ax = plt.subplots(figsize=(8, 8 * (y1 - y0) / max(x1 - x0, 1) + 0.5))
    ax.imshow(img[y0:y1 + 1, x0:x1 + 1], origin="lower", extent=ext, interpolation="nearest")
    pp = np.asarray([p[:2] for p in poses])
    ax.plot(pp[:, 0], pp[:, 1], "g.", ms=2, label="recorded poses")
    if plan is not None:
        path = np.asarray(plan.path_xy)
        ax.plot(path[:, 0], path[:, 1], "r-", lw=2, label="path to next viewpoint")
        tour = np.asarray([v.xy for v in plan.tour])
        ax.plot(tour[:, 0], tour[:, 1], "m--", lw=1, label=f"tour ({plan.phase})")
        for i, v in enumerate(plan.tour):
            ax.arrow(v.xy[0], v.xy[1], 0.3 * math.cos(v.yaw), 0.3 * math.sin(v.yaw), color="m", head_width=0.08)
            ax.text(v.xy[0] + 0.05, v.xy[1] + 0.05, str(i + 1), color="m", fontsize=9)
    ax.set_title(title, fontsize=9)
    ax.legend(loc="upper right", fontsize=7)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rec_dirs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("explore_replay.png"))
    ap.add_argument("--stride", type=int, default=8, help="depth pixel stride")
    ap.add_argument("--every", type=int, default=1, help="use every n-th depth frame")
    ap.add_argument("--no_quality", action="store_true", help="frontiers only, no quality pass")
    args = ap.parse_args()

    K, views = None, []
    for d in args.rec_dirs:
        K, v = load_recording(d)
        views += v[::args.every]
    if not views:
        print("no frames with depth", file=sys.stderr)
        return 1
    grid = ExplorationGrid.around(views[0][0][:2], half_size=10.0)
    for pose, depth in views:
        frame_to_grid(grid, pose, depth, K, stride=args.stride)
    robot = views[-1][0]
    plan = plan_next(grid, robot, ExploreParams(quality=not args.no_quality))
    cov = coverage(grid)
    print(f"{len(views)} frames  " + "  ".join(f"{k} {v:.2f}" for k, v in cov.items()))
    if plan is None:
        print("exploration done: no target left")
    else:
        g = plan.goal
        print(f"phase {plan.phase}: {plan.n_clusters} clusters, tour of {len(plan.tour)}; next viewpoint "
              f"({g.xy[0]:.2f}, {g.xy[1]:.2f}) yaw {math.degrees(g.yaw):.0f} deg, gain {g.gain}, path {g.cost:.2f}")
    draw(grid, plan, [p for p, _ in views], args.out,
         f"{len(views)} frames; free {cov['free_m2']:.1f} m2; next: {plan.phase if plan else 'done'}")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
