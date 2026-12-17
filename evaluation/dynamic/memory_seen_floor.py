#!/usr/bin/env python3
"""Floor cells the memory recording saw empty: for each cell of a grid, how many memory frames saw THROUGH the
space just above the floor (points at a few heights in view, the memory depth at that pixel beyond them by
`slack`). covis calls new geometry "appeared" only there (hypotheses.seen_free_share), so H3's trials
(h3_isaac_trials.py) put the moved objects in such cells: a change in space the memory never looked at is not a
detectable change, for any method.

    python evaluation/dynamic/memory_seen_floor.py --memory data/processed/room0_yoloe_memory --out .../seen_floor.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "dynamic_updates/projection_method"), str(REPO / "dynamic_updates/dovsg_method"),
                str(REPO / "dynamic_updates/covis_gate")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--memory", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cell", type=float, default=0.2)
    ap.add_argument("--bounds", type=float, nargs=4, default=[-0.4, 6.4, -0.7, 3.0], help="x0 x1 y0 y1")
    ap.add_argument("--heights", type=float, nargs="+", default=[0.06, 0.15, 0.25])
    ap.add_argument("--slack", type=float, default=0.10)
    ap.add_argument("--stride", type=int, default=2)
    args = ap.parse_args()

    import hypotheses as H
    from ace_utils import read_K
    from run_projection_update import MemoryFrames

    mf, K = MemoryFrames(args.memory), read_K(args.memory)
    x0, x1, y0, y1 = args.bounds
    xs, ys = np.arange(x0, x1 + 1e-9, args.cell), np.arange(y0, y1 + 1e-9, args.cell)
    cx, cy = np.meshgrid(xs, ys, indexing="ij")
    P = np.stack([np.repeat(cx.ravel(), len(args.heights)), np.repeat(cy.ravel(), len(args.heights)),
                  np.tile(args.heights, cx.size)], 1)
    frames = np.zeros(len(P), int)
    for j in range(0, len(mf.names), args.stride):
        pose = mf.poses[j]
        c = (P - pose[:3, 3]) @ pose[:3, :3]
        ok = np.where((c[:, 2] > 0.2) & (c[:, 2] < 5.0))[0]
        n = mf.names[j]
        zmin, valid = H.through_depth(np.load(args.memory / "point" / f"{n}.npy"),
                                      np.load(args.memory / "mask" / f"{n}.npy").astype(bool))
        h, w = valid.shape
        u = np.round(c[ok, 0] / c[ok, 2] * K[0, 0] + K[0, 2]).astype(int)
        v = np.round(c[ok, 1] / c[ok, 2] * K[1, 1] + K[1, 2]).astype(int)
        inn = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        ok, u, v = ok[inn], u[inn], v[inn]
        through = valid[v, u] & (zmin[v, u] > c[ok, 2] + args.slack)
        frames[ok[through]] += 1
    per_cell = frames.reshape(-1, len(args.heights)).min(1)       # every height seen through
    cells = [{"x": round(float(x), 3), "y": round(float(y), 3), "frames": int(f)}
             for x, y, f in zip(cx.ravel(), cy.ravel(), per_cell)]
    args.out.write_text(json.dumps({"memory": str(args.memory), "cell": args.cell, "heights": args.heights,
                                    "stride": args.stride, "cells": cells}, indent=0))
    n = sum(c["frames"] >= 3 for c in cells)
    print(f"{n}/{len(cells)} cells seen empty in at least 3 memory frames -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
