#!/usr/bin/env python3
"""
combine_recordings.py — Join sim_camera_recorder folders into one, for one verify_target call.
==============================================================================================
    python scripts/combine_recordings.py OUT [--max_per N] DIR [DIR ...]

Keeps the frames that have depth (the recorder saves depth for every 5th
frame), at most --max_per per folder, spread evenly, and links them into
OUT/frames, OUT/depth with a frames.csv (sim pose per frame) and camera.json:
the layout scripts/verify_target.py reads to check frames AND place the
target. scripts/sim_go_to.sh --dynamic uses it to check a Nav2 walk together
with the look that follows it, and the frames of an exploration. Prints the
number of frames.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--max_per", type=int, default=40, help="frames with depth kept per folder")
    args = ap.parse_args()

    if args.out.exists():
        shutil.rmtree(args.out)
    for sub in ("frames", "depth"):
        (args.out / sub).mkdir(parents=True)
    rows, n = [], 0
    for d in args.dirs:
        if not (d / "frames.csv").exists():
            continue
        if (d / "camera.json").exists():
            shutil.copy(d / "camera.json", args.out / "camera.json")
        with_depth = [r for r in csv.DictReader(open(d / "frames.csv"))
                      if (d / "depth" / f"{int(r['frame']):06d}.png").exists()]
        step = max(1, -(-len(with_depth) // args.max_per))
        for r in with_depth[::step]:
            name = f"{int(r['frame']):06d}"
            os.symlink((d / "frames" / f"{name}.jpg").resolve(), args.out / "frames" / f"{n:06d}.jpg")
            os.symlink((d / "depth" / f"{name}.png").resolve(), args.out / "depth" / f"{n:06d}.png")
            rows.append({**r, "frame": n})
            n += 1
    if rows:
        with open(args.out / "frames.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
