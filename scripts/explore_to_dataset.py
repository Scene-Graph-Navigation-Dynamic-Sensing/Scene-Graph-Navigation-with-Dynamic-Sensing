#!/usr/bin/env python3
"""
explore_to_dataset.py — Turn an exploration run's recordings into a mapping dataset.
====================================================================================
scripts/sim_explore.py --keep_depth leaves one sim_camera_recorder folder per
round (<run>_00, <run>_01, ..., <run>_NNb), each with frames/*.jpg, depth/*.png
(every 5th frame, mm) and frames.csv (the base pose from the sim odometry:
x, y, yaw, z, roll, pitch). This writes the plain data/raw/<name>/ layout that
scripts/run_static_scene_graph.py reads (perception/frame_source.py):

    rgb/NNNNNN.jpg   frames that have depth, in time order
    depth/NNNNNN.png the sim depth, mm (camera.yaml depth_scale: 1000)
    poses/NNNNNN.txt 4x4 camera-to-world: base pose x camera mount (0.35, 0.06, 0.15) x
                     the body (FLU) -> optical (RDF) rotation, as for go2_room_0_20261202
    camera.yaml

    python scripts/explore_to_dataset.py --run /home/ravindu/dataset/navigation_plans/explore_<time> \\
        --out /mnt/.../datasets/raw/explore_room_0 [--every 1]

--every keeps every n-th frame with depth. Frames closer than --min_move m and
--min_turn deg to the last kept one are dropped (a robot standing still adds
nothing to the map).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_synthetic_dataset import BODY_TO_OPTICAL_T  # noqa: E402
from task_planning.object_search import GO2_LEFT_CAMERA, base_rotation  # noqa: E402


def camera_to_world(pose, mount=GO2_LEFT_CAMERA) -> np.ndarray:
    """4x4 camera-to-world of the left ZED camera for base pose (x, y, yaw, z, roll, pitch)."""
    R_wb = base_rotation(pose)
    T = np.eye(4)
    T[:3, :3] = R_wb @ BODY_TO_OPTICAL_T
    T[:3, 3] = np.array([pose[0], pose[1], pose[3]]) + R_wb @ np.asarray(mount, float)
    return T


def build_dataset(recs, out: Path, every: int = 1, min_move: float = 0.05, min_turn: float = 3.0,
                  source: str = "") -> tuple[int, int]:
    """Recorder folders (frames/, depth/, frames.csv, camera.json) -> data/raw layout in out.
    Returns (frames with depth, frames kept)."""
    frames = []
    cam = None
    for rec in recs:
        if (rec / "camera.json").exists():
            cam = json.loads((rec / "camera.json").read_text())
        for r in csv.DictReader(open(rec / "frames.csv")):
            dp = rec / "depth" / f"{int(r['frame']):06d}.png"
            if not dp.exists():
                continue
            pose = (float(r["x"]), float(r["y"]), float(r["yaw"]), float(r["z"]),
                    float(r.get("roll") or 0), float(r.get("pitch") or 0))
            frames.append((float(r["stamp"]), rec / "frames" / f"{int(r['frame']):06d}.jpg", dp, pose))
    frames.sort(key=lambda f: f[0])
    frames = frames[::every]

    kept, last = [], None
    for f in frames:
        p = f[3]
        if last is not None and math.hypot(p[0] - last[0], p[1] - last[1]) < min_move \
                and abs(math.degrees((p[2] - last[2] + math.pi) % (2 * math.pi) - math.pi)) < min_turn:
            continue
        kept.append(f)
        last = p

    for sub in ("rgb", "depth", "poses"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for i, (_, rgb, dp, pose) in enumerate(kept):
        stem = f"{i:06d}"
        shutil.copy2(rgb, out / "rgb" / f"{stem}.jpg")
        shutil.copy2(dp, out / "depth" / f"{stem}.png")
        np.savetxt(out / "poses" / f"{stem}.txt", camera_to_world(pose))
    (out / "camera.yaml").write_text(
        f"# from {source or 'sim_camera_recorder.py recordings'}; camera at {GO2_LEFT_CAMERA} in the base frame\n"
        f"fx: {cam['fx']}\nfy: {cam['fy']}\ncx: {cam['cx']}\ncy: {cam['cy']}\n"
        f"width: {cam['width']}\nheight: {cam['height']}\ndepth_scale: 1000.0\n")
    return len(frames), len(kept)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path, help="run prefix: <dir>/explore_<time> (without _NN)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--min_move", type=float, default=0.05)
    ap.add_argument("--min_turn", type=float, default=3.0)
    args = ap.parse_args()

    recs = sorted(p for p in args.run.parent.glob(args.run.name + "_*") if (p / "frames.csv").exists())
    if not recs:
        print(f"no recordings {args.run}_*")
        return 1
    n, k = build_dataset(recs, args.out, args.every, args.min_move, args.min_turn, source=f"{args.run}_*")
    print(f"{len(recs)} recordings, {n} frames with depth, kept {k} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
