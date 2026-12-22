#!/usr/bin/env python3
"""Take the robot's pose drift out of one recording before a map is built from it (frame to model).

Each frame is placed by the robot's motion since the last frame, aligned to the surfaces of the frames before it
(dynamic_updates/covis_gate/frame_align.py) and added to them. Without this a memory built from the real Go2's poses
holds surfaces twice (views disagree by 15 to 24 cm), and the next visit sees through the wrong copy.

    python scripts/align_visit_poses.py --raw data/raw/<visit> --out data/raw/<visit>_aligned

--raw: rgb/ depth/ poses/ camera.yaml (scripts/prepare_go2_bag.py). --out gets links to rgb/ and depth/ and new poses.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "dynamic_updates" / "covis_gate"))
import frame_align  # noqa: E402


def frame_points(depth: np.ndarray, K, n: int, rng, max_depth: float) -> np.ndarray:
    """n random camera-frame points, without the pixels at depth edges."""
    ok = np.isfinite(depth) & (depth > 0.2) & (depth < max_depth)
    d = np.where(ok, depth, 0)
    gy, gx = np.gradient(d)
    v, u = np.nonzero(ok & (np.hypot(gx, gy) < 0.03 * np.maximum(d, 0.1)))
    if len(v) > n:
        s = rng.choice(len(v), n, replace=False); v, u = v[s], u[s]
    z = d[v, u].astype(np.float64)
    return np.c_[(u - K[2]) / K[0] * z, (v - K[3]) / K[1] * z, z]


def align_visit(poses: list, points: list, cfg: dict, voxel: float = 0.02) -> tuple[list, list]:
    """(corrected poses, one report per frame after the first). points: camera frame, one array per pose."""
    out, rows = [np.array(poses[0], np.float64)], []
    model = points[0] @ out[0][:3, :3].T + out[0][:3, 3]
    for k in range(1, len(poses)):
        guess = out[-1] @ np.linalg.inv(poses[k - 1]) @ poses[k]
        w = points[k] @ guess[:3, :3].T + guess[:3, 3]
        T, row = frame_align.align_points(w, frame_align.anchor_cloud(model, voxel), cfg["frame_fit_distance_m"], cfg)
        out.append(T @ guess); rows.append(row)
        model = np.concatenate([model, w @ T[:3, :3].T + T[:3, 3]])
        _, keep = np.unique(np.floor(model / voxel).astype(np.int64), axis=0, return_index=True)
        model = model[np.sort(keep)]
    return out, rows


def back_to_map_frame(new: list, robot: list) -> list:
    """The corrected poses moved as one piece onto the robot's (least squares over where the cameras are and look):
    frame-to-model alignment is right within the visit but wanders off the map frame the next visit starts from."""
    pts = lambda ps: np.concatenate([[p[:3, 3], p[:3, 3] + p[:3, 2], p[:3, 3] + p[:3, 1]] for p in np.asarray(ps)])
    a, b = pts(new), pts(robot)
    U, _, Vt = np.linalg.svd((b - b.mean(0)).T @ (a - a.mean(0)))
    T = np.eye(4)
    T[:3, :3] = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    T[:3, 3] = b.mean(0) - T[:3, :3] @ a.mean(0)
    return [T @ p for p in new]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max_depth", type=float, default=3.0, help="ZED depth further away is too noisy to align with")
    args = ap.parse_args()
    from PIL import Image

    cam = yaml.safe_load((args.raw / "camera.yaml").read_text())
    K = (cam["fx"], cam["fy"], cam["cx"], cam["cy"])
    cfg = {**frame_align.DEFAULTS, "frame_fit_distance_m": 0.03}
    names = sorted(p.stem for p in (args.raw / "poses").glob("*.txt"))
    rng = np.random.default_rng(0)

    def depth(n):
        f = args.raw / "depth" / f"{n}.npy"
        return np.load(f).astype(np.float32) if f.exists() else \
            np.asarray(Image.open(f.with_suffix(".png"))).astype(np.float32) / 1000.0
    poses = [np.loadtxt(args.raw / "poses" / f"{n}.txt").reshape(4, 4) for n in names]
    new, rows = align_visit(poses, [frame_points(depth(n), K, cfg["frame_icp_points"], rng, args.max_depth) for n in names], cfg)
    new = back_to_map_frame(new, poses)
    (args.out / "poses").mkdir(parents=True, exist_ok=True)
    for sub in ("rgb", "depth"):
        if not (args.out / sub).exists():
            (args.out / sub).symlink_to((args.raw / sub).resolve())
    shutil.copy(args.raw / "camera.yaml", args.out / "camera.yaml")
    for n, p in zip(names, new):
        np.savetxt(args.out / "poses" / f"{n}.txt", p)
    med = lambda k: round(float(np.median([r[k] for r in rows])), 3)
    moved = [float(np.linalg.norm(a[:3, 3] - b[:3, 3])) for a, b in zip(poses, new)]
    rep = {"frames": len(names), "corrected": sum(r["used"] for r in rows), "fit_before_median": med("fit_before"),
           "fit_after_median": med("fit_after"), "step_shift_m_median": med("shift_m"),
           "moved_from_robot_pose_m": {"median": round(float(np.median(moved)), 3), "max": round(max(moved), 3)}}
    (args.out / "alignment.json").write_text(json.dumps(rep, indent=1))
    print(rep)


if __name__ == "__main__":
    main()
