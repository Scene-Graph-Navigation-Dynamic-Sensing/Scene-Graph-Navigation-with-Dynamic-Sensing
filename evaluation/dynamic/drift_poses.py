#!/usr/bin/env python3
"""A copy of a processed visit whose camera poses drift, to measure change detection under pose error (plan: E-pose).

Each frame's pose gets a small turn and shift that change slowly along the visit (white noise smoothed over ~corr frames,
as odometry and map errors do), half from each, scaled so that over the visit's frames the median displacement of what
the camera sees is --error_m. The pictures and point maps are links to the originals.

    python evaluation/dynamic/drift_poses.py --src data/processed/lrs0_ep000_new --dst data/processed/lrs0_ep000_new_e025 --error_m 0.025
"""
from __future__ import annotations

import argparse
import json
import shutil
import zlib
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def smooth_noise(n: int, corr: float, rng) -> np.ndarray:
    """(n, 3), unit RMS, changing over ~corr frames; not made zero-mean: a visit can be off as a whole."""
    x = gaussian_filter1d(rng.standard_normal((n + 8 * int(corr), 3)), corr, axis=0)[4 * int(corr):][:n]
    return x / max(np.sqrt((x ** 2).mean()), 1e-9)


def drift(poses: np.ndarray, points: list[np.ndarray], error_m: float, corr: float = 6.0, seed: int = 0):
    """(drifted poses, displacement per frame in m): poses camera to map, points: some seen points per frame (camera frame)."""
    rng = np.random.default_rng(seed)
    turn, shift = smooth_noise(len(poses), corr, rng), smooth_noise(len(poses), corr, rng)
    reach = float(np.median([np.linalg.norm(p, axis=1).mean() for p in points]))

    def at(scale):
        out, moved = poses.copy(), []
        for i, (P, p) in enumerate(zip(poses, points)):
            R = Rotation.from_rotvec(turn[i] * scale / reach).as_matrix()      # about the camera, in the map's axes
            out[i, :3, :3], out[i, :3, 3] = R @ P[:3, :3], P[:3, 3] + shift[i] * scale
            d = (p @ out[i, :3, :3].T + out[i, :3, 3]) - (p @ P[:3, :3].T + P[:3, 3])
            moved.append(np.median(np.linalg.norm(d, axis=1)))
        return out, np.array(moved)
    lo, hi = 0.0, 4 * error_m
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.median(at(mid)[1]) < error_m else (lo, mid)
    return at(hi)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True); ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--error_m", type=float, required=True); ap.add_argument("--corr", type=float, default=6.0)
    ap.add_argument("--poses", type=Path, help="start from these (N, 4, 4) instead: a run's 1_relocalization/final_poses.npy. "
                    "The Infinigen visits are 14 cm apart in height until the relocalization lines them up")
    a = ap.parse_args()
    if a.dst.exists() and not (a.dst / "drift.json").exists():
        raise SystemExit(f"{a.dst} exists and is not a drifted copy")
    shutil.rmtree(a.dst, ignore_errors=True); (a.dst / "poses").mkdir(parents=True)
    for f in a.src.iterdir():
        if f.name != "poses":
            (a.dst / f.name).symlink_to(f.resolve())
    files = sorted((a.src / "poses").glob("*.txt"))
    poses, points = np.stack([np.loadtxt(f).reshape(4, 4) for f in files]), []
    if a.poses:
        given = np.load(a.poses)
        assert given.shape == poses.shape, f"{a.poses}: {given.shape}, the visit has {poses.shape}"
        poses = given.astype(float)
    for f in files:
        p = np.load(a.src / "point" / f"{f.stem}.npy").reshape(-1, 3)[::997]
        points.append(p[np.isfinite(p).all(1) & (p[:, 2] > 0.2)])
    out, moved = drift(poses, points, a.error_m, a.corr, zlib.crc32(a.src.name.encode()))
    for f, P in zip(files, out):
        np.savetxt(a.dst / "poses" / f.name, P)
    info = {"src": str(a.src), "error_m": a.error_m, "corr_frames": a.corr, "median_m": round(float(np.median(moved)), 4),
            "p90_m": round(float(np.percentile(moved, 90)), 4), "max_m": round(float(moved.max()), 4)}
    (a.dst / "drift.json").write_text(json.dumps(info)); print(info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
