#!/usr/bin/env python3
"""How much depth error covis's tolerance sigma(z) = sigma0 + k1 z + k2 z^2 must absorb on the real robot.

Measured on a Go2 recording (ZED 2i depth in raw/<name>/depth/*.npy, metres; the pipeline's own processed runs hold
Depth Anything 3 point maps in the world frame with their poses):

  A. DA3 against ZED in the same frame (no poses): relative error by distance, before and after one scale per frame.
  B. Static two-view residuals, the quantity covis thresholds: points of an early frame (the "memory") are projected
     into a late frame that looks at the same place (the "new visit"); r = (late depth at that pixel) - (projected
     depth). r > 0 means the late view sees past the early surface: covis calls that THROUGH, so in a scene where
     nothing moved its rate is the false-vanish noise floor. Reported for each depth source and pose source, by
     distance, with the THROUGH rate under covis's default sigma and under the tight one of run v5, and a sigma(z)
     fitted so that THROUGH stays under a target rate.

The scene is assumed static during the recording (a person walking by adds a few outliers; the statistics are
quantiles). Usage:
  python evaluation/dynamic/measure_depth_noise.py --raw datasets/raw/go2_room_0_20261202 \
      --da3 datasets/processed/go2_room_0_20261202_slam --out report.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

BINS = [(0.3, 0.75), (0.75, 1.25), (1.25, 1.75), (1.75, 2.5), (2.5, 3.5), (3.5, 5.0)]
DEFAULT_SIGMA = (0.005, 0.06, 0.01)     # covis DEFAULT_CFG sigma0, sigma_k1, sigma_k2
TIGHT_SIGMA = (0.005, 0.01, 0.002)      # run v5


def sigma(z, s):
    return s[0] + s[1] * z + s[2] * z * z


def load_pose(p: Path) -> np.ndarray:
    return np.loadtxt(p).reshape(4, 4)


def project(pts_w: np.ndarray, c2w: np.ndarray, K: np.ndarray, h: int, w: int):
    """World points -> (u, v, z_cam, in-image mask)."""
    w2c = np.linalg.inv(c2w)
    pc = pts_w @ w2c[:3, :3].T + w2c[:3, 3]
    z = pc[:, 2]
    ok = z > 0.05
    u = np.full(len(z), -1, int); v = np.full(len(z), -1, int)
    u[ok] = np.round(K[0, 0] * pc[ok, 0] / z[ok] + K[0, 2]).astype(int)
    v[ok] = np.round(K[1, 1] * pc[ok, 1] / z[ok] + K[1, 2]).astype(int)
    ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u, v, z, ok


class Source:
    """One depth + pose source: frames (index -> name), depth(i) HxW metres, c2w(i), K at that resolution."""

    def __init__(self, label, names, K, hw, depth_fn, pose_fn):
        self.label, self.names, self.K, self.hw = label, names, K, hw
        self.depth, self.c2w = depth_fn, pose_fn

    def points(self, i: int, stride: int):
        d = self.depth(i)
        h, w = self.hw
        vv, uu = np.mgrid[0:h:stride, 0:w:stride]
        z = d[vv, uu]
        ok = np.isfinite(z) & (z > 0.2) & (z < 6.0)
        x = (uu[ok] - self.K[0, 2]) / self.K[0, 0] * z[ok]
        y = (vv[ok] - self.K[1, 2]) / self.K[1, 1] * z[ok]
        pc = np.stack([x, y, z[ok]], 1)
        T = self.c2w(i)
        return pc @ T[:3, :3].T + T[:3, 3], z[ok]


def camera(raw: Path):
    """K and (h, w) at half the ZED resolution: the pipeline's 640x360."""
    cam = yaml.safe_load((raw / "camera.yaml").read_text())
    f = 2
    K = np.array([[cam["fx"] / f, 0, cam["cx"] / f], [0, cam["fy"] / f, cam["cy"] / f], [0, 0, 1]])
    return K, (int(cam["height"]) // f, int(cam["width"]) // f)


def zed_depth(raw: Path, names: list[str]):
    return lambda i: np.load(raw / "depth" / f"{names[i]}.npy")[::2, ::2].astype(np.float64)


def map_depth(proc: Path):
    """Depth of a processed run: its point maps are in the camera frame, so z is the depth it used."""
    def depth(i):
        z = np.load(proc / "point" / f"{i:06d}.npy")[..., 2].astype(np.float64)
        z[~np.isfinite(z)] = np.nan
        return z
    return depth


def odom_poses(raw: Path, names: list[str]):
    return lambda i: load_pose(raw / "poses" / f"{names[i]}.txt")


def run_poses(proc: Path):
    return lambda i: load_pose(proc / "poses" / f"{i:06d}.txt")


def self_check(src: Source, i: int) -> float:
    """Median pixel error of a frame's own points reprojected into itself (0 if point maps and poses agree)."""
    P, _ = src.points(i, 8)
    u, v, z, ok = project(P, src.c2w(i), src.K, *src.hw)
    h, w = src.hw
    vv, uu = np.mgrid[0:h:8, 0:w:8]
    d = src.depth(i)[vv, uu]
    keep = np.isfinite(d) & (d > 0.2) & (d < 6.0)
    return float(np.median(np.hypot(u[ok] - uu[keep][ok], v[ok] - vv[keep][ok]))) if ok.any() else float("nan")


def pairs_for(src: Source, n_pairs: int, min_gap: int, max_dist: float, max_angle: float, min_move: float = 0.2,
              min_turn: float = 10.0, seed=0):
    """Frame pairs at least min_gap frames apart (a later pass by the same place) that look at the same place."""
    n = len(src.names)
    T = [src.c2w(i) for i in range(n)]
    cand = []
    for i in range(n):
        for j in range(i + min_gap, n):
            dc = np.linalg.norm(T[i][:3, 3] - T[j][:3, 3])
            ang = np.degrees(np.arccos(np.clip(T[i][:3, 2] @ T[j][:3, 2], -1, 1)))
            if dc <= max_dist and ang <= max_angle and (dc >= min_move or ang >= min_turn):   # a different view
                cand.append((i, j))
    rng = np.random.default_rng(seed)
    if len(cand) > n_pairs:
        cand = [cand[k] for k in rng.choice(len(cand), n_pairs, replace=False)]
    return cand


def two_view(src: Source, pairs, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """(z of the early point in the late camera, r = late depth - z) over all pairs."""
    Z, R = [], []
    for i, j in pairs:
        P, _ = src.points(i, stride)
        u, v, z, ok = project(P, src.c2w(j), src.K, *src.hw)
        dj = src.depth(j)[v[ok], u[ok]]
        good = np.isfinite(dj) & (dj > 0.2)
        Z.append(z[ok][good]); R.append(dj[good] - z[ok][good])
    return (np.concatenate(Z), np.concatenate(R)) if Z else (np.zeros(0), np.zeros(0))


def core_sigma(r: np.ndarray) -> float:
    """Robust spread of the residuals of one surface seen twice: 1.4826 MAD of r within 0.5 m (occlusions out)."""
    r = r[np.abs(r) < 0.5]
    return float(1.4826 * np.median(np.abs(r - np.median(r)))) if len(r) else float("nan")


def fit_sigma(Z, R, s0: float = 0.005) -> tuple[float, float, float]:
    """sigma0 fixed; k1, k2 >= 0 fitted to the core spread of each distance bin (an upper envelope)."""
    zs, need = [], []
    for lo, hi in BINS:
        m = (Z >= lo) & (Z < hi)
        if m.sum() < 500:
            continue
        zs.append(np.median(Z[m])); need.append(max(core_sigma(R[m]) - s0, 0.0))
    zs, need = np.asarray(zs), np.asarray(need)
    if len(zs) < 2:
        return (s0, float("nan"), float("nan"))
    A = np.stack([zs, zs ** 2], 1)
    k, *_ = np.linalg.lstsq(A, need, rcond=None)
    k = np.maximum(k, 0)
    fit = A @ k
    k = k * max(1.0, max(need[b] / fit[b] for b in range(len(zs)) if fit[b] > 0)) if (fit > 0).any() else k
    return (s0, float(k[0]), float(k[1]))


def two_view_table(label, Z, R, fitted) -> list[str]:
    out = [f"### {label}", "",
           "| distance | samples | median r | core sigma | 68% abs r | THROUGH rate, default sigma | THROUGH rate, v5 sigma "
           "| THROUGH rate, fitted |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for lo, hi in BINS:
        m = (Z >= lo) & (Z < hi)
        if m.sum() < 200:
            continue
        z, r = Z[m], R[m]
        rate = lambda s: f"{100 * np.mean(r > 2 * sigma(z, s)):.1f}%"
        out.append(f"| {lo}-{hi} m | {m.sum()} | {100 * np.median(r):+.1f} cm | {100 * core_sigma(r):.1f} cm | {100 * np.quantile(abs(r), .68):.1f} cm "
                   f"| {rate(DEFAULT_SIGMA)} | {rate(TIGHT_SIGMA)} | {rate(fitted)} |")
    return out


def da3_vs_zed(da3, zed, n: int, n_frames: int) -> list[str]:
    idx = np.linspace(0, n - 1, n_frames).astype(int)
    rel, Zs, rel_s = [], [], []
    for i in idx:
        a, b = da3(i), zed(i)
        ok = np.isfinite(a) & np.isfinite(b) & (b > 0.3) & (b < 5.0) & (a > 0.1)
        if ok.sum() < 1000:
            continue
        s = np.median(b[ok] / a[ok])
        rel.append((a[ok] - b[ok]) / b[ok]); rel_s.append((a[ok] * s - b[ok]) / b[ok]); Zs.append(b[ok])
    Z, E, ES = np.concatenate(Zs), np.concatenate(rel), np.concatenate(rel_s)
    out = [f"### Depth Anything 3 against ZED depth, same frame ({len(rel)} frames)", "",
           "| ZED distance | samples | median rel. error | 68% abs rel. error | after one scale per frame: 68% | 95% |",
           "|---|---:|---:|---:|---:|---:|"]
    for lo, hi in BINS:
        m = (Z >= lo) & (Z < hi)
        if m.sum() < 200:
            continue
        out.append(f"| {lo}-{hi} m | {m.sum()} | {100 * np.median(E[m]):+.1f}% | {100 * np.quantile(abs(E[m]), .68):.1f}% "
                   f"| {100 * np.quantile(abs(ES[m]), .68):.1f}% | {100 * np.quantile(abs(ES[m]), .95):.1f}% |")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="recording: rgb/, depth/*.npy (ZED, metres), poses/")
    ap.add_argument("--da3", type=Path, required=True, help="processed run whose point maps hold DA3 depth")
    ap.add_argument("--slam", type=Path, help="processed run whose poses are DROID-SLAM's (default: --da3)")
    ap.add_argument("--pairs", type=int, default=150)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--min_gap", type=int, default=15, help="frames between the two views of a pair")
    ap.add_argument("--max_dist", type=float, default=1.0)
    ap.add_argument("--max_angle", type=float, default=30.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    names = json.loads((args.da3 / "capture.json").read_text())["frame_names"]
    K, hw = camera(args.raw)
    slam = args.slam or args.da3
    zed, da3 = zed_depth(args.raw, names), map_depth(args.da3)
    odom, droid = odom_poses(args.raw, names), run_poses(slam)
    sources = [Source("ZED depth, odometry poses", names, K, hw, zed, odom),
               Source("ZED depth, DROID-SLAM poses", names, K, hw, zed, droid),
               Source("DA3 depth, odometry poses", names, K, hw, da3, odom),
               Source("DA3 depth, DROID-SLAM poses", names, K, hw, da3, droid)]
    lines = [f"# Depth error budget for covis on `{args.raw.name}`", "",
             f"Two-view pairs: frames at least {args.min_gap} apart (of {len(names)}), camera centres within "
             f"{args.max_dist} m and view directions within {args.max_angle} deg; up to {args.pairs} pairs; "
             f"r = later depth - projected earlier depth (r > 2 sigma is THROUGH). Default sigma {DEFAULT_SIGMA}, "
             f"v5 sigma {TIGHT_SIGMA}; fitted: sigma0 + k1 z + k2 z^2 over the core spread (1.4826 MAD of |r| < 0.5 m) "
             f"of each distance bin. The two views of a pair are at least 0.2 m or 10 deg apart.", ""]
    fits = {}
    for src in sources:
        sc = self_check(src, len(src.names) // 2)
        pairs = pairs_for(src, args.pairs, args.min_gap, args.max_dist, args.max_angle)
        Z, R = two_view(src, pairs, args.stride)
        if len(Z) == 0:
            lines += [f"### {src.label}", "", f"No overlapping pairs (self-check {sc:.2f} px).", ""]
            continue
        fit = fit_sigma(Z, R)
        fits[src.label] = fit
        lines += two_view_table(src.label, Z, R, fit)
        lines += ["", f"{len(pairs)} pairs; own-frame reprojection self-check {sc:.2f} px; fitted sigma0, k1, k2 = "
                  f"{fit[0]}, {fit[1]:.4f}, {fit[2]:.4f}: 2 sigma = "
                  + ", ".join(f"{100 * 2 * sigma(z, fit):.0f} cm at {z} m" for z in (1.0, 2.0, 3.0)) + ".", ""]
    lines += da3_vs_zed(da3, zed, len(names), 40) + [""]
    lines += ["Smallest object whose removal can show (2 sigma: the far surface must be at least this far behind it):", "",
              "| sigma | 1 m | 2 m | 3 m |", "|---|---:|---:|---:|"]
    for lab, s in [("covis default", DEFAULT_SIGMA), ("v5 (ground-truth depth)", TIGHT_SIGMA)] + list(fits.items()):
        lines.append(f"| {lab} | " + " | ".join(f"{100 * 2 * sigma(z, s):.0f} cm" for z in (1.0, 2.0, 3.0)) + " |")
    args.out.write_text("\n".join(lines) + "\n")
    args.out.with_suffix(".json").write_text(json.dumps({k: list(v) for k, v in fits.items()}, indent=1))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
