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


def zed_step(raw: Path) -> int:
    """Pixel step from the recording to the pipeline's 640x360: 2 for a 1280x720 recording, 1 for a 640x360 one."""
    return max(1, round(int(yaml.safe_load((raw / "camera.yaml").read_text())["width"]) / 640))


def camera(raw: Path):
    """K and (h, w) at the pipeline's 640x360."""
    cam = yaml.safe_load((raw / "camera.yaml").read_text())
    f = zed_step(raw)
    K = np.array([[cam["fx"] / f, 0, cam["cx"] / f], [0, cam["fy"] / f, cam["cy"] / f], [0, 0, 1]])
    return K, (int(cam["height"]) // f, int(cam["width"]) // f)


def zed_depth(raw: Path, names: list[str]):
    f = zed_step(raw)
    if (raw / "depth" / f"{names[0]}.png").exists():             # sim recordings: 16-bit millimetres, 0 = none
        from PIL import Image
        return lambda i: np.asarray(Image.open(raw / "depth" / f"{names[i]}.png"))[::f, ::f].astype(np.float64) / 1000.0
    return lambda i: np.load(raw / "depth" / f"{names[i]}.npy")[::f, ::f].astype(np.float64)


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


def refined(src: Source, i: int, j: int, stride: int, iters: int = 12) -> np.ndarray | None:
    """World correction that aligns frame i's points with frame j's surface (projective point-to-plane ICP, the
    alignment a pose refinement could reach); None when too few points match."""
    P, _ = src.points(i, stride)
    h, w = src.hw
    d = src.depth(j)
    Tj = src.c2w(j)
    vv, uu = np.mgrid[0:h, 0:w]
    C = np.stack([(uu - src.K[0, 2]) / src.K[0, 0] * d, (vv - src.K[1, 2]) / src.K[1, 1] * d, d], -1)
    n = np.full_like(C, np.nan)
    n[2:-2, 2:-2] = np.cross(C[2:-2, 4:] - C[2:-2, :-4], C[4:, 2:-2] - C[:-4, 2:-2])
    with np.errstate(invalid="ignore", divide="ignore"):
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
    X = np.eye(4)
    for it in range(iters):
        q = P @ X[:3, :3].T + X[:3, 3]
        u, v, z, ok = project(q, Tj, src.K, h, w)
        W = np.linalg.inv(Tj)
        pc = (q @ W[:3, :3].T + W[:3, 3])[ok]
        t, m = C[v[ok], u[ok]], n[v[ok], u[ok]]
        e = np.einsum("ij,ij->i", t - pc, m)
        good = np.isfinite(e) & (np.linalg.norm(t - pc, axis=1) < (0.3 if it < 4 else 0.12))
        if good.sum() < 300:
            return None
        A = np.hstack([np.cross(pc[good], m[good]), m[good]]); b = e[good]
        wt = 1 / np.maximum(np.abs(b), 0.01)
        x = np.linalg.lstsq(A * np.sqrt(wt)[:, None], b * np.sqrt(wt), rcond=None)[0]
        a = np.linalg.norm(x[:3]); D = np.eye(4); D[:3, 3] = x[3:]
        if a > 1e-9:
            k = x[:3] / a; S = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            D[:3, :3] = np.eye(3) + np.sin(a) * S + (1 - np.cos(a)) * S @ S
        X = Tj @ D @ W @ X
    c = src.c2w(i)[:3, 3]
    if np.linalg.norm(X[:3, :3] @ c + X[:3, 3] - c) > 0.4:      # slid away along a flat scene
        return None
    return X


def zed_only(args) -> int:
    """Real recordings without a processed run: ZED depth with the robot's own poses, and with each pair aligned
    (what is left is the depth sensor's error). Pooled over the recordings, with a per-recording spread."""
    pooled = {"ZED depth, robot poses": [], "ZED depth, each pair aligned (ICP)": []}
    lines, fits = [f"# Real ZED 2i depth error on {', '.join(r.name for r in args.raw)}", ""], {}
    per = []
    for raw in args.raw:
        names = sorted(p.stem for p in (raw / "depth").iterdir() if p.suffix in (".npy", ".png"))
        K, hw = camera(raw)
        src = Source(raw.name, names, K, hw, zed_depth(raw, names), odom_poses(raw, names))
        pairs = pairs_for(src, args.pairs, args.min_gap, args.max_dist, args.max_angle)
        raw_r, ali_r, shift = [], [], []
        for i, j in pairs:
            X = refined(src, i, j, args.stride * 2)
            if X is None:
                continue
            raw_r.append(two_view(src, [(i, j)], args.stride))
            moved = Source(raw.name, names, K, hw, src.depth, lambda k, i=i, X=X: X @ src.c2w(k) if k == i else src.c2w(k))
            ali_r.append(two_view(moved, [(i, j)], args.stride))
            c = src.c2w(i)[:3, 3]; shift.append(np.linalg.norm(X[:3, :3] @ c + X[:3, 3] - c))
        if not raw_r:
            lines.append(f"- {raw.name}: {len(names)} frames, {len(pairs)} pairs, none aligned"); continue
        for lab, rs in zip(pooled, (raw_r, ali_r)):
            pooled[lab] += rs
        row = []
        for rs in (raw_r, ali_r):
            Z, R = (np.concatenate(v) for v in zip(*rs))
            row.append([core_sigma(R[(Z >= lo) & (Z < hi)]) for lo, hi in ((0.75, 1.25), (1.75, 2.5))])
        lines.append(f"- {raw.name}: {len(names)} frames, {len(raw_r)} of {len(pairs)} pairs aligned, median pose "
                     f"correction {100 * np.median(shift):.1f} cm; 2 sigma at 1 m / 2 m: robot poses "
                     f"{200 * row[0][0]:.1f} / {200 * row[0][1]:.1f} cm, aligned {200 * row[1][0]:.1f} / {200 * row[1][1]:.1f} cm")
    lines.append("")
    for lab, rs in pooled.items():
        if not rs:
            continue
        Z, R = (np.concatenate(v) for v in zip(*rs))
        fit = fit_sigma(Z, R); fits[lab] = fit
        lines += two_view_table(lab, Z, R, fit) + ["", f"fitted sigma0, k1, k2 = {fit[0]}, {fit[1]:.4f}, {fit[2]:.4f}: "
                  "2 sigma = " + ", ".join(f"{200 * sigma(z, fit):.0f} cm at {z} m" for z in (1.0, 2.0, 3.0)) + ".", ""]
    args.out.write_text("\n".join(lines) + "\n")
    args.out.with_suffix(".json").write_text(json.dumps({k: list(v) for k, v in fits.items()}, indent=1))
    print("\n".join(lines))
    return 0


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
    ap.add_argument("--raw", type=Path, nargs="+", required=True,
                    help="recording(s): rgb/, depth/ (*.npy metres or *.png mm), poses/; several only without --da3")
    ap.add_argument("--da3", type=Path, help="processed run whose point maps hold DA3 depth; without it only the "
                    "recordings' own depth and poses are measured")
    ap.add_argument("--slam", type=Path, help="processed run whose poses are DROID-SLAM's (default: --da3)")
    ap.add_argument("--pairs", type=int, default=150)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--min_gap", type=int, default=15, help="frames between the two views of a pair")
    ap.add_argument("--max_dist", type=float, default=1.0)
    ap.add_argument("--max_angle", type=float, default=30.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.da3 is None:
        return zed_only(args)
    if len(args.raw) != 1:
        ap.error("--da3 takes one --raw recording")
    args.raw = args.raw[0]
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
