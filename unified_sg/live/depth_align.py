"""Per-frame depth scale alignment for monocular video depth: each frame's depth map is rescaled so it agrees with the
scene built from the frames before it (projected into the frame; robust median of depth ratios over pixels where both
see the same surface, |log ratio| < 0.3; scale limited to [0.8, 1.25]). The aligned frame is then added to the scene
(2 cm voxels, capped). Writes a new video directory that shares rgb / masks / poses and has the aligned depth.
python -m unified_sg.live.depth_align test2 test2a
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

from unified_sg.live.video import VideoEpisode

CAP = 400_000


def main():
    src, dst = sys.argv[1], sys.argv[2]
    ep = VideoEpisode(f"outputs/unified_sg/video/{src}")
    out = Path(f"outputs/unified_sg/video/{dst}"); (out / "depth").mkdir(parents=True, exist_ok=True)
    for f in ["rgb", "masks_yoloe_sam2.npz", "masks.npz", "K.npy", "poses.npy", "frames.json"]:
        if (ep.path / f).exists() and not (out / f).exists():
            os.symlink((ep.path / f).resolve(), out / f)
    K = ep.K; H, W = ep.H, ep.W
    scene = np.zeros((0, 3), np.float32)
    scales = []
    q = 4
    for i in range(ep.n_frames):
        D = ep.depth(i); T = ep.pose(i)
        s = 1.0
        if len(scene):
            w2c = np.linalg.inv(T)
            p = scene @ w2c[:3, :3].T + w2c[:3, 3]
            z = p[:, 2]; ok = z > 0.1
            u = (K[0, 0] * p[ok, 0] / z[ok] + K[0, 2]) / q; v = (K[1, 1] * p[ok, 1] / z[ok] + K[1, 2]) / q
            ui, vi, zz = u.astype(int), v.astype(int), z[ok]
            m = (ui >= 0) & (ui < W // q) & (vi >= 0) & (vi < H // q)
            zb = np.full((H // q, W // q), np.inf, np.float32)
            np.minimum.at(zb, (vi[m], ui[m]), zz[m])                      # nearest scene surface per cell
            Dq = D[: H // q * q, : W // q * q].reshape(H // q, q, W // q, q).mean((1, 3))
            both = np.isfinite(zb) & (Dq > 0.1)
            r = zb[both] / Dq[both]
            r = r[np.abs(np.log(r)) < 0.3]
            if len(r) > 300:
                s = float(np.clip(np.median(r), 0.8, 1.25))
        D = D * s
        scales.append(s)
        np.save(out / "depth" / f"{ep.srcs[i]:06d}.npy", D.astype(np.float16))
        v, u = np.mgrid[0:H:8, 0:W:8]; z = D[v, u]; ok = (z > 0.1) & (z < 5)
        x = (u[ok] + 0.5 - K[0, 2]) / K[0, 0] * z[ok]; y = (v[ok] + 0.5 - K[1, 2]) / K[1, 1] * z[ok]
        P = (np.stack([x, y, z[ok]], 1) @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
        scene = np.concatenate([scene, P])
        k = np.floor(scene / 0.02).astype(np.int64)
        _, idx = np.unique(k, axis=0, return_index=True)
        scene = scene[np.sort(idx)]
        if len(scene) > CAP:
            scene = scene[np.random.default_rng(i).choice(len(scene), CAP, replace=False)]
    sc = np.array(scales)
    json.dump({"scales": scales}, open(out / "depth_scales.json", "w"))
    print(f"scales: median {np.median(sc):.3f}, p5 {np.percentile(sc, 5):.3f}, p95 {np.percentile(sc, 95):.3f}, "
          f"frames changed > 3 %: {(np.abs(sc - 1) > 0.03).mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
