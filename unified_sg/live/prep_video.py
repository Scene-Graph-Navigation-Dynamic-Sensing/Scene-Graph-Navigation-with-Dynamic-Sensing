"""Phone video -> frames, metric depth, poses for the unified tracker (z-up world, OpenCV camera axes).

Reuses a finished `offline_video_benchmark.py prepare-video` run (read only): its intrinsics (DA3-estimated focal) and
DROID-SLAM poses, gravity-aligned with y up. Depth is recomputed with the same model and scaling (DA3METRIC-LARGE,
canonical focal 300 px), so it matches the depth DROID-SLAM saw. Only the frames listed in its frames.json are kept.

Run in the `scene_graph` env (it has depth_anything_3):
python -m unified_sg.live.prep_video --video Test.mp4 --bench .../offline_bench/test_mp4 --out outputs/unified_sg/video/test_mp4
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

Y_UP_TO_Z_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], np.float64)   # (x, y, z) -> (x, -z, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    bench, out = Path(a.bench), Path(a.out)
    (out / "rgb").mkdir(parents=True, exist_ok=True); (out / "depth").mkdir(exist_ok=True)
    meta = json.load(open(bench / "frames.json"))
    K = np.load(bench / "K.npy"); poses = np.load(bench / "poses.npy")
    srcs = [fr["src"] for fr in meta["frames"]]
    want = set(srcs)
    cap = cv2.VideoCapture(a.video)
    k = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if k in want:
            cv2.imwrite(str(out / "rgb" / f"{k:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        k += 1
    H, W = cv2.imread(str(out / "rgb" / f"{srcs[0]:06d}.jpg")).shape[:2]
    print(f"[video] {k} frames, kept {len(srcs)} ({W}x{H})", flush=True)

    import torch
    from depth_anything_3.api import DepthAnything3
    from PIL import Image
    f = float(K[0, 0])
    model = DepthAnything3.from_pretrained("depth-anything/DA3METRIC-LARGE").to(a.device).eval()
    t0 = time.time()
    for i, s in enumerate(srcs):
        rgb = cv2.cvtColor(cv2.imread(str(out / "rgb" / f"{s:06d}.jpg")), cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            d = np.asarray(model.inference([Image.fromarray(rgb)]).depth[0], np.float32)
        d *= 0.5 * (f * d.shape[1] / W + f * d.shape[0] / H) / 300.0
        d = cv2.resize(d, (W, H), interpolation=cv2.INTER_LINEAR)
        np.save(out / "depth" / f"{s:06d}.npy", np.where(np.isfinite(d) & (d > 0), d, 0).astype(np.float16))
        if i % 100 == 0:
            print(f"[depth] {i}/{len(srcs)} median {np.median(d):.2f} m {(time.time() - t0) / (i + 1):.3f} s/frame", flush=True)
    np.save(out / "K.npy", K)
    np.save(out / "poses.npy", np.einsum("ij,njk->nik", Y_UP_TO_Z_UP, poses))      # all source frames, z up
    json.dump({**meta, "world": "z up (bench poses rotated)", "bench": str(bench)}, open(out / "frames.json", "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
