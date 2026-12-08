"""Per-frame time of each stage on a cached episode / prepared video (seconds per frame, mean over frames).
python -m unified_sg.checks.timing video:test_mp4 [n_frames]
"""
import sys
import time

import numpy as np
import torch

from unified_sg import gpu_ops
from unified_sg.checks.decisions import load_head
from unified_sg.data.cache import build
from unified_sg.data.sources import open_episode
from unified_sg.encoder import SceneEncoder
from unified_sg.geometry import backproject, fps, object_geometry
from unified_sg.tracker import EpisodeCache, PRESENCE, run
from unified_sg.train_track import cache_path

name = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 150
ep = open_episode(name)
enc = SceneEncoder(img_size=672, half=True, backbone="/home/ravindu/Piumal/models/dinov3-vits16plus-pretrain-lvd1689m")
rng = np.random.default_rng(0)
T = {k: [] for k in ["load", "backbone", "tokens", "geometry"]}
frames = list(range(0, min(N, ep.n_frames)))
for f in frames[:5]:                                   # warm-up
    enc.object_tokens(enc.features(ep.rgb(f)), ep.object_masks(f)[1]) if len(ep.object_masks(f)[0]) else None
n_det = []
for f in frames:
    t0 = time.perf_counter()
    rgb, depth, c2w = ep.rgb(f), ep.depth(f), ep.pose(f); ids, masks = ep.object_masks(f)
    t1 = time.perf_counter()
    ff = enc.features(rgb); torch.cuda.synchronize()
    t2 = time.perf_counter()
    if len(ids):
        tok = enc.object_tokens(ff, masks); torch.cuda.synchronize()
    t3 = time.perf_counter()
    if gpu_ops.DEVICE.type == "cuda":
        gpu_ops.lift_objects(depth, ep.K, c2w, masks, rng, 256)
    else:
        clouds = []
        for m in masks:
            g = object_geometry(depth, ep.K, c2w, m, rng, shape=False)
            p = backproject(depth, ep.K, c2w, m)
            if len(p):
                clouds.append(p[rng.choice(len(p), min(len(p), 4096), replace=False)])
        gpu_ops.fps_batch(clouds, 256, rng)
    torch.cuda.synchronize()
    t4 = time.perf_counter()
    T["load"].append(t1 - t0); T["backbone"].append(t2 - t1); T["tokens"].append(t3 - t2); T["geometry"].append(t4 - t3)
    n_det.append(len(ids))
print(f"device for geometry/tracker: {gpu_ops.DEVICE}")
print(f"{name}: {len(frames)} frames, {np.mean(n_det):.1f} detections/frame")
for k, v in T.items():
    print(f"  {k:10s} {1000 * np.mean(v):7.1f} ms")

c = EpisodeCache(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))
c.frames = c.frames[:len(frames)]                      # time the tracker on the same frames
head = load_head("outputs/unified_sg/m2/track_head_dinov3-vits16plus_672_mixed_pair_v32.pt")
for label, kw in [("rule v1", dict(mode="rule", rule_version=1, rule_thr=0.3)),
                  ("rule v1 + presence", dict(mode="rule", rule_version=1, rule_thr=0.3, presence_check=PRESENCE)),
                  ("head", dict(mode="head", head=head, gate=1.0)),
                  ("head + presence", dict(mode="head", head=head, gate=1.0, presence_check=PRESENCE))]:
    t0 = time.perf_counter(); pred, mem, _ = run(c, **kw); dt = (time.perf_counter() - t0) / len(c.frames)
    print(f"  tracker {label:20s} {1000 * dt:7.1f} ms/frame  (memory at end: {len(mem.nodes)} nodes)")
