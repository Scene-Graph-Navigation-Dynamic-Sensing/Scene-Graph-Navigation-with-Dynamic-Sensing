"""Fragment absorption: which cues separate "another mask of an object already matched this frame" (video) from
"a different object lying on / next to a matched object" (ground-truth episodes)?
For every detection and every node matched by ANOTHER detection in the same frame, with relative fit < 1 and < 1 m:
appearance cos_max, 2D adjacency of the two masks, size ratio.
python -m unified_sg.checks.fragment_diag <episode> ...
"""
import sys

import cv2
import numpy as np

import unified_sg.tracker as T
from unified_sg.cues import unpack
from unified_sg.tracker import CI, PRESENCE, EpisodeCache, run
from unified_sg.train_track import cache_path

for name in sys.argv[1:]:
    ep = EpisodeCache(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))
    real, frames = T.pair_cues, {}

    def spy(dets, nodes, fi, *a):
        E, nv = real(dets, nodes, fi, *a)
        frames[fi] = (E, [n.tid for n in nodes], [n.gt for n in nodes])
        return E, nv

    T.pair_cues = spy
    pred, mem, _ = run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=PRESENCE)
    T.pair_cues = real
    gt = ep.obj.min() >= 0 and not name.startswith("video")
    same, diff = [], []
    for fi, (E, tids, gts) in frames.items():
        rows = list(ep.rows[fi])
        owner = {int(pred[r]): k for k, r in enumerate(rows)}
        masks = [cv2.dilate(unpack(ep.keys["mask_q"][r], ep.shape).astype(np.uint8), np.ones((5, 5), np.uint8)) for r in rows]
        for i, r in enumerate(rows):
            for j, t in enumerate(tids):
                k = owner.get(t)
                if k is None or k == i:
                    continue
                fit, dist = np.expm1(E[i, j, CI["shape_fit"]]), np.expm1(E[i, j, CI["dist3d"]])
                if fit >= 1 or dist >= 1:
                    continue
                adj = float((masks[i] & masks[k]).any())
                v = (E[i, j, CI["cos_max"]], adj, E[i, j, CI["size_diff"]], fit, int(pred[r]) == t)
                if gt:
                    (same if ep.obj[r] == gts[j] else diff).append(v)
                else:
                    same.append(v)
    for lab, X in [("same object" if gt else "video (mostly fragments)", same), ("different object", diff)]:
        if not X:
            continue
        X = np.array(X, np.float32)
        print(f"{name[:36]:36s} {lab:26s} n={len(X):5d}  cos p10/50/90 {np.percentile(X[:,0],10):.2f}/{np.median(X[:,0]):.2f}/"
              f"{np.percentile(X[:,0],90):.2f}  adjacent {X[:,1].mean():.2f}  fit med {np.median(X[:,3]):.2f}  "
              f"cos>=0.9&adj: {((X[:,0]>=0.9)&(X[:,1]>0)).mean():.3f}  cos>=0.85&adj: {((X[:,0]>=0.85)&(X[:,1]>0)).mean():.3f}")
