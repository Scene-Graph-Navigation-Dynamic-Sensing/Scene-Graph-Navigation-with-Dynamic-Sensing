"""Sharpness of each object's fused points: local thickness = sqrt(smallest PCA eigenvalue of each point's 16 nearest
neighbours), median over the object (mm). A clean surface is thin; depth / pose disagreement between views thickens it.
python -m unified_sg.checks.thickness video:test2@yoloe_sam2 video:test2a@yoloe_sam2 -- chair,laptop,bottle,monitor,bag,book
"""
import sys
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from unified_sg import primitives as pr
from unified_sg import vertex_model as vm
from unified_sg.live.render_shapes import group_of
from unified_sg.tracker import PRESENCE, EpisodeCache, run
from unified_sg.train_track import cache_path

i = sys.argv.index("--")
eps, classes = sys.argv[1:i], sys.argv[i + 1].split(",")
for name in eps:
    ep = EpisodeCache(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))
    pred, _, _ = run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=PRESENCE, same_place=True)
    rng = np.random.default_rng(0)
    res = {}
    for cl in classes:
        c_ = [t for t in set(pred.tolist()) if Counter(group_of(str(ep.cls[r])) for r in np.nonzero(pred == t)[0]).most_common(1)[0][0] == cl]
        if not c_:
            continue
        t = max(c_, key=lambda t: (pred == t).sum()); rs = np.nonzero(pred == t)[0]
        buf = np.zeros((0, 3))
        for r in rs:
            P = ep.keys["dense"][r]; buf = pr.thin(np.concatenate([buf, P[vm.dense_points(P)]]), rng=rng)
        _, nb = cKDTree(buf).query(buf, k=16)
        X = buf[nb] - buf[nb].mean(1, keepdims=True)
        w = np.linalg.eigvalsh(np.einsum("nki,nkj->nij", X, X) / 16)
        res[cl] = round(1e3 * float(np.median(np.sqrt(np.maximum(w[:, 0], 0)))), 1)
    print(name, "local thickness (mm):", res, flush=True)
