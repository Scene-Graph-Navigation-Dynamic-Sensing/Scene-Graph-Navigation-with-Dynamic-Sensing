"""How well each cue separates right from wrong detection-memory pairs, using the memory a perfect tracker builds.

For active (non-dormant) pairs within 1 m and for dormant pairs: AUROC of each cue (right vs wrong pair), medians,
and the share of wrong dormant pairs that beat the right one for the same detection.
python -m unified_sg.checks.cue_diag <episode> [n_vert]
"""
import sys

import numpy as np
from scipy.stats import rankdata


def roc_auc_score(y, x):
    r = rankdata(x); p = y == 1
    return float((r[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum()))

import unified_sg.tracker as T
from unified_sg.cues import CUE_NAMES, pair_cues

name = sys.argv[1]; nv = int(sys.argv[2]) if len(sys.argv) > 2 else 32
ep = T.EpisodeCache(f"outputs/unified_sg/cache/{name}_dinov3-vits16plus_672_s3.npz")
rows = {"active": [], "dormant": []}
orig = T.pair_cues


def spy(dets, nodes, fi, *a):
    E, nv_ = orig(dets, nodes, fi, *a)
    for i, d in enumerate(dets):
        for j, n in enumerate(nodes):
            right = n.gt == d["obj"]
            if n.state == 2:
                rows["dormant"].append((right, *E[i, j]))
            elif np.expm1(E[i, j, 5]) < 1.0:
                rows["active"].append((right, *E[i, j]))
    return E, nv_


T.pair_cues = spy
T.run(ep, "gt", n_vert=nv)
for k, r in rows.items():
    r = np.array(r)
    if len(r) == 0 or r[:, 0].min() == r[:, 0].max():
        print(k, "no positives/negatives", len(r)); continue
    y = r[:, 0]
    print(f"{k}: {int(y.sum())} right, {int((1 - y).sum())} wrong pairs")
    s = T.rule_scores(r[None, :, 1:], 0.5, 1)[0, :-1] if False else None
    for c, nme in enumerate(CUE_NAMES):
        x = r[:, 1 + c]
        if x.std() == 0:
            continue
        au = roc_auc_score(y, x)
        print(f"   {nme:14s} AUROC {max(au, 1 - au):.3f} ({'+' if au >= .5 else '-'})  median right {np.median(x[y == 1]):.3f}  wrong {np.median(x[y == 0]):.3f}")
    E = r[None, :, 1:]
    for v in (0, 1):
        sc = np.exp(T.rule_scores(E, 0.5, v)[0, :-1])
        print(f"   rule v{v} score AUROC {roc_auc_score(y, sc):.3f}  median right {np.median(sc[y == 1]):.3f}  wrong {np.median(sc[y == 0]):.3f}")
