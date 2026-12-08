"""Does the carved solid separate same / different objects better than the vertex shape fit?
For every detection x node pair closer than 1 m (rule tracker, solid on): free_share = share of the detection's points in
voxels the node's solid has confidently seen empty; shape_fit = the existing cue. AUC for "different object" (higher
value = different), on all near pairs and on hard ones (< 0.3 m, where location cannot tell them apart).
python -m unified_sg.checks.solid_cue <episode> ...
"""
import sys

import numpy as np

import unified_sg.tracker as T
from unified_sg.memory import Memory
from unified_sg.train_track import cache_path


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    r = allv.argsort().argsort() + 1.0
    # average ranks for ties
    from scipy.stats import rankdata
    r = rankdata(allv)
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


for name in sys.argv[1:]:
    ep = T.EpisodeCache(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))
    rec = []
    orig = T.pair_cues

    def spy(dets, nodes, fi, *a):
        E, nv = orig(dets, nodes, fi, *a)
        for i, d in enumerate(dets):
            P = Memory._pts(d)
            for j, n in enumerate(nodes):
                dist = float(np.expm1(E[i, j, T.CI["dist3d"]]))
                if dist > 1.0 or n.solid is None or n.solid.views < 3 or n.gt < 0:
                    continue
                rec.append((n.gt != d["obj"], dist, n.solid.free_share(P), float(np.expm1(E[i, j, T.CI["shape_fit"]]))))
        return E, nv
    T.pair_cues = spy
    T.run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=T.PRESENCE, same_place=True, n_vert=32, solid=True)
    T.pair_cues = orig
    R = np.array(rec)
    print(f"\n{name[:60]}: {len(R)} near pairs, {int(R[:, 0].sum())} different-object")
    for lab, m in [("near < 1 m", np.ones(len(R), bool)), ("hard < 0.3 m", R[:, 1] < 0.3)]:
        diff, same = R[m & (R[:, 0] == 1)], R[m & (R[:, 0] == 0)]
        print(f"  {lab:13s} same {len(same):6d} diff {len(diff):6d} | AUC free_share {auc(diff[:, 2], same[:, 2]):.3f} "
              f" shape_fit {auc(diff[:, 3], same[:, 3]):.3f} | free_share median same {np.median(same[:, 2]):.3f} "
              f"diff {np.median(diff[:, 2]):.3f}  same>0.3: {(same[:, 2] > 0.3).mean():.3f}  diff>0.3: {(diff[:, 2] > 0.3).mean():.3f}",
              flush=True)
