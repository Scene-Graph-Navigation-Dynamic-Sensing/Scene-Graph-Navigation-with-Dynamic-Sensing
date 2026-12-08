"""Why do tracks switch on a video without ground truth? For consecutive-frame mask pairs (IoU >= 0.5, almost surely
the same object) that got different ids: the cues between the frame-t+1 detection and the frame-t node, compared with
pairs that kept their id. Also the frame-to-frame jump of the 3D centroid of such pairs (pose/depth noise).
python -m unified_sg.checks.switch_diag video:test_mp4@yoloe_sam2
"""
import sys
from collections import defaultdict

import numpy as np

from unified_sg.cues import CUE_NAMES, pair_cues, unpack
from unified_sg.tracker import CI, EpisodeCache, PRESENCE, run
from unified_sg.train_track import cache_path

name = sys.argv[1]
ep = EpisodeCache(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))
rec = {"kept": defaultdict(list), "switched": defaultdict(list)}
orig = pair_cues.__wrapped__ if hasattr(pair_cues, "__wrapped__") else None
import unified_sg.tracker as T
state = {}
real = T.pair_cues


def spy(dets, nodes, fi, *a):
    E, nv = real(dets, nodes, fi, *a)
    state[fi] = (E, [n.tid for n in nodes], ep.rows[fi])
    return E, nv


T.pair_cues = spy
pred, mem, _ = run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=PRESENCE)
cent = ep.keys["centroid"]
for fi in range(1, len(ep.frames)):
    a, b = ep.rows[fi - 1], ep.rows[fi]
    if not len(a) or not len(b) or fi not in state:
        continue
    ma = np.stack([unpack(ep.keys["mask_q"][r], ep.shape) for r in a]).reshape(len(a), -1).astype(np.float32)
    mb = np.stack([unpack(ep.keys["mask_q"][r], ep.shape) for r in b]).reshape(len(b), -1).astype(np.float32)
    inter = ma @ mb.T
    iou = inter / (ma.sum(1)[:, None] + mb.sum(1)[None] - inter + 1e-6)
    E, tids, rows = state[fi]
    for i, j in zip(*np.nonzero(iou >= 0.5)):
        t_prev = pred[a[i]]
        if t_prev not in tids:
            continue
        k = "kept" if pred[b[j]] == t_prev else "switched"
        e = E[list(rows).index(b[j]), tids.index(t_prev)]
        for c in ["dist3d", "proj_in_mask", "hull_iou", "cos_max", "shape_fit", "size_diff"]:
            v = e[CI[c]]
            rec[k][c].append(np.expm1(v) if c in ("dist3d", "shape_fit") else v)
        rec[k]["centroid_jump"].append(np.linalg.norm(cent[b[j]] - cent[a[i]]))
        rec[k]["iou2d"].append(iou[i, j])
for k in ["kept", "switched"]:
    print(f"{k}: {len(rec[k]['iou2d'])} pairs")
    for c, v in rec[k].items():
        v = np.array(v)
        print(f"   {c:14s} median {np.median(v):7.3f}   p10 {np.percentile(v, 10):7.3f}   p90 {np.percentile(v, 90):7.3f}")
sw = np.array(rec["switched"]["dist3d"]); fit = np.array(rec["switched"]["shape_fit"])
print("switched pairs failing the rule's location gate (dist >= 1 m and fit >= 1):", int(((sw >= 1) & (fit >= 1)).sum()))
print("switched pairs with appearance cos < 0.6:", int((np.array(rec['switched']['cos_max']) < 0.6).sum()))

# what took the detection, and what happened to the node it should have kept
born = {}
for r in range(len(pred)):
    born.setdefault(int(pred[r]), int(ep.det_frame[r]))
why = defaultdict(int)
for fi in range(1, len(ep.frames)):
    a, b = ep.rows[fi - 1], ep.rows[fi]
    if not len(a) or not len(b):
        continue
    ma = np.stack([unpack(ep.keys["mask_q"][r], ep.shape) for r in a]).reshape(len(a), -1).astype(np.float32)
    mb = np.stack([unpack(ep.keys["mask_q"][r], ep.shape) for r in b]).reshape(len(b), -1).astype(np.float32)
    inter = ma @ mb.T
    iou = inter / (ma.sum(1)[:, None] + mb.sum(1)[None] - inter + 1e-6)
    now = {int(pred[r]): r for r in b}
    for i, j in zip(*np.nonzero(iou >= 0.5)):
        tp, tn = int(pred[a[i]]), int(pred[b[j]])
        if tp == tn:
            continue
        new = born[tn] == fi
        prev_taken = tp in now                       # the old node was matched to another detection this frame
        if prev_taken:
            other = now[tp]
            # is that other detection overlapping the same object (nested / split masks)?
            ov = inter[i, list(b).index(other)] / max(mb[list(b).index(other)].sum(), 1)
            why[("new node" if new else "existing node") + (", old node took an overlapping mask" if ov > 0.3 else ", old node took another mask")] += 1
        else:
            why[("new node" if new else "existing node") + ", old node unmatched"] += 1
print("switch causes:")
for k, v in sorted(why.items(), key=lambda x: -x[1]):
    print(f"   {v:4d}  {k}")
