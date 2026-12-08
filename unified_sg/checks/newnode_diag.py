"""Why does an object get a new node? For every node the rule tracker creates on a (no ground truth) video: the existing
node that looks most like the detection (appearance cos_max), with its location / shape / state cues and which rule
condition kept them apart.
python -m unified_sg.checks.newnode_diag video:test_mp4@yoloe_sam2
"""
import sys
from collections import Counter

import numpy as np

import unified_sg.tracker as T
from unified_sg.tracker import CI, PRESENCE, RELOC, EpisodeCache, rule_scores, run
from unified_sg.train_track import cache_path

name = sys.argv[1]
ep = EpisodeCache(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))
real, frames = T.pair_cues, {}


def spy(dets, nodes, fi, *a):
    E, nv = real(dets, nodes, fi, *a)
    frames[fi] = (E, [n.tid for n in nodes], [int(n.state) for n in nodes], [n.born for n in nodes])
    return E, nv


T.pair_cues = spy
pred, mem, _ = run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=PRESENCE)
born = {}
for r in range(len(pred)):
    born.setdefault(int(pred[r]), r)
C, rows_out = Counter(), []
for t, r in born.items():
    fi = int(ep.det_frame[r])
    if fi not in frames or not frames[fi][1]:
        C["first frame / empty memory"] += 1
        continue
    E, tids, states, borns = frames[fi]
    i = list(ep.rows[fi]).index(r)
    e = E[i]
    j = int(np.argmax(e[:, CI["cos_max"]]))
    cos, dist, fit = e[j, CI["cos_max"]], np.expm1(e[j, CI["dist3d"]]), np.expm1(e[j, CI["shape_fit"]])
    size, inview, fal = e[j, CI["size_diff"]], e[j, CI["inview"]], np.expm1(e[j, CI["shape_fit_al"]])
    st = ["tentative", "confirmed", "dormant"][states[j]]
    s = np.exp(rule_scores(E, 0.3, 1)[i, j])
    if cos < 0.85:
        why = "no look-alike in memory (cos < 0.85): probably a really new object or a very different view"
    elif s > 0.3:
        why = "score above threshold but lost the Hungarian (node taken by another detection)"
    elif st != "dormant" and dist >= 1 and fit >= 1:
        why = f"{st} node, location gate: > 1 m away and shape does not fit (pose/depth drift?)"
    elif st == "dormant":
        why = "dormant node, relocation checks failed (" + ", ".join(
            k for k, bad in [("cos<0.8", cos < RELOC["cos"]), ("aligned fit>1", fal > RELOC["fit"]),
                             ("size>1", size > RELOC["size"])] if bad) + ")"
    else:
        why = f"{st} node within gate but score {s:.2f} <= 0.3"
    C[why] += 1
    rows_out.append((fi, t, tids[j], st, cos, dist, fit, size, inview, s))
print(f"{name}: {len(born)} nodes created, {len(set(pred.tolist()))} ids")
for k, v in C.most_common():
    print(f"  {v:4d}  {k}")
R = np.array([x[4:] for x in rows_out], np.float32)
look = R[:, 0] >= 0.85
print(f"\nnew nodes with a look-alike (cos >= 0.85) in memory: {look.sum()}")
for k, c in enumerate(["cos", "dist3d m", "shape fit", "size diff", "inview", "rule score"]):
    v = R[look, k]
    print(f"   {c:10s} median {np.median(v):6.2f}  p25 {np.percentile(v, 25):6.2f}  p75 {np.percentile(v, 75):6.2f}")
print("\nstate of that look-alike:", Counter(x[3] for x, l in zip(rows_out, look) if l))

# do the new node's points lie on an existing node (fragment / part of an object already in memory)?
on, frag_taken, n_all = 0, 0, 0
for t, r in born.items():
    fi = int(ep.det_frame[r])
    if fi not in frames or not frames[fi][1]:
        continue
    E, tids, states, borns = frames[fi]
    i = list(ep.rows[fi]).index(r)
    fit = np.expm1(E[i, :, CI["shape_fit"]]); dist = np.expm1(E[i, :, CI["dist3d"]])
    j = int(np.argmin(fit)); n_all += 1
    if fit[j] < 1.0 and dist[j] < 1.0:
        on += 1
        matched_now = {int(pred[q]) for q in ep.rows[fi] if q != r}
        frag_taken += tids[j] in matched_now
print(f"\nnew nodes whose points lie on an existing node (relative fit < 1, < 1 m): {on} of {n_all}; "
      f"that node matched by another detection in the same frame: {frag_taken}")
