"""Why moved objects are not revived: for each moved object, its first detections after the move, with the state and
cues of its original memory node (the node holding it before the move) under the rule v1 tracker.
python -m unified_sg.checks.moved_diag <episode>
"""
import sys
from collections import defaultdict

import numpy as np

import unified_sg.tracker as T
from unified_sg.data.dynamic_scenes import DEFAULT_ROOT, Episode

name = sys.argv[1]
ep = T.EpisodeCache(f"outputs/unified_sg/cache/{name}_dinov3-vits16plus_672_s3.npz")
events = Episode(f"{DEFAULT_ROOT}/{name}").events
move_at = {}
for e in events:
    if e["type"] in ("move", "carry"):
        for o in e["objects"]:
            move_at.setdefault(int(o), e["frame"])
shown = defaultdict(int)
orig = T.pair_cues
st = {"fi": 0}


def spy(dets, nodes, fi, *a):
    E, nv = orig(dets, nodes, fi, *a)
    f = ep.frames[fi]
    for i, d in enumerate(dets):
        o = d["obj"]
        if o in move_at and f >= move_at[o] and shown[o] < 3:
            cand = [j for j, n in enumerate(nodes) if n.gt == o and n.born < np.searchsorted(ep.frames, move_at[o])]
            if not cand:
                print(f"obj {o} cls {ep.cls[ep.rows[fi][i]]} frame {f}: no pre-move node"); shown[o] += 1; continue
            j = cand[0]; g = lambda k: E[i, j, T.CI[k]]
            sc = np.exp(T.rule_scores(E[i:i + 1, j:j + 1], 0.3, 1)[0, 0])
            best = int(np.argmax(np.exp(T.rule_scores(E[i:i + 1], 0.3, 1)[0, :-1]))) if len(nodes) else -1
            print(f"obj {o} cls {ep.cls[ep.rows[fi][i]]} frame {f} (moved {move_at[o]}) px {d['n_px']}: node state "
                  f"{nodes[j].state} r {nodes[j].r:.2f} score {sc:.2f} cos {g('cos_max'):.2f} fal "
                  f"{np.expm1(g('shape_fit_al')):.2f} size {g('size_diff'):.2f} dist {np.expm1(g('dist3d')):.1f} "
                  f"inview {g('inview'):.2f} | best node {best} gt {nodes[best].gt if best >= 0 else None}")
            shown[o] += 1
    return E, nv


T.pair_cues = spy
T.run(ep, "rule", rule_thr=0.3, rule_version=1)
