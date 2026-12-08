"""Sort a tracker run's assignment mistakes by type (labels from the run's own memory, as in training):
  wrong_active   matched a non-dormant node that holds another object
  wrong_revive   revived a dormant node that holds another object
  missed_match   started a new node although a node holding this object existed (split)
  missed_revive  ... and that node was dormant
python -m unified_sg.checks.error_types <episode> <rule_version> <thr> [n_vert]
"""
import sys
from collections import Counter

import numpy as np

import unified_sg.tracker as T
from unified_sg.memory import DORMANT

name, v, thr = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
nv = int(sys.argv[4]) if len(sys.argv) > 4 else 32
ep = T.EpisodeCache(f"outputs/unified_sg/cache/{name}_dinov3-vits16plus_672_s3.npz")
C = Counter()
orig_solve = T.solve
state = {}


orig_cues = T.pair_cues


def spy_cues(dets, nodes, fi, *a):
    E, nv_ = orig_cues(dets, nodes, fi, *a)
    state["E"], state["rows"] = E, ep.rows[fi]
    return E, nv_


def spy_labels(dets, nodes):
    lab = orig_labels(dets, nodes)
    state["lab"], state["nodes"], state["dets"] = lab, nodes, dets
    return lab


def spy_solve(logP, min_p=0.0):
    a = orig_solve(logP, min_p)
    lab, nodes, dets = state["lab"], state["nodes"], state["dets"]
    for i, j in enumerate(a):
        if j >= 0 and j != lab[i]:
            if nodes[j].gt_votes.get(dets[i]["obj"], 0) > 0:
                C["duplicate_node"] += 1      # a node that also holds this object (a split track), not a mix-up
            else:
                C["wrong_revive" if nodes[j].state == DORMANT else "wrong_active"] += 1
        elif j < 0 and lab[i] >= 0:
            C["missed_revive" if nodes[lab[i]].state == DORMANT else "missed_match"] += 1
            E = state["E"][i, lab[i]]
            g = lambda k: E[T.CI[k]]
            sc = np.exp(T.rule_scores(state["E"][i:i + 1, lab[i]:lab[i] + 1], thr, v)[0, 0])
            other = [k for k in range(len(a)) if a[k] == lab[i]]
            print(f"  miss obj {dets[i]['obj']} cls {ep.cls[state['rows'][i]]} px {dets[i]['n_px']} state {nodes[lab[i]].state} "
                  f"score {sc:.2f} dist {np.expm1(g('dist3d')):.2f} proj {g('proj_in_mask'):.2f} hull {g('hull_iou'):.2f} "
                  f"cos {g('cos_max'):.2f} fit {np.expm1(g('shape_fit')):.2f} size {g('size_diff'):.2f} "
                  f"vis {g('visible'):.2f} inview {g('inview'):.2f} fal {np.expm1(g('shape_fit_al')):.2f} taken_by_det {other}")
        else:
            C["right"] += 1
    return a


orig_labels = T.labels_for
T.labels_for, T.solve, T.pair_cues = spy_labels, spy_solve, spy_cues
T.run(ep, "rule", rule_thr=thr, rule_version=v, n_vert=nv)
print(name, f"v{v} thr {thr} n_vert {nv}:", dict(C))
