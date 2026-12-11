"""Cues of the detections at given frames against all nodes (rule tracker, new move rule): who won and why."""
import sys
import numpy as np
import unified_sg.tracker as T
from unified_sg.train_track import cache_path
name = sys.argv[1]; frames = [int(x) for x in sys.argv[2].split(",")]
ep = T.EpisodeCache(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))
orig = T.pair_cues
def spy(dets, nodes, fi, *a):
    E, nv = orig(dets, nodes, fi, *a)
    if fi in frames:
        S = np.exp(T.rule_scores(E, 0.3, 1))
        for i, d in enumerate(dets):
            o = d["obj"]; order = np.argsort(-S[i, :-1])[:3]
            print(f"frame {fi} det obj {o} ({ep.cls[ep.obj == o][0]}) extent {np.round(d['extent'], 2)} new-score {S[i, -1]:.2f}")
            for j in order:
                n = nodes[j]; g = lambda k: E[i, j, T.CI[k]]
                print(f"    node {n.tid} gt {n.gt} state {n.state} score {S[i, j]:.2f} cos {g('cos_max'):.2f} dist "
                      f"{np.expm1(g('dist3d')):.2f} fit {np.expm1(g('shape_fit')):.2f} size {g('size_diff'):.2f} "
                      f"proj {g('proj_in_mask'):.2f} ext {np.round(n.extent, 2)}")
    return E, nv
T.pair_cues = spy
T.run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=T.PRESENCE, same_place=True, n_vert=32)
