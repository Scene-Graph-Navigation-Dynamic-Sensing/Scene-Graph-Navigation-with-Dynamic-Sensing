"""Why an episode got worse with the size-relative move test: old rule (jump > 0.5 m) vs new, per ground-truth object.
For each rule: objects split over several tracks, tracks holding several objects (wrong merges), and the move resets.
python -m unified_sg.checks.move_regress <episode> [K]
"""
import sys
from collections import Counter, defaultdict

import numpy as np

import unified_sg.memory as M
from unified_sg.data.dynamic_scenes import DEFAULT_ROOT, Episode
from unified_sg.metrics_track import evaluate
from unified_sg.tracker import PRESENCE, EpisodeCache, run
from unified_sg.train_track import cache_path

name = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else 32
ep = EpisodeCache(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))
events = ep.events if ep.events is not None else Episode(f"{DEFAULT_ROOT}/{name}").events
moved_gt = {int(o) for e in events if e["type"] in ("move", "carry") for o in e["objects"]}
print("events:", Counter(e["type"] for e in events), "moved objects:", sorted(moved_gt))
RULES = {"old": dict(MOVE_REL=0.0, MOVE_FIT=-1.0), "new_ema": dict(MOVE_REL=0.75, MOVE_FIT=1.5, MOVE_EXT="ema"), "new_model": dict(MOVE_REL=0.75, MOVE_FIT=1.5, MOVE_EXT="model")}
res = {}
for r, cfg in RULES.items():
    for k, v in cfg.items():
        setattr(M, k, v)
    resets = []
    orig = M.Memory.update

    def upd(self, n, det, fi, cam=None, _o=orig):
        jump = np.linalg.norm(det["centroid"] - n.centroid)
        if jump > max(M.MOVE_M, M.MOVE_REL * float(np.linalg.norm(n.extent))):
            resets.append((fi, n.tid, det["obj"], round(float(jump), 2)))
        return _o(self, n, det, fi, cam)
    M.Memory.update = upd
    pred, mem, _ = run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=PRESENCE, same_place=True, n_vert=K)
    M.Memory.update = orig
    ev = evaluate(ep, pred, mem, events)
    by_obj = defaultdict(Counter); by_trk = defaultdict(Counter)
    for t, o in zip(pred, ep.obj):
        by_obj[int(o)][int(t)] += 1; by_trk[int(t)][int(o)] += 1
    res[r] = (pred, by_obj, by_trk)
    print(f"\n== {r}: idf1 {ev['idf1']:.3f} switches {ev['id_switches']} tracks {ev['n_tracks']} "
          f"jump-candidates {len(resets)}  merges {sum(e[2] == 'merged' for e in mem.events)}")
for o in sorted(res["old"][1], key=lambda o: -sum(res["old"][1][o].values())):
    line = []
    for r in RULES:
        pred, by_obj, by_trk = res[r]
        c = by_obj[o]; n = sum(c.values()); t, top = c.most_common(1)[0]
        others = {oo: v for oo, v in by_trk[t].items() if oo != o}
        line.append(f"{r}: {len(c)} trk, main {top}/{n}, main trk shared {sum(others.values())} ({len(others)} obj)")
    cl = ep.cls[ep.obj == o][0]
    flag = " MOVED" if o in moved_gt else ""
    print(f"obj {o:4d} {str(cl)[:14]:14s}{flag:6s} | " + " | ".join(line))
