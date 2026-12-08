"""Timeline of tracks that hold more than one object under the new move rule (when each object enters, which event)."""
import sys
from collections import Counter, defaultdict
import numpy as np
import unified_sg.memory as M
from unified_sg.tracker import PRESENCE, EpisodeCache, run
from unified_sg.train_track import cache_path
name = sys.argv[1]
ep = EpisodeCache(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))
log = []
orig = M.Memory.update
def upd(self, n, det, fi, cam=None):
    jump = float(np.linalg.norm(det["centroid"] - n.centroid))
    big = jump > max(M.MOVE_M, M.MOVE_REL * float(np.linalg.norm(n.extent)))
    import unified_sg.vertex_model as vm
    f = vm.fit(det["dense"][:64], n.V, n.sp) if big else -1
    log.append((fi, n.tid, det["obj"], round(jump, 2), round(float(np.linalg.norm(n.extent)), 2), round(float(f), 2)))
    return orig(self, n, det, fi, cam)
M.Memory.update = upd
pred, mem, _ = run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=PRESENCE, same_place=True, n_vert=32)
print("pass boundary frame index:", [i for i in range(1, len(ep.frames)) if ep.frames[i] < ep.frames[i-1]] or "n/a",
      "n frames", len(ep.frames))
by_trk = defaultdict(Counter)
for t, o in zip(pred, ep.obj): by_trk[int(t)][int(o)] += 1
for t, c in by_trk.items():
    if len(c) < 2 or sorted(c.values())[-2] < 20: continue
    print(f"\ntrack {t}: {dict(c)}  events {[e for e in mem.events if e[1] == t or (len(e) > 3 and t in e)]}")
    prev = None
    for fi, tid, o, j, ext, f in log:
        if tid != t: continue
        if o != prev:
            print(f"  frame {fi}: obj {o} ({ep.cls[ep.obj == o][0]})  jump {j} extent {ext} fit {f}")
            prev = o
print("merge events:", [e for e in mem.events if e[2] == "merged"])
