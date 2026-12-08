"""List the track merges a rule v1 + merge run makes (right / wrong by ground truth), and for each moved object whether
its original node ever went dormant. python -m unified_sg.checks.merge_diag <episode>"""
import sys

import numpy as np

import unified_sg.tracker as T
from unified_sg import vertex_model as vm
from unified_sg.data.dynamic_scenes import DEFAULT_ROOT, Episode

name = sys.argv[1]
ep = T.EpisodeCache(f"outputs/unified_sg/cache/{name}_dinov3-vits16plus_672_s3.npz")
events = Episode(f"{DEFAULT_ROOT}/{name}").events
moved = {int(o): e["frame"] for e in events if e["type"] in ("move", "carry") for o in e["objects"]}
orig = T.Memory.merge
log = []


def spy(self, a, b, fi):
    cos = float((np.stack(a.bank) @ np.stack(b.bank).T).max())
    fal = vm.align(b.V, a.V, a.sp)[0]
    size = float(np.abs(np.log(np.maximum(a.extent, .01)) - np.log(np.maximum(b.extent, .01))).sum())
    log.append((ep.frames[fi], a.gt, b.gt, a.state, cos, fal, size, ep.cls[np.nonzero(ep.obj == a.gt)[0][0]] if a.gt >= 0 else "?"))
    orig(self, a, b, fi)


T.Memory.merge = spy
pred, mem, _ = T.run(ep, "rule", rule_thr=0.3, rule_version=1, merge=True)
right = sum(1 for l in log if l[1] == l[2])
print(f"{len(log)} merges, {right} right")
for l in log:
    print(f"  frame {l[0]} {'RIGHT' if l[1] == l[2] else 'wrong'} a {l[1]} ({l[7]}) b {l[2]} a_state {l[3]} cos {l[4]:.2f} fal {l[5]:.2f} size {l[6]:.2f}"
          + ("  <- moved object" if l[1] in moved or l[2] in moved else ""))
dorm = {}
for f, tid, ev in mem.events:
    if ev == "dormant":
        dorm.setdefault(tid, ep.frames[f])
for o, fe in moved.items():
    tids = [n.tid for n in mem.nodes if n.gt == o]
    print(f"moved obj {o} at {fe}: nodes {tids}, dormant events of its nodes {[(t, dorm.get(t)) for t in tids]}")
