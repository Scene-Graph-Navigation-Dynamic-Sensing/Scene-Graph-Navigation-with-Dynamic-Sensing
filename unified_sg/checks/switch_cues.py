"""Why each ID switch happened: at the switching detection, the cues between it and the track the object had before
(raw track ids, before end-of-run aliasing). Current defaults (vox512, DINO + SigLIP, presence, same-place merge,
relocation, move merging). Moved objects' switches are skipped (see switch_why.py).

Reason of each switch (first that applies):
  prev_gone        the previous track no longer exists (tentative track deleted, or merged away)
  prev_taken       the previous track was matched to another detection in this frame
  dup_won          the previous track was allowed (score >= 0.3) but another track scored higher: two tracks on one
                   object (then: why the same-place merge did not join them)
  gate             the previous track was not allowed at all: centroid >= 1 m away and shape fit >= 1 (not dormant)
  low_score        allowed but scored < 0.3; the weakest terms are listed (proj P, hull H, appearance A, fit f)
and the previous track's state (tentative / confirmed / dormant), share in view, frames since it was last matched.
python -m unified_sg.checks.switch_cues episode ...
"""
import json
import sys
from collections import Counter, defaultdict

import numpy as np

import unified_sg.memory as M
import unified_sg.tracker as T
from unified_sg import vertex_model as vm
from unified_sg.data.dynamic_scenes import DEFAULT_ROOT, Episode
from unified_sg.train_track import cache_path

STATE = {0: "tentative", 1: "confirmed", 2: "dormant"}


def same_place_gate(a, b, cfg=T.SAME_PLACE, distinct=()):
    """Which same-place merge check fails for nodes a, b (None = would merge)."""
    if frozenset((a.tid, b.tid)) in distinct:
        return "seen_apart"
    d = np.linalg.norm(a.centroid - b.centroid)
    if d > cfg["dist"]:
        return f"dist {d:.2f}"
    if d > cfg["rel_dist"] * max(np.linalg.norm(a.extent), np.linalg.norm(b.extent)):
        return f"rel_dist {d:.2f}"
    c = float(a.token @ b.token)
    if c < cfg["cos"]:
        return f"cos {c:.2f}"
    s = np.abs(np.log(np.maximum(a.extent, 0.01)) - np.log(np.maximum(b.extent, 0.01))).sum()
    if s > cfg["size"]:
        return f"size {s:.2f}"
    f = max(vm.fit(a.V, b.V, b.sp), vm.fit(b.V, a.V, a.sp))
    if f > cfg["fit"]:
        return f"fit {f:.2f}"
    return None


def main():
    allr, allsp = Counter(), Counter()
    for name in sys.argv[1:]:
        ep = T.EpisodeCache(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))
        events = ep.events if ep.events is not None else Episode(f"{DEFAULT_ROOT}/{name}").events
        moved = defaultdict(list)
        for e in events:
            if e["type"] in ("move", "carry"):
                for o in e["objects"]:
                    moved[int(o)].append(e["frame"])
        raw = np.full(len(ep.obj), -1)
        od = ep.det
        ep.det = lambda r: dict(od(r), row=int(r))
        ou, on = M.Memory.update, M.Memory.new

        def upd(self, n, d, fi, cam=None):
            raw[d["row"]] = n.tid
            return ou(self, n, d, fi, cam)

        def new(self, d, fi, cam=None):
            n = on(self, d, fi, cam)
            raw[d["row"]] = n.tid
            return n
        M.Memory.update, M.Memory.new = upd, new
        last = {}                      # obj -> (raw tid, cache frame)
        reasons, examples, spgate = Counter(), defaultdict(list), Counter()
        orig = T.pair_cues
        st = {}

        def spy(dets, nodes, fi, *a):
            E, nv = orig(dets, nodes, fi, *a)
            st.update(fi=fi, dets=dets, nodes=list(nodes), E=E, mem_nodes=None)
            return E, nv

        def hook(fi, mem):
            if st.get("fi") != fi:
                for d in [ep.det(r) for r in ep.rows[fi]]:
                    o = d["obj"]
                    last[o] = (raw[d["row"]], fi)
                return
            dets, nodes, E = st["dets"], st["nodes"], st["E"]
            tid_idx = {n.tid: j for j, n in enumerate(nodes)}
            S = np.exp(T.rule_scores(E, 0.3, 1)[:-1, :-1]) if len(nodes) else None
            taken = {raw[d["row"]]: d["obj"] for d in dets}
            for i, d in enumerate(dets):
                o, t = d["obj"], raw[d["row"]]
                if o in last and last[o][0] != t:
                    p, pf = last[o]
                    if any(ep.frames[pf] < f <= ep.frames[fi] for f in moved.get(o, [])):
                        pass
                    else:
                        rec = dict(obj=int(o), cls=str(ep.cls[d["row"]]), frame=int(ep.frames[fi]), gap=int(fi - pf),
                                   prev=int(p), now=int(t))
                        if p not in tid_idx:
                            r = "prev_gone"
                        else:
                            j = tid_idx[p]
                            g = lambda k: float(E[i, j, T.CI[k]])
                            n = nodes[j]
                            rec.update(state=STATE[n.state], inview=round(g("inview"), 2), P=round(g("proj_in_mask"), 2),
                                       H=round(g("hull_iou"), 2), A=round(0.5 * g("cos_max") + 0.5 * g("sig_max"), 2),
                                       f=round(float(np.expm1(g("shape_fit"))), 2),
                                       dist=round(float(np.expm1(g("dist3d"))), 2), score=round(float(S[i, j]), 2))
                            if t in tid_idx:
                                rec["now_score"] = round(float(S[i, tid_idx[t]]), 2)
                            if p in taken and taken[p] != o:
                                r = "prev_taken"
                            elif S[i, j] >= 0.3:
                                r = "dup_won"
                                if t in tid_idx:
                                    q = nodes[tid_idx[t]]
                                    gq = same_place_gate(n, q, distinct=mem.distinct) if q.state != 2 and n.state != 2 \
                                        else "one_dormant"
                                    rec["no_same_place_merge"] = gq
                                    spgate[(gq or "would_merge").split()[0]] += 1
                            elif n.state != 2 and rec["dist"] >= 1.0 and rec["f"] >= 1.0:
                                r = "gate"
                            else:
                                r = "low_score"
                                terms = dict(P=0.3 * rec["P"], H=0.1 * rec["H"], A=0.3 * rec["A"],
                                             f=0.3 * float(np.exp(-rec["f"])))
                                rec["missing"] = {k: round(m - terms[k], 2) for k, m in
                                                  dict(P=0.3, H=0.1, A=0.3, f=0.3).items()}
                        key = f"{r}/{rec.get('state', '-')}"
                        reasons[key] += 1
                        if len(examples[key]) < 3:
                            examples[key].append(rec)
                last[o] = (t, fi)

        T.pair_cues = spy
        pred, mem, _ = T.run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=T.PRESENCE, same_place=True,
                             merge=True, frame_hook=hook)
        T.pair_cues = orig
        M.Memory.update, M.Memory.new = ou, on
        print(f"\n### {name}: raw switches (not moved) {sum(reasons.values())}: {json.dumps(dict(reasons.most_common()))}")
        print("  dup_won, why no same-place merge: " + json.dumps(dict(spgate.most_common())))
        for k, ex in examples.items():
            for e in ex:
                print(f"  {k}: {json.dumps(e)}")
        allr.update(reasons); allsp.update(spgate)
        sys.stdout.flush()
    print(f"\n### all: {json.dumps(dict(allr.most_common()))}\n  same-place gates: {json.dumps(dict(allsp.most_common()))}")


if __name__ == "__main__":
    main()
