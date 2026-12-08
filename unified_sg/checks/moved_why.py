"""Why do moved objects lose their identity? Rule v1 tracker (presence check, same-place merge, current shape). Per moved
object: its pre-move track A; at the object's first detection after the move: A's state (active / dormant), A's
share in view, and A's cues against that detection (DINO cos, SigLIP cos, aligned fit, size); when (if ever) A went
dormant; which track took the post-move detections.
python -m unified_sg.checks.moved_why episode ...
"""
import json
import sys
from collections import Counter

import numpy as np

import unified_sg.tracker as T
from unified_sg.data.dynamic_scenes import DEFAULT_ROOT, Episode
from unified_sg.train_track import cache_path


def main():
    for name in sys.argv[1:]:
        ep = T.EpisodeCache(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))
        events = ep.events if ep.events is not None else Episode(f"{DEFAULT_ROOT}/{name}").events
        move_at = {}
        for e in events:
            if e["type"] in ("move", "carry"):
                for o in e["objects"]:
                    move_at.setdefault(int(o), (e["frame"], e["type"]))
        frame_of = ep.frames[ep.det_frame]
        # pre-move track of each moved object = most common raw track before the move; need raw (pre-alias) tracks
        info = {}
        orig = T.pair_cues

        def spy(dets, nodes, fi, *a):
            E, nv = orig(dets, nodes, fi, *a)
            for i, d in enumerate(dets):
                o = d["obj"]
                if o in move_at and ep.frames[fi] >= move_at[o][0] and o not in info:
                    pre = [j for j, n in enumerate(nodes) if n.gt_votes.get(o, 0) > 0
                           and n.born < np.searchsorted(ep.frames, move_at[o][0])]
                    if not pre:
                        info[o] = dict(frame=int(ep.frames[fi]), pre_node=None)
                        continue
                    j = max(pre, key=lambda j: nodes[j].gt_votes[o])
                    n = nodes[j]; g = lambda k: float(E[i, j, T.CI[k]])
                    sig = None
                    if ep.sig is not None and getattr(n, "sbank", None):
                        sig = float((np.stack(n.sbank) @ d["sig"]).max())
                    info[o] = dict(frame=int(ep.frames[fi]), A=n.tid, A_state=int(n.state), A_r=round(n.r, 2),
                                   A_inview=round(float(nv[j, 0]), 2), dino=round(g("cos_max"), 2),
                                   sig=None if sig is None else round(sig, 2),
                                   fal=round(float(np.expm1(g("shape_fit_al"))), 2), size=round(g("size_diff"), 2),
                                   dist=round(float(np.expm1(g("dist3d"))), 2), px=int(d["n_px"]))
            return E, nv
        T.pair_cues = spy
        pred, mem, _ = T.run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=T.PRESENCE, same_place=True)
        T.pred_cache = pred
        T.pair_cues = orig
        dorm = {}
        for f, tid, ev in mem.events:
            if ev == "dormant":
                dorm.setdefault(tid, []).append(int(ep.frames[f]))
        print(f"\n### {name}: {len(move_at)} moved objects")
        for o, (fe, typ) in sorted(move_at.items(), key=lambda x: x[1][0]):
            m = ep.obj == o
            before, after = pred[m & (frame_of < fe)], pred[m & (frame_of >= fe)]
            if not len(before) or not len(after):
                continue
            tid = Counter(before).most_common(1)[0][0]
            r = info.get(o, {})
            A = r.get("A")
            r.update(cls=str(ep.cls[m][0]), type=typ, move=fe, n_before=len(before), n_after=len(after),
                     kept=round(float((after == tid).mean()), 2), after_tracks=dict(Counter(after.tolist()).most_common(3)),
                     A_dormant_at=dorm.get(A, [])[:3] if A is not None else None)
            print(o, json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
