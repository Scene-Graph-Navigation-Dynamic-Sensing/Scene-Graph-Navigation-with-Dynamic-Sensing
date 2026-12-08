"""Where do ID switches come from, and are moved objects whose old place was seen again linked? Rule v1 tracker with
the current defaults (vox512, DINO + SigLIP, presence check, same-place merge, second-pass relocation, move merging).

Moved objects: pre-move track A; was A's old place seen again after the move (A expected visible at least once), did A
go dormant, was the new track merged into A, share of post-move detections on A.

Each ID switch (an object's detection on another track than its previous detection) is put in one class:
  moved           the object was moved/carried between the two detections
  back            to a track this object held before (flip-flop between two tracks of one object)
  other_obj       to a track mostly holding another object (two objects share an id)
  new_short       to a track first seen here that holds <= 5 detections (a short-lived duplicate)
  new_long        to a track first seen here that holds more (the object restarted as a new identity)
and by the gap (cache frames) since the object's previous detection: 1 (consecutive), 2-10, > 10 (re-seen later).
python -m unified_sg.checks.switch_why episode ...
"""
import json
import sys
from collections import Counter, defaultdict

import numpy as np

import unified_sg.tracker as T
from unified_sg.data.dynamic_scenes import DEFAULT_ROOT, Episode
from unified_sg.train_track import cache_path


def main():
    tot = Counter()
    for name in sys.argv[1:]:
        ep = T.EpisodeCache(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))
        events = ep.events if ep.events is not None else Episode(f"{DEFAULT_ROOT}/{name}").events
        moved = defaultdict(list)
        for e in events:
            if e["type"] in ("move", "carry"):
                for o in e["objects"]:
                    moved[int(o)].append(e["frame"])
        expect = defaultdict(list)                 # raw tid -> cache frames it was expected visible (not matched)
        orig = T.should_be_visible
        st = {"fi": 0}

        def spy(n, inview, visible):
            r = orig(n, inview, visible)
            if r:
                expect[n.tid].append(st["fi"])
            return r
        T.should_be_visible = spy
        pred, mem, _ = T.run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=T.PRESENCE, same_place=True,
                             merge=True, frame_hook=lambda fi, m: st.update(fi=fi + 1))
        T.should_be_visible = orig
        fo = ep.frames[ep.det_frame]
        raw_alias = {}                             # every raw tid -> final tid
        for t in range(mem.next_tid):
            raw_alias[t] = mem.resolve(t)
        merged_into = defaultdict(list)
        for t, f in raw_alias.items():
            if t != f:
                merged_into[f].append(t)
        dorm = defaultdict(list)
        for f, tid, ev in mem.events:
            if ev == "dormant":
                dorm[tid].append(int(ep.frames[f]))
        print(f"\n### {name}")
        for o, fes in sorted(moved.items()):
            fe = min(fes)
            m = ep.obj == o
            before, after = pred[m & (fo < fe)], pred[m & (fo >= fe)]
            if not len(before) or not len(after):
                continue
            A = Counter(before).most_common(1)[0][0]
            raws = [A] + merged_into[A]
            seen_again = sorted({int(ep.frames[f]) for t in raws for f in expect[t] if ep.frames[f] >= fe})
            kept = float((after == A).mean())
            print(json.dumps(dict(obj=o, cls=str(ep.cls[m][0]), move=fe, A=int(A), old_place_seen_again=len(seen_again) > 0,
                                  first_seen_again=seen_again[0] if seen_again else None,
                                  A_dormant=[d for t in raws for d in dorm[t] if d >= fe][:2],
                                  merged_tracks=merged_into[A], kept=round(kept, 2),
                                  after_tracks=dict(Counter(after.tolist()).most_common(3)))), flush=True)
        # switches
        order = np.argsort(ep.det_frame, kind="stable")
        major = {}
        for t in np.unique(pred):
            major[t] = Counter(ep.obj[pred == t]).most_common(1)[0][0]
        size = Counter(pred.tolist())
        first = {}
        for r in order:
            first.setdefault(pred[r], r)
        last, held = {}, defaultdict(set)
        sw = Counter()
        for r in order:
            o, t, fi = ep.obj[r], pred[r], ep.det_frame[r]
            if o in last and last[o][0] != t:
                pf = last[o][1]
                gap = fi - pf
                g = "1" if gap <= 1 else "2-10" if gap <= 10 else ">10"
                if any(ep.frames[pf] < f <= ep.frames[fi] for f in moved.get(int(o), [])):
                    c = "moved"
                elif t in held[o]:
                    c = "back"
                elif major[t] != o:
                    c = "other_obj"
                elif first[t] == r:
                    c = "new_short" if size[t] <= 5 else "new_long"
                else:
                    c = "other"
                sw[(c, g)] += 1
            last[o] = (t, fi)
            held[o].add(t)
        n_sw = sum(sw.values())
        by_c = Counter()
        for (c, g), v in sw.items():
            by_c[c] += v
        print(f"switches {n_sw}: " + json.dumps({c: v for c, v in by_c.most_common()}) + "  by gap: "
              + json.dumps({f"{c}/{g}": v for (c, g), v in sorted(sw.items())}), flush=True)
        tot.update(sw)
    by_c = Counter()
    for (c, g), v in tot.items():
        by_c[c] += v
    print(f"\n### all: {sum(tot.values())} switches: " + json.dumps(dict(by_c.most_common())) + "  by gap: "
          + json.dumps({f"{c}/{g}": v for (c, g), v in sorted(tot.items())}))


if __name__ == "__main__":
    main()
