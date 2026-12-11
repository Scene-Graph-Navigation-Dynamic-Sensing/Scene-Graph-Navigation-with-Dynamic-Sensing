"""Ours vs the main branch on the same detections.

Reads main's per-detection ids (checks/main_baseline.py, <variant>__<episode>_pred.npz) and ours (fix_sweep.py with
SAVE_PRED=<dir>), and scores both with metrics_track.evaluate twice:
  all     every detection (a detection main's fusion dropped counts as a track of its own)
  kept    only detections main assigned to a fused object (main's filters removed the rest): the same subset for both

  python -m unified_sg.checks.compare_main --main outputs/unified_sg/m2/main_base --ours outputs/unified_sg/m2/preds \
      --variant default --main_variant def <episodes...>
"""
from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np


def main():
    from unified_sg.checks.main_baseline import load_cache, score
    from unified_sg.data.sources import file_name
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--main", default="outputs/unified_sg/m2/main_base")
    ap.add_argument("--ours", default="outputs/unified_sg/m2/preds")
    ap.add_argument("--variant", default="default")
    ap.add_argument("--main_variant", default="def")
    a = ap.parse_args()
    tot = {}
    for name in a.episodes:
        C = load_cache(name)
        if C.events is None:
            from unified_sg.data.dynamic_scenes import DEFAULT_ROOT, Episode
            C.events = Episode(f"{DEFAULT_ROOT}/{name}").events
        f = name.replace(":", "_").replace("+", "_")[:60]
        try:
            M = np.load(f"{a.main}/{a.main_variant}__{f}_pred.npz")
        except FileNotFoundError:
            print(name, "no main result"); continue
        ours = np.load(f"{a.ours}/{file_name(name)}__{a.variant}.npy")
        keep = M["assigned"]
        sub = SimpleNamespace(obj=C.obj[keep], det_frame=C.det_frame[keep], frames=C.frames, events=C.events)
        line = [f"{name[:30]:30s} kept {keep.mean():.2f}"]
        for tag, cache, sel in [("all", C, slice(None)), ("kept", sub, keep)]:
            for who, p in [("ours", ours), ("main", M["pred"]), ("botsort", M["bot"])]:
                r = score(cache, p[sel])
                tot.setdefault((tag, who), []).append(r)
                line.append(f"{tag}/{who} {r['idf1']:.3f}/{r['id_switches']}")
        print("  ".join(line), flush=True)
    for (tag, who), rs in tot.items():
        mk = [r["moved_kept"] for r in rs if r["moved_kept"] is not None]
        print(f"{tag:5s} {who:8s} n={len(rs)} mean IDF1 {np.mean([r['idf1'] for r in rs]):.4f}  "
              f"switches {sum(r['id_switches'] for r in rs)}  moved_kept {np.mean(mk) if mk else float('nan'):.3f}")


if __name__ == "__main__":
    main()
