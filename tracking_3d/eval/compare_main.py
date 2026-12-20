"""tracking_3d vs the repository's own tracking, on the same detections.

Reads the repository tracking's per-detection ids (eval/main_baseline.py, <dir>/<variant>__<sequence>_pred.npz) and
ours (eval/benchmark.py --save_ids <dir>), and scores both (and BoT-SORT alone) with eval/metrics.evaluate twice:
  all     every detection (a detection the repository's fusion dropped counts as a track of its own)
  kept    only detections the fusion assigned to an object (its filters removed the rest): the same subset for both

  python -m tracking_3d.eval.compare_main --main outputs/tracking_3d/main --ours outputs/tracking_3d/ids \
      --main_variant def <sequences...>
"""
from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np


def main():
    from ..data.sources import file_name, open_episode
    from .main_baseline import load_cache, score
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--main", default="outputs/tracking_3d/main")
    ap.add_argument("--ours", default="outputs/tracking_3d/ids")
    ap.add_argument("--main_variant", default="def")
    a = ap.parse_args()
    tot = {}
    for name in a.episodes:
        C = load_cache(name)
        if C.events is None:
            C.events = open_episode(name).events
        f = name.replace(":", "_").replace("+", "_")[:60]
        try:
            M = np.load(f"{a.main}/{a.main_variant}__{f}_pred.npz")
        except FileNotFoundError:
            print(name, "no result of the repository's tracking"); continue
        ours = np.load(f"{a.ours}/{file_name(name)}.npy")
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
