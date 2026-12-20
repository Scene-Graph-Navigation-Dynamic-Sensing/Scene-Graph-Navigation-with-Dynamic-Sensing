"""Run the tracker on cached sequences (in parallel) and report the identity metrics.

  python -m tracking_3d.eval.benchmark living_room_s0_ep005 replica:office_4 ... [--workers 6] [--out result.json]
      [--save_ids dir]            per-detection ids, <dir>/<sequence>.npy (for eval/compare_main.py)
      [--check_ids dir]           compare with ids saved earlier (<dir>/<sequence>__<variant>.npy or <sequence>.npy)

The 8 evaluation sequences (README.md):
  house_s7003_v2_ep000 house_s7003_ep000 living_room_s0_ep004 living_room_s0_ep005 replica:office_4 replica:room_2
  3rscan:095821f7-e2c2-2de1-9568-b9ce59920e29+095821f9-e2c2-2de1-9707-8f735cd1c148
  3rscan:095821f7-e2c2-2de1-9568-b9ce59920e29+095821fb-e2c2-2de1-94df-20f2cb423bcb
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

EIGHT = ["house_s7003_v2_ep000", "house_s7003_ep000", "living_room_s0_ep004", "living_room_s0_ep005",
         "replica:office_4", "replica:room_2",
         "3rscan:095821f7-e2c2-2de1-9568-b9ce59920e29+095821f9-e2c2-2de1-9707-8f735cd1c148",
         "3rscan:095821f7-e2c2-2de1-9568-b9ce59920e29+095821fb-e2c2-2de1-94df-20f2cb423bcb"]
CACHE_DIR = os.environ.get("TRACKING_3D_CACHE", "outputs/unified_sg/cache")


def run_one(args) -> tuple[str, dict, np.ndarray]:
    name, device = args
    from ..config import TrackerConfig
    from ..data.cache import CachedSequence, find
    from ..data.sources import open_episode
    from ..tracker import track_sequence
    from .metrics import decisions, evaluate
    t0 = time.perf_counter()
    seq = CachedSequence(find(CACHE_DIR, name))
    pred, trk = track_sequence(iter(seq), TrackerConfig(device=device), len(seq.gt_id))
    events = seq.events if seq.events is not None else open_episode(name).events
    r = evaluate(seq.gt_id, seq.det_frame, seq.frames, pred, trk.mem.nodes, trk.mem.events, events)
    r.update(decisions(seq.gt_id, seq.det_frame, pred, trk.mem.events))
    r["merges"] = sum(e == "merged" for _, _, e in trk.mem.events)
    r["seconds"] = round(time.perf_counter() - t0, 1)
    return name, r, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", nargs="*", default=EIGHT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out")
    ap.add_argument("--save_ids")
    ap.add_argument("--check_ids")
    ap.add_argument("--check_variant", default="default")
    a = ap.parse_args()
    from ..data.sources import file_name
    with ProcessPoolExecutor(min(a.workers, len(a.episodes)), mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(run_one, [(e, a.device) for e in a.episodes]))
    table = {}
    for name, r, pred in res:
        table[name] = r
        line = (f"{name[:40]:40s} IDF1 {r['idf1']:.4f}  switches {r['id_switches']:4d}  tracks {r['n_tracks']:4d}/"
                f"{r['n_objects']:4d}  moved_kept {r['moved_kept'] if r['moved_kept'] is None else round(r['moved_kept'], 3)}"
                f"  {r['seconds']}s")
        if a.save_ids:
            os.makedirs(a.save_ids, exist_ok=True)
            np.save(f"{a.save_ids}/{file_name(name)}.npy", pred)
        if a.check_ids:
            f = next((p for p in (f"{a.check_ids}/{file_name(name)}__{a.check_variant}.npy",
                                  f"{a.check_ids}/{file_name(name)}.npy") if os.path.exists(p)), None)
            if f:
                ref = np.load(f)
                line += f"  same ids as {os.path.basename(f)}: {int((ref == pred).sum())}/{len(pred)}"
        print(line, flush=True)
    mk = [r["moved_kept"] for r in table.values() if r["moved_kept"] is not None]
    print(f"mean IDF1 {np.mean([r['idf1'] for r in table.values()]):.4f}  switches "
          f"{sum(r['id_switches'] for r in table.values())}  moved_kept {np.mean(mk) if mk else float('nan'):.3f}")
    if a.out:
        json.dump(table, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
