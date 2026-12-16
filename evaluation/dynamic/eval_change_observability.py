#!/usr/bin/env python3
"""E0 of docs/research_plan_unrecognised_changes.md: could depth have seen the changes the detector never recognised?

For every ground-truth change scored by score_infinigen_update.py (the changes after the memory visit, with
whether the memory graph holds the object), this decides from the episode's ground truth alone, with no
pipeline in the loop:

  seen before     the object covers >= MIN_PIXELS of the instance mask in >= MIN_FRAMES frames of the memory
                  slice (the episode's own "identified" rule), so the memory's depth holds its geometry
  old place seen  in the new slice the old centroid projects into the image within MAX_RANGE_M and the depth
                  there reaches it (nothing in front), in >= MIN_FRAMES frames: a vanish is observable
  new place seen  (moves, carries, adds) the object covers >= MIN_PIXELS in >= MIN_FRAMES frames of the new
                  slice: an appearance is observable
  observable      seen before and (old place seen or new place seen); for adds: new place seen

This is an upper bound: ground-truth depth, no noise. Hypothesis H1 of the plan: >= 50 % of the changed objects
that are NOT in memory are observable (go), < 30 % (no-go).

    python evaluation/dynamic/eval_change_observability.py \\
        --bench /mnt/ravindu/rvk_HDD/Ravindu/infinigen_benchmark \\
        --episodes /mnt/ravindu/rvk_HDD/Ravindu/dynamic_scenes --out results/change_observability
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

MIN_PIXELS = 400
MIN_FRAMES = 3
MAX_RANGE_M = 4.0
DEPTH_SLACK_M = 0.15
SIZE_BINS = ((0.0, 0.15, "< 15 cm"), (0.15, 0.40, "15-40 cm"), (0.40, 99.0, ">= 40 cm"))


def episode_slices(ep: Path) -> dict:
    """As scripts/prepare_infinigen_episode.py: memory = the first pass, new = after the last change."""
    path = json.loads((ep / "camera_path.json").read_text())
    passes = [f.get("pass", 0) for f in path["frames"]]
    first_pass_end = next((i for i, p in enumerate(passes) if p != passes[0]), len(passes))
    events = json.loads((ep / "events.json").read_text())["events"]
    moves = [e["frame"] for e in events if e["type"] != "light"]
    return {"memory": (0, first_pass_end), "new": ((max(moves) + 1) if moves else first_pass_end, len(passes))}


def state_nodes(ep: Path, k: int) -> dict[str, dict]:
    d = json.loads((ep / "scene_graphs" / f"state_{k:02d}.json").read_text())
    return {str(n["id"]): n for n in d["nodes"]}


def pixel_counts(ep: Path, frames: list[int], ids: set[int]) -> dict[int, dict[int, int]]:
    out = {}
    for f in frames:
        inst = cv2.imread(str(ep / "instance" / f"{f:06d}.png"), cv2.IMREAD_UNCHANGED)
        u, n = np.unique(inst, return_counts=True)
        out[f] = {int(i): int(c) for i, c in zip(u, n) if int(i) in ids}
    return out


def sees_place(ep: Path, frame: int, point: np.ndarray, K: dict, cache: dict) -> bool:
    """The camera at `frame` looks at `point` (world, metres) with nothing in front of it."""
    if frame not in cache:
        cache[frame] = (np.linalg.inv(np.loadtxt(ep / "poses" / f"{frame:06d}.txt")),
                        np.load(ep / "depth" / f"{frame:06d}.npy"))
    w2c, depth = cache[frame]
    p = w2c @ np.append(point, 1.0)
    z = p[2]
    if not 0.3 < z <= MAX_RANGE_M:
        return False
    u, v = K["fx"] * p[0] / z + K["cx"], K["fy"] * p[1] / z + K["cy"]
    h, w = depth.shape[:2]
    if not (0 <= u < w and 0 <= v < h):
        return False
    d = float(depth[int(v), int(u)])
    return d == 0 or d >= z - DEPTH_SLACK_M


def size_bin(extent) -> str:
    s = float(max(extent)) if extent else 0.0
    return next(name for lo, hi, name in SIZE_BINS if lo <= s < hi)


def analyse(ep: Path, bench: dict, stride: int) -> list[dict]:
    K = yaml.safe_load((ep / "camera.yaml").read_text())
    sl = episode_slices(ep)
    mem_frames = list(range(sl["memory"][0], sl["memory"][1], stride))
    new_frames = list(range(sl["new"][0], sl["new"][1], stride))
    before, after = state_nodes(ep, bench["memory_state"]), state_nodes(ep, bench["new_state"])
    rows = next(iter(bench["methods"].values()))["rows"]            # the change rows are the same for every method
    ids = {int(r["gt"]) for r in rows}
    px_mem, px_new = pixel_counts(ep, mem_frames, ids), pixel_counts(ep, new_frames, ids)
    cache: dict = {}
    out = []
    for r in rows:
        oid, gid = int(r["gt"]), r["gt"]
        old, new = before.get(gid), after.get(gid)
        n_seen_before = int(sum(px_mem[f].get(oid, 0) >= MIN_PIXELS for f in mem_frames))
        n_new_place = int(sum(px_new[f].get(oid, 0) >= MIN_PIXELS for f in new_frames)) if new is not None else 0
        n_old_place = 0
        if old is not None and "centroid" in old:
            c = np.asarray(old["centroid"], float)
            n_old_place = int(sum(sees_place(ep, f, c, K, cache) for f in new_frames))
        seen_before = n_seen_before >= MIN_FRAMES
        old_seen, new_seen = n_old_place >= MIN_FRAMES, n_new_place >= MIN_FRAMES
        if old is None:                       # added after the memory visit: only its new place can show it
            observable = new_seen
        else:
            observable = seen_before and (old_seen or new_seen)
        node = old or new or {}
        out.append({
            "episode": ep.name, "gt": gid, "class": node.get("class", "?"), "change": r["change"],
            "in_memory": r["memory"] != "not in memory", "memory_object": r["memory"],
            "outcome_covis": r["outcome"], "size": size_bin((node.get("obb") or {}).get("extent")),
            "extent_m": [round(float(x), 3) for x in (node.get("obb") or {}).get("extent", [])],
            "frames_seen_before": n_seen_before, "frames_old_place_seen": n_old_place,
            "frames_new_place_seen": n_new_place,
            "seen_before": seen_before, "old_place_seen": old_seen, "new_place_seen": new_seen,
            "observable": bool(observable),
        })
    return out


def pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "0/0 (-)"


def report(cases: list[dict]) -> str:
    lines = ["# E0: could depth see the changes? (ground-truth depth, upper bound)", "",
             f"{len(cases)} changed objects over {len({c['episode'] for c in cases})} episodes. "
             f"Seen = >= {MIN_PIXELS} px in >= {MIN_FRAMES} frames; place seen = centroid in view within "
             f"{MAX_RANGE_M} m with nothing in front, >= {MIN_FRAMES} frames.", ""]
    nim = [c for c in cases if not c["in_memory"]]
    im = [c for c in cases if c["in_memory"]]
    obs_nim = sum(c["observable"] for c in nim)
    share = obs_nim / len(nim) if nim else 0.0
    verdict = "GO (>= 50 %)" if share >= 0.5 else ("NO-GO (< 30 %)" if share < 0.3 else "GREY ZONE (30-50 %)")
    lines += [f"**H1: observable among changed objects NOT in memory: {pct(obs_nim, len(nim))} -> {verdict}**", "",
              "| group | n | seen before | old place seen after | new place seen after | observable |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, grp in (("not in memory", nim), ("in memory", im), ("all", cases)):
        n = len(grp)
        lines.append(f"| {name} | {n} | {pct(sum(c['seen_before'] for c in grp), n)} | "
                     f"{pct(sum(c['old_place_seen'] for c in grp), n)} | {pct(sum(c['new_place_seen'] for c in grp), n)} | "
                     f"{pct(sum(c['observable'] for c in grp), n)} |")
    lines += ["", "Not in memory, by size and by change:", "", "| split | value | n | observable |", "|---|---|---:|---:|"]
    for key in ("size", "change"):
        groups = defaultdict(list)
        for c in nim:
            groups[c[key]].append(c)
        for v, grp in sorted(groups.items()):
            lines.append(f"| {key} | {v} | {len(grp)} | {pct(sum(c['observable'] for c in grp), len(grp))} |")
    lines += ["", "Every changed object (not in memory first). Frame counts are on the episode stride.", "",
              "| episode | object | change | size | frames seen before | old place seen | new place seen | observable |",
              "|---|---|---|---|---:|---:|---:|---|"]
    for c in sorted(cases, key=lambda c: (c["in_memory"], c["episode"], c["gt"])):
        lines.append(f"| {c['episode']} | {c['class']}_{c['gt']}{'' if not c['in_memory'] else ' (in memory)'} | "
                     f"{c['change']} | {c['size']} | {c['frames_seen_before']} | {c['frames_old_place_seen']} | "
                     f"{c['frames_new_place_seen']} | {'yes' if c['observable'] else 'no'} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, required=True, help="folder of score_infinigen_update.py <episode>.json")
    ap.add_argument("--episodes", type=Path, required=True, help="folder of the rendered episodes")
    ap.add_argument("--stride", type=int, default=2, help="every n-th frame, as the pipeline runs (default 2)")
    ap.add_argument("--out", type=Path, required=True, help="output folder (cases.json, report.md)")
    args = ap.parse_args()

    cases = []
    for f in sorted(args.bench.glob("*.json")):
        if f.stem.endswith("_search"):
            continue
        bench = json.loads(f.read_text())
        if not isinstance(bench, dict) or "methods" not in bench:   # other reports in the folder (hypotheses, E2)
            continue
        ep = args.episodes / bench["episode"]
        if not (ep / "events.json").exists():
            print(f"skip {f.name}: no episode at {ep}", file=sys.stderr)
            continue
        cases += analyse(ep, bench, args.stride)
        print(f"{bench['episode']}: {len(cases)} cases so far", file=sys.stderr)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cases.json").write_text(json.dumps(cases, indent=1))
    text = report(cases)
    (args.out / "report.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
