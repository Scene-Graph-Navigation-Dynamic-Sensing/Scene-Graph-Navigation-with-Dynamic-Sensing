#!/usr/bin/env python3
"""E1 of docs/research_plan_unrecognised_changes.md: score recognition-free change hypotheses on an Infinigen episode.

Reads <updated>_hypotheses.json (run_covis_update.py with --set hypotheses=true) and the episode's ground truth.
For every ground-truth change after the memory visit (as score_infinigen_update.py lists them):

  vanish caught   a "vanished" hypothesis within R of the object's old centre
  appear caught   an "appeared" hypothesis within R of its new centre (moves, carries, adds)
  caught          either (a remove can only be caught by a vanish, an add only by an appear)

R = max(--radius, half the object's largest extent). With --named_score (score_infinigen_update.py's JSON of
the same episode) each change is also marked "named": the plain covis update got it right (a remove removed, a move
moved or re-added at the new place), and "either": named or a hypothesis caught it (H2 of the plan). Each change is split by whether the memory graph holds the
object (matched as score_infinigen_update.py does). A vanished / appeared hypothesis near no change is false.
M1 coverage: of the countable ground-truth objects the memory graph does NOT hold, how many have an anonymous
object (any kind) within R: the share of unnamed things the clutter layer keeps at all.

    python evaluation/dynamic/score_hypotheses.py --episode <E> --memory lrs0_ep001_memory \\
        --updated lrs0_ep001_covishyp --memory_source <WORK>/raw/<ep>_memory --out <WORK>/<ep>_hyp.md
    python evaluation/dynamic/score_hypotheses.py --summary <WORK>/*_hyp.json --out <WORK>/hypotheses_summary.md
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import score_infinigen_update as S  # noqa: E402

MOVED_M = 0.10


def load_hypotheses(scene: str, shift_z: float) -> list[dict]:
    d = json.loads((REPO_ROOT / "outputs" / "scene_graphs" / f"{scene}_hypotheses.json").read_text())
    out = []
    for h in d["hypotheses"]:
        c = np.asarray(h["centroid"], float)
        c[2] += shift_z                                 # back to the episode's world, as score_infinigen_update
        out.append({**h, "c": c})
    return out


def near(hyps: list[dict], kinds: tuple, point, radius: float) -> list[dict]:
    if point is None:
        return []
    return [h for h in hyps if h["kind"] in kinds and np.linalg.norm(h["c"] - point) <= radius]


NAMED_OK = {"remove": ("right",), "group remove": ("right",), "move": ("right", "id lost"),
            "carry": ("right", "id lost")}


def named_outcomes(score_json: Path | None, method: str | None) -> dict:
    """gt id -> did the named (plain covis) update get this change right; {} without a score file."""
    if score_json is None or not score_json.exists():
        return {}
    d = json.loads(score_json.read_text())["methods"]
    rows = d.get(method) or next(iter(d.values()))
    out = {}
    for r in rows["rows"]:
        ok = r["outcome"] in NAMED_OK.get(r["change"], ())
        out[str(r["gt"])] = out.get(str(r["gt"]), False) or ok
    return out


def score_episode(ep: Path, memory: str, updated: str, memory_source: Path | None, radius: float,
                  min_share: float, named: dict | None = None) -> dict:
    timeline = json.loads((ep / "scene_graphs" / "timeline.json").read_text())
    mem_state = (max(json.loads((memory_source / "source.json").read_text())["states"]) if memory_source else 0)
    new_state = timeline["states"][-1]["state"]
    mem_end = next(s["end_frame"] for s in timeline["states"] if s["state"] == mem_state)
    events = [e for e in json.loads((ep / "events.json").read_text())["events"]
              if e["type"] != "light" and e["frame"] >= mem_end]
    align = json.loads((REPO_ROOT / "data" / "processed" / memory / "gravity_alignment.json").read_text())
    shift_z = -float(np.asarray(align["transform"])[2, 3])
    gt_mem, _ = S.load_state(ep, mem_state)
    gt_new, _ = S.load_state(ep, new_state)
    mem = S.graph_objects(memory, shift_z)
    held = {g for g in S.match(mem, gt_mem, min_share).values() if g}
    hyps = load_hypotheses(updated, shift_z)

    changed = {}
    for e in events:
        typ = "group remove" if e["type"] == "remove" and e.get("group") else e["type"]
        for oid in e["objects"]:
            changed[str(oid)] = typ
    rows, used = [], set()
    for gid, typ in changed.items():
        old, new = gt_mem.get(gid), gt_new.get(gid)
        size = max((old or new or {}).get("obb", {}).get("extent", [0.0]))
        R = max(radius, 0.5 * float(size))
        c_old = np.asarray(old["obb"]["center"], float) if old else None
        c_new = np.asarray(new["obb"]["center"], float) if new else None
        if c_old is not None and c_new is not None and np.linalg.norm(c_new - c_old) <= MOVED_M:
            c_new = None                                # did not really move (carry of a few cm): nothing appears
        old_any = sorted(near(hyps, ("anonymous", "vanished"), c_old, R), key=lambda h: np.linalg.norm(h["c"] - c_old))
        old_hyp = ({k: old_any[0].get(k) for k in ("id", "kind", "P", "label", "coverage", "size_m",
                                                    "frames_with_evidence")} if old_any else None)
        v = near(hyps, ("vanished",), c_old, R)
        a = near(hyps, ("appeared",), c_new, R)
        used.update(id(h) for h in v + a)
        rows.append({"gt": gid, "class": (old or new or {}).get("class", "?"), "change": typ, "in_memory": gid in held,
                     "size_m": round(float(size), 3), "vanish_caught": bool(v), "appear_caught": bool(a),
                     "caught": bool(v or a), "by": [h["id"] for h in v + a],
                     "named": named.get(gid) if named else None, "old_place_hyp": old_hyp,
                     "either": bool(v or a or (named or {}).get(gid))})
    # a hypothesis near any change's old or new place is not false, even if another change "used" it
    # (each place with the same radius as recall uses: the change's half size, at least `radius`)
    def place(n):
        return np.asarray(n["obb"]["center"], float), max(radius, 0.5 * max(n["obb"]["extent"]))

    def at(h, places):
        return any(np.linalg.norm(h["c"] - c) <= r for c, r in places)

    places = [place(n) for g in changed for n in (gt_mem.get(g), gt_new.get(g)) if n]
    false = [h for h in hyps if h["kind"] in ("vanished", "appeared") and not at(h, places)]
    # A memory recording spans several world states: an object moved or taken away while it was being recorded can
    # leave a stale copy in the memory map, which the new visit then rightly finds gone (or finds the object where the
    # memory never saw it). Such hypotheses are not false; they are reported apart and do not count toward recall.
    during = []
    if memory_source:
        src = json.loads((memory_source / "source.json").read_text())
        mem_start = min(src["frames"])
        d_events = [e for e in json.loads((ep / "events.json").read_text())["events"]
                    if e["type"] != "light" and mem_start < e["frame"] < mem_end]
        d_ids = {str(o) for e in d_events for o in e["objects"]}
        d_places = []
        for k in sorted(set(src["states"]) | {new_state}):
            gk = gt_mem if k == mem_state else (gt_new if k == new_state else S.load_state(ep, k)[0])
            d_places += [place(gk[g]) for g in d_ids if g in gk]
        during = [h for h in false if at(h, d_places)]
        false = [h for h in false if all(h is not d for d in during)]
    # M1 coverage: countable ground-truth objects the memory graph does not hold, with an anonymous object nearby
    unheld = [g for g, n in gt_mem.items() if n.get("kind") == "countable" and g not in held]
    covered = [g for g in unheld
               if near(hyps, ("anonymous", "vanished"), np.asarray(gt_mem[g]["obb"]["center"], float),
                       max(radius, 0.5 * max(gt_mem[g]["obb"]["extent"])))]
    return {"episode": ep.name, "memory": memory, "updated": updated, "radius_m": radius,
            "counts": {k: sum(h["kind"] == k for h in hyps) for k in ("anonymous", "vanished", "appeared")},
            "rows": rows, "false": [{"id": h["id"], "kind": h["kind"], "centroid": np.round(h["c"], 2).tolist(),
                                     "size_m": h["size_m"]} for h in false],
            "during_memory": [{"id": h["id"], "kind": h["kind"], "centroid": np.round(h["c"], 2).tolist(),
                               "size_m": h["size_m"]} for h in during],
            "m1_unheld_countable": len(unheld), "m1_covered": len(covered)}


def pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "0/0 (-)"


def table(results: list[dict]) -> list[str]:
    rows = [r for res in results for r in res["rows"]]
    has_named = any(r.get("named") is not None for r in rows)
    extra = " named covis right | named or hypotheses |" if has_named else ""
    lines = ["| changed objects | n | vanish caught | appear caught | hypotheses caught |" + extra,
             "|---|---:|---:|---:|---:|" + ("---:|---:|" if has_named else "")]
    for name, grp in (("not in memory", [r for r in rows if not r["in_memory"]]),
                      ("in memory", [r for r in rows if r["in_memory"]]), ("all", rows)):
        n = len(grp)
        lines.append(f"| {name} | {n} | {pct(sum(r['vanish_caught'] for r in grp), n)} | "
                     f"{pct(sum(r['appear_caught'] for r in grp), n)} | {pct(sum(r['caught'] for r in grp), n)} |"
                     + (f" {pct(sum(bool(r.get('named')) for r in grp), n)} | {pct(sum(r['either'] for r in grp), n)} |"
                        if has_named else ""))
    n_ep = len(results)
    n_false = sum(len(r["false"]) for r in results)
    hyps_ch = sum(r["counts"]["vanished"] + r["counts"]["appeared"] for r in results)
    gone = [r for r in rows if not r["in_memory"] and r["change"] in ("remove", "group remove", "move", "carry")]
    have = [r for r in gone if r.get("old_place_hyp")]
    labels = {}
    for r in have:
        lab = r["old_place_hyp"].get("label") or "?"
        labels[lab] = labels.get(lab, 0) + 1
    lines += ["", f"Vanish diagnosis, objects not in memory that left their place: {len(gone)}; an anonymous object at "
              f"the old place for {len(have)} (coverage); its decision: {labels or 'none'} (absent = caught)."]
    n_during = sum(len(r.get("during_memory", [])) for r in results)
    lines += ["", f"False hypotheses (vanished / appeared near no change): {n_false} over {n_ep} episode(s) "
              f"({n_false / max(n_ep, 1):.1f} per episode); of {hyps_ch} change hypotheses, precision "
              f"{pct(hyps_ch - n_false, hyps_ch)}. Of the rest, {n_during} sit at a change made while the memory "
              f"was being recorded (a stale copy in the memory map; not false, not counted in recall).",
              f"M1 coverage: countable objects not in memory with an anonymous object nearby: "
              f"{pct(sum(r['m1_covered'] for r in results), sum(r['m1_unheld_countable'] for r in results))}."]
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", type=Path)
    ap.add_argument("--memory")
    ap.add_argument("--updated")
    ap.add_argument("--memory_source", type=Path)
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--radius", type=float, default=0.3)
    ap.add_argument("--min_share", type=float, default=0.3)
    ap.add_argument("--named_score", type=Path, help="score_infinigen_update.py JSON of this episode")
    ap.add_argument("--named_method", help="its method key (default: <memory minus _memory>_covis)")
    ap.add_argument("--summary", nargs="+", type=Path, help="summarise these per-episode .json files instead")
    ap.add_argument("--out", type=Path, required=True, help=".md report (a .json is written next to it)")
    args = ap.parse_args()

    if args.summary:
        results = [json.loads(f.read_text()) for f in args.summary]
        by_size = defaultdict(list)
        for res in results:
            for r in res["rows"]:
                if not r["in_memory"]:
                    by_size["< 15 cm" if r["size_m"] < 0.15 else ("15-40 cm" if r["size_m"] < 0.4 else ">= 40 cm")].append(r)
        lines = [f"# Recognition-free change hypotheses over {len(results)} episodes", ""] + table(results)
        lines += ["", "Not in memory, by size:", "", "| size | n | caught |", "|---|---:|---:|"]
        lines += [f"| {k} | {len(v)} | {pct(sum(r['caught'] for r in v), len(v))} |" for k, v in sorted(by_size.items())]
        args.out.write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        return 0

    if not (args.episode and args.memory and args.updated):
        ap.error("--episode, --memory and --updated are needed (or --summary)")
    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text())
    from object_fusion._dovsg_import import ensure_dovsg_importable
    ensure_dovsg_importable(cfg["external"]["scene_graph_generation_root"])
    named = named_outcomes(args.named_score, args.named_method or args.memory.replace("_memory", "_covis"))
    res = score_episode(args.episode, args.memory, args.updated, args.memory_source, args.radius, args.min_share, named)
    lines = [f"# Change hypotheses on {res['episode']}: `{args.updated}` (memory `{args.memory}`)", "",
             f"Hypotheses: {res['counts']}. Radius {args.radius} m (or half the object's size).", ""] + table([res])
    lines += ["", "| GT object | change | in memory | size | vanish | appear | by | named covis right | at old place |",
              "|---|---|---|---:|---|---|---|---|---|"]
    lines += [f"| {r['class']}_{r['gt']} | {r['change']} | {'yes' if r['in_memory'] else 'no'} | {r['size_m']} | "
              f"{'yes' if r['vanish_caught'] else '-'} | {'yes' if r['appear_caught'] else '-'} | {', '.join(r['by']) or '-'} | "
              f"{'-' if r['named'] is None else ('yes' if r['named'] else 'no')} | "
              + (f"{r['old_place_hyp']['id']} {r['old_place_hyp']['label']} P {r['old_place_hyp']['P']} "
                 f"cov {r['old_place_hyp']['coverage']}" if r.get("old_place_hyp") else "-") + " |" for r in res["rows"]]
    if res.get("during_memory"):
        lines += ["", "At a change made during the memory recording: " + "; ".join(
            f"{f['id']} ({f['kind']}, {f['size_m']} m) at {f['centroid']}" for f in res["during_memory"])]
    if res["false"]:
        lines += ["", "False hypotheses: " + "; ".join(f"{f['id']} ({f['kind']}, {f['size_m']} m) at {f['centroid']}"
                                                      for f in res["false"])]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    args.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
