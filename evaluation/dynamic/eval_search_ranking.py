#!/usr/bin/env python3
"""E2 (offline) of docs/research_plan_unrecognised_changes.md: does a hypothesis-aware search ranking reach a moved or
added object within fewer places than a ranking over named objects only?

For each Infinigen episode with a covis + hypotheses run (run_hypotheses_benchmark.sh), every ground-truth object
that is somewhere new after the memory visit (moved, carried, added) is a search target, asked for by its class.
Places are ranked with task_planning/hypothesis_memory.rank_candidates over the UPDATED graph:

  named      named objects of the target's class, then every non-structural object as a possible receptacle
             (uniform receptacle prior): what a planner that knows only recognised objects can do (B3-like)
  +hyp       the same plus the anonymous / appeared hypotheses, scored by P x size fit (no similarity, no LLM)
  +vanished  +hyp, and a named candidate at a place the new visit saw through (a vanished hypothesis) is searched
             last: its score is multiplied by that place's P (rank_candidates(vanished=...)), unless covis
             saw it this visit (present or moved: fresh_ids of <scene>_dynamism.json)

A place is a hit when it lies within max(R, half the target's size) of the target's new centre. Reported:
success within k places (k = 1, 3, 5, 10). (No mean rank: the lists differ in length, so a miss has no fair rank.)
No language model and no YOLOE text tower here: this isolates what the hypotheses add to the candidate set.

    python evaluation/dynamic/eval_search_ranking.py --bench <WORK> --episodes <dynamic_scenes> --tag covishyp \\
        --out <WORK>/search_ranking.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_hypotheses as SH  # noqa: E402
import score_infinigen_update as S  # noqa: E402
from task_planning import hypothesis_memory as HM  # noqa: E402

STRUCTURAL = {"wall", "floor", "ceiling", "window", "bay window", "curtain", "blind", "blinds", "door", "picture",
              "projector", "rug", "carpet"}
KS = (1, 3, 5, 10)


def first_hit(ranked: list[dict], centre: np.ndarray, R: float) -> int | None:
    for k, c in enumerate(ranked, 1):
        if np.linalg.norm(np.asarray(c["centroid"], float) - centre) <= R:
            return k
    return None


def episode_targets(ep: Path, memory_source: Path | None, mem_end_state: int | None = None) -> list[dict]:
    timeline = json.loads((ep / "scene_graphs" / "timeline.json").read_text())
    mem_state = max(json.loads((memory_source / "source.json").read_text())["states"]) if memory_source else 0
    new_state = timeline["states"][-1]["state"]
    mem_end = next(s["end_frame"] for s in timeline["states"] if s["state"] == mem_state)
    events = [e for e in json.loads((ep / "events.json").read_text())["events"]
              if e["type"] not in ("light", "remove") and e["frame"] >= mem_end]
    gt_mem, _ = S.load_state(ep, mem_state)
    gt_new, _ = S.load_state(ep, new_state)
    out = []
    for e in events:
        for oid in e["objects"]:
            n, o = gt_new.get(str(oid)), gt_mem.get(str(oid))
            if n is None:
                continue
            c = np.asarray(n["obb"]["center"], float)
            if o is not None and np.linalg.norm(c - np.asarray(o["obb"]["center"], float)) <= SH.MOVED_M:
                continue
            out.append({"gt": str(oid), "class": n["class"], "change": e["type"], "centre": c,
                        "size": float(max(n["obb"]["extent"]))})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, required=True, help="run_infinigen_benchmark.sh WORK dir")
    ap.add_argument("--episodes", type=Path, required=True, help="dynamic_scenes dir")
    ap.add_argument("--tag", default="covishyp")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--radius", type=float, default=0.3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text())
    from object_fusion._dovsg_import import ensure_dovsg_importable
    ensure_dovsg_importable(cfg["external"]["scene_graph_generation_root"])

    rows = []
    for ep in sorted(p for p in args.episodes.iterdir() if (p / "events.json").exists()):
        n = ep.name.replace("living_room_", "lr")
        upd = f"{n}_{args.tag}"
        if not (REPO_ROOT / "outputs" / "scene_graphs" / f"{upd}_hypotheses.json").exists():
            continue
        align = json.loads((REPO_ROOT / "data" / "processed" / f"{n}_memory" / "gravity_alignment.json").read_text())
        shift_z = -float(np.asarray(align["transform"])[2, 3])
        objs = S.graph_objects(upd, shift_z)
        named = {c: {"class": o["class"], "centroid": o["centroid"]} for c, o in objs.items()}
        rec_prior = {c: 0.3 for c, o in objs.items() if o["class"].lower() not in STRUCTURAL}
        raw = [{**h, "centroid": h["c"].tolist()} for h in SH.load_hypotheses(upd, shift_z)]
        hyps, gone = HM.as_nodes(raw), HM.vanished_places(raw)
        fresh = HM.fresh_ids(REPO_ROOT / "outputs" / "scene_graphs" / f"{upd}_dynamism.json")
        src = args.bench / "raw" / f"{ep.name}_memory"
        for t in episode_targets(ep, src if src.exists() else None):
            R = max(args.radius, 0.5 * t["size"])
            r_named = HM.rank_candidates(t["class"], named, {}, receptacle_prior=rec_prior)
            r_hyp = HM.rank_candidates(t["class"], named, hyps, receptacle_prior=rec_prior)
            r_van = HM.rank_candidates(t["class"], named, hyps, receptacle_prior=rec_prior, vanished=gone,
                                       fresh=fresh)
            rows.append({"episode": ep.name, **{k: t[k] for k in ("gt", "class", "change")}, "size_m": round(t["size"], 3),
                         "named_rank": first_hit(r_named, t["centre"], R), "hyp_rank": first_hit(r_hyp, t["centre"], R),
                         "van_rank": first_hit(r_van, t["centre"], R),
                         "demoted": [c["id"] for c in r_van if c.get("seen_gone")],
                         "named_len": len(r_named), "hyp_len": len(r_hyp),
                         "hyp_top": [c["id"] for c in r_hyp[:3]]})

    def succ(col, k):
        return sum(r[col] is not None and r[col] <= k for r in rows)

    lines = [f"# Search ranking with and without change hypotheses ({len(rows)} targets, "
             f"{len({r['episode'] for r in rows})} episodes)", "",
             "| ranking | " + " | ".join(f"found within {k}" for k in KS) + " |",
             "|---|" + "---:|" * len(KS)]
    for name, col in (("named objects only", "named_rank"), ("+ hypotheses", "hyp_rank"),
                      ("+ hypotheses + vanished", "van_rank")):
        lines.append(f"| {name} | " + " | ".join(SH.pct(succ(col, k), len(rows)) for k in KS) + " |")
    lines += ["", "| episode | target | change | size | named rank | +hyp rank | +vanished rank | demoted | +hyp top 3 |",
              "|---|---|---|---:|---:|---:|---:|---|---|"]
    lines += [f"| {r['episode']} | {r['class']}_{r['gt']} | {r['change']} | {r['size_m']} | {r['named_rank'] or '-'} | "
              f"{r['hyp_rank'] or '-'} | {r['van_rank'] or '-'} | {', '.join(r['demoted']) or '-'} | "
              f"{', '.join(r['hyp_top'])} |" for r in rows]
    args.out.write_text("\n".join(lines) + "\n")
    args.out.with_suffix(".json").write_text(json.dumps(rows, indent=1))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
