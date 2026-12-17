#!/usr/bin/env python3
"""H4, growth (docs/research_plan_unrecognised_changes.md): how the room the planner reads grows with the graph.

3RScan scene graphs (ground_3rscan.py's rooms) are merged into ever bigger graphs: 1, 2, 4, ... scans side by side
(ids prefixed by scan), and each is written as the full room JSON (names + relations, as the planner sends it), the
compact format with every object, and the compact prompt with the k most relevant objects. Its relevant set is a
fixed k ids, as the planner's top-k is: which ids does not change the size much. Fits tokens = a * objects^b per
format over repeated random merges; b < 1 is sublinear.

    python evaluation/grounding/prompt_growth.py --root <relations_3dssg_extras> --out growth.md
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import ground_3rscan as G  # noqa: E402
from task_planning import hypothesis_memory as HM  # noqa: E402


def merged_room(metas: list[dict]) -> dict:
    """Rooms of several scans in one dict; every id and every id inside relation text prefixed by its scan."""
    room = {}
    for k, meta in enumerate(metas):
        r, _ = G.scan_room(meta, with_relations=True)
        pre = f"s{k}_"

        def fix(e):
            e = {**e, "id": pre + e["id"]}
            if "also" in e:
                e["also"] = [" ".join(pre + w if w.isdigit() else w for w in a.split(" ")) for a in e["also"]]
            if "last_seen_on" in e:
                e["last_seen_on"] = pre + e["last_seen_on"]
            return e

        for rid, rec in r.items():
            key = "floor" if rid == G.ROOT else pre + rid
            tgt = room.setdefault(key, {"class": rec.get("class", "?"), "contains": []})
            tgt["contains"] += [fix(e) for e in rec.get("contains", [])]
    return room


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    metas = [json.loads(m.read_text()) for m in sorted(args.root.glob("*/meta.json"))]
    rng = random.Random(0)
    rows = []
    for n in args.sizes:
        for _ in range(args.repeats):
            room = merged_room(rng.sample(metas, min(n, len(metas))))
            ids = [e["id"] for v in room.values() for e in v.get("contains", [])]
            rows.append({"scans": n, "objects": len(ids), "receptacles": len(room),
                         "full": HM.token_estimate(json.dumps(room, indent=2)),
                         "compact_all": HM.token_estimate(HM.compact_prompt(room, None, max_objects=10 ** 6)),
                         "compact": HM.token_estimate(HM.compact_prompt(room, ids[:args.k], max_objects=args.k))})
    x = np.log([r["objects"] for r in rows])
    fits = {m: np.polyfit(x, np.log([r[m] for r in rows]), 1) for m in ("full", "compact_all", "compact")}
    lines = [f"# Prompt size against graph size ({len(metas)} 3RScan scans merged, {args.repeats} draws per size)", "",
             "| scans | objects (mean) | receptacles | full JSON tokens | compact, all | compact, top-k | top-k / full |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for n in args.sizes:
        g = [r for r in rows if r["scans"] == n]
        m = {k: np.mean([r[k] for r in g]) for k in ("objects", "receptacles", "full", "compact_all", "compact")}
        lines.append(f"| {n} | {m['objects']:.0f} | {m['receptacles']:.0f} | {m['full']:.0f} | {m['compact_all']:.0f} | "
                     f"{m['compact']:.0f} | {100 * m['compact'] / m['full']:.0f}% |")
    lines += ["", "Fit tokens = a * objects^b (b < 1: sublinear):", ""]
    lines += [f"- {m}: b = {f[0]:.2f}" for m, f in fits.items()]
    lines += ["", "The top-k prompt's objects stay at k; it still grows because RECEPTACLES lists every receptacle "
              "with its count (one line each)."]
    args.out.write_text("\n".join(lines) + "\n")
    args.out.with_suffix(".json").write_text(json.dumps(rows, indent=1))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
