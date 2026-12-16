#!/usr/bin/env python3
"""H4 of docs/research_plan_unrecognised_changes.md, size half: tokens of the planner's room description, the indented
room JSON the planner sends today against hypothesis_memory.compact_prompt (all objects, and the k most relevant),
each with and without the change hypotheses. ~4 characters per token. (Grounding accuracy needs the LLM: not here.)

    python evaluation/dynamic/eval_prompt_size.py --scenes lrs0_ep001_covishyp ... --out <WORK>/prompt_size.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from task_planning import hypothesis_memory as HM  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", nargs="+", required=True, help="scene graph names in outputs/scene_graphs")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--k", type=int, default=10, help="relevant objects in the short compact prompt")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text())
    from object_fusion._dovsg_import import ensure_dovsg_importable
    ensure_dovsg_importable(cfg["external"]["scene_graph_generation_root"])
    from scene_graph.storage.serializer import load_scene_graph
    from task_planning.scene_memory import build_room_json

    lines = ["# Room description size (tokens, ~4 characters each)", "",
             f"| scene | objects | hypotheses (as nodes) | room JSON | + all hypotheses | compact | compact + all hypotheses "
             f"| room JSON + appeared only (planner default) | compact, {args.k} relevant + changes |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    rows = []
    for name in args.scenes:
        path = REPO_ROOT / "outputs" / "scene_graphs" / f"{name}.pkl"
        sg = load_scene_graph(path)["scene_graph"]
        room = build_room_json(sg)
        hyps = HM.load_hypotheses(path)
        nodes = HM.as_nodes(hyps)                    # every anonymous and appeared thing: the upper bound
        app = HM.as_nodes([h for h in hyps if h["kind"] == "appeared"])  # what planner.plan(hypotheses=True) adds
        room_h = HM.add_to_room_json(room, nodes, sg.root.node_id)
        changes = [h for h in hyps if h["kind"] in ("vanished", "appeared")]
        ids = [e["id"] for v in room.values() for e in v.get("contains", [])]
        r = {"scene": name, "objects": len(ids), "hyp_nodes": len(nodes),
             "json": HM.token_estimate(json.dumps(room, indent=2)),
             "json_h": HM.token_estimate(json.dumps(room_h, indent=2)),
             "compact": HM.token_estimate(HM.compact_prompt(room, None, [], max_objects=10 ** 6)),
             "compact_h": HM.token_estimate(HM.compact_prompt(room_h, None, [], max_objects=10 ** 6)),
             "json_app": HM.token_estimate(json.dumps(HM.add_to_room_json(room, app, sg.root.node_id), indent=2)),
             # the k relevant would come from get_yoloe_similarity; any k ids give the size
             "compact_k": HM.token_estimate(HM.compact_prompt(room, ids[:args.k], changes))}
        rows.append(r)
        lines.append(f"| {name} | {r['objects']} | {r['hyp_nodes']} | {r['json']} | {r['json_h']} | {r['compact']} | "
                     f"{r['compact_h']} | {r['json_app']} | {r['compact_k']} |")
    args.out.write_text("\n".join(lines) + "\n")
    args.out.with_suffix(".json").write_text(json.dumps(rows, indent=1))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
