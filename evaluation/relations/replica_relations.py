#!/usr/bin/env python3
"""Relations on Replica: how much of the relation accuracy survives real perception.

The 3RScan comparison (prepare_3rscan.py, score_relations.py) builds relations on the
ground-truth object meshes, so it measures the relation rules with perfect objects.
Replica has ground-truth objects but no ground-truth relations. Here the same relation
code runs twice per scene:

  reference   on the ground-truth objects (mesh_semantic.ply surface samples, 1 cm grid,
              in the pipeline's gravity-aligned frame): what the rules give with
              perfect perception
  pipeline    on the objects our pipeline fused from the Replica walkthrough
              (the scene graph .pkl of scripts/eval_replica_scene.py --tag final)

Pipeline objects are mapped to ground-truth objects with the matches the Replica
evaluation already made (results/replica_final/<scene>/nodes.csv). Then:

  support     for each visible ground-truth object: is its tree parent (floor or an
              object) and relation (on / inside / belong) the same in the pipeline graph?
              Counted over objects the pipeline found, and over all visible objects.
  side edges  next to / attached to / above / leaning against: recall and precision of
              the pipeline's edges against the reference edges (any wall counts as "wall")

The gap between the two is what perception costs the relations; the reference
itself is only as right as the rules (3RScan measures that).

    python evaluation/relations/replica_relations.py [--scenes room_0 office_0 ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCENES = ["office_0", "office_1", "office_2", "office_3", "office_4", "room_0", "room_1", "room_2"]
GT_ROOT = Path("/home/ravindu/SceneGraphNav/datasets/replica/extracted")
RESULTS = Path("/home/ravindu/SceneGraphNav/results/replica_final")
SIDE = ("next to", "attached to", "above", "leaning against")
RULE_OPTIONS = ("inside_needs_cover", "floor_standing_classes", "floor_standing_max_z", "unseen_base_classes",
                "unseen_base_max_gap_m")
log = logging.getLogger("replica_relations")


def grid(points: np.ndarray, res: float) -> np.ndarray:
    """One point per res-sized cell (keeps the first)."""
    _, keep = np.unique(np.floor(points / res).astype(np.int64), axis=0, return_index=True)
    return np.sort(keep)


def build(view_dataset, inst, sg, root, scene_points=None):
    from scene_graph.builder.dovsg_relations import build_scene_graph_dovsg
    return build_scene_graph_dovsg(
        view_dataset, inst, root, resolution=sg["resolution"],
        stand_floor_threshold=sg["stand_floor_threshold"], alphashape_alpha=sg["alphashape_alpha"],
        alpha_shape_overleaf_rate_threshold=sg["alpha_shape_overleaf_rate_threshold"],
        inside_threshold=sg["inside_threshold"], part_level_classes=sg.get("part_level_classes"),
        support_max_gap_m=sg["support_max_gap_m"], support_max_penetration_m=sg["support_max_penetration_m"],
            support_occluded_max_gap_m=sg.get("support_occluded_max_gap_m", 0.0),
        hanging_not_on_floor=sg.get("hanging_not_on_floor", False), hanging_min_height_m=sg.get("hanging_min_height_m", 1.8), hanging_flush=sg.get("hanging_flush", False),
        next_to_max_gap_m=sg["next_to_max_gap_m"], next_to_min_vertical_overlap=sg["next_to_min_vertical_overlap"],
        **{k: sg[k] for k in RULE_OPTIONS if k in sg},
        extra_relations={**(sg.get("extra_relations") or {}), "enabled": True}, scene_points=scene_points)


def tree(graph) -> dict:
    """{id: (parent id or "floor", relation)}"""
    root = graph.root.node_id
    return {cid: ("floor" if n.parent.node_id == root else n.parent.node_id, n.parent_relation)
            for cid, n in graph.object_nodes.items() if cid != root and n.parent is not None}


def side_edges(graph, to_gt=lambda x: x) -> set:
    """{(subject, predicate, object)}; next to as a sorted pair, walls as "wall"; ids through to_gt."""
    out = set()
    for e in getattr(graph, "next_to", []):
        a, b = to_gt(e["a"]), to_gt(e["b"])
        if a is not None and b is not None and a != b:
            out.add((min(a, b), "next to", max(a, b)))
    for e in getattr(graph, "relations", []):
        a = to_gt(e["subject"])
        b = "wall" if str(e["object"]).startswith("wall_") else to_gt(e["object"])
        if a is not None and b is not None and a != b and e["predicate"] in SIDE:
            out.add((a, e["predicate"], b))
    return out


def scene_eval(scene: str, sg: dict, tag: str, root: str) -> dict:
    from evaluation.replica_gt import load_replica_gt
    from navigation.voxel_map import PersistedVoxelMap
    from scene_graph.storage.serializer import load_scene_graph

    name = f"replica_{scene}_{tag}"
    T = np.asarray(json.loads((REPO / "data" / "processed" / name / "gravity_alignment.json").read_text())["transform"])
    res_dir = RESULTS / scene
    rows = list(csv.DictReader(open(res_dir / "gt_objects.csv")))
    visible = {int(r["gt_object_id"]) for r in rows if r["kind"] == "countable" and r["visible"] == "True"}

    # ── reference: the rules on the ground-truth objects ──
    gt = load_replica_gt(GT_ROOT / scene)
    pts = gt.xyz @ T[:3, :3].T + T[:3, 3]
    keep = grid(pts, sg["resolution"])
    pts, oid = pts[keep], gt.object_id[keep]
    inst = []
    for o in sorted(visible):
        idx = np.nonzero(oid == o)[0]
        if len(idx) >= 20:
            inst.append({"class_id": str(o), "class_name": gt.label(o), "indexes": idx})

    class _VD:                                   # view_dataset stand-in: indexes -> points
        @staticmethod
        def index_to_point(i):
            return pts[np.asarray(i)]

    ref = build(_VD(), inst, sg, root, scene_points=pts)
    ref_tree, ref_side = tree(ref), side_edges(ref)
    log.info("%s reference: %d objects, %d side edges, %d walls", scene, len(ref_tree), len(ref_side), len(ref.walls))

    # ── pipeline objects, same rules ──
    pkl = res_dir / "scene_graph" / f"{name}.pkl"
    payload = load_scene_graph(pkl)
    vm = PersistedVoxelMap.from_dict(payload["voxel_map"])
    pred = build(vm, payload["instance_objects"], sg, root)
    pred_tree = tree(pred)

    m = {}                                       # pipeline id -> ground-truth id (str)
    sizes = {}
    for r in csv.DictReader(open(res_dir / "nodes.csv")):
        if r["gt_object_id"] and int(r["gt_object_id"]) in visible:
            m[r["node_id"]] = r["gt_object_id"]
            sizes[r["node_id"]] = int(r["voxels"] or 0)
    to_gt = lambda x: "floor" if x == "floor" else m.get(x)       # noqa: E731
    rep = {}                                     # ground-truth id -> its largest pipeline node
    for c, g in m.items():
        if c in pred_tree and (g not in rep or sizes[c] > sizes[rep[g]]):
            rep[g] = c
    pred_side = side_edges(pred, to_gt)

    support, relation_pairs = Counter(), Counter()
    errors = []
    for g, (pg, rg) in ref_tree.items():
        if g not in rep:
            support["not found"] += 1
            continue
        pp, rp = pred_tree[rep[g]]
        mp = to_gt(pp)
        if mp == pg and rp == rg:
            support["right"] += 1
        elif mp == pg:
            support["right parent, other relation"] += 1
            relation_pairs[f"{rg} -> {rp}"] += 1
        elif pg != "floor" and pg not in rep:
            support["support not found"] += 1
        elif mp is None:
            support["parent is no visible object"] += 1
        else:
            support["wrong parent"] += 1
            errors.append(f"{gt.label(int(g))} ({g}): reference {rg} {pg if pg == 'floor' else gt.label(int(pg))}, "
                          f"pipeline {rp} {mp if mp in (None, 'floor') else gt.label(int(mp))}")

    found = set(rep)
    side = {}
    for p in SIDE:
        r = {e for e in ref_side if e[1] == p}
        q = {e for e in pred_side if e[1] == p}
        r_found = {e for e in r if e[0] in found and (e[2] in found or e[2] == "wall")}
        side[p] = {"reference": len(r), "reference_found": len(r_found), "pipeline": len(q),
                   "hit": len(r & q)}
    return {"scene": scene, "visible": len(visible), "reference_objects": len(ref_tree), "found": len(found),
            "support": dict(support), "relation_pairs": dict(relation_pairs), "side": side, "wrong_parent": errors}


def report(results: list) -> str:
    pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "-"   # noqa: E731
    S, side = Counter(), defaultdict(Counter)
    for r in results:
        S.update(r["support"])
        for p, d in r["side"].items():
            side[p].update(d)
    n_all = sum(S.values())
    n_found = n_all - S["not found"]
    lines = [f"# Relations on Replica: reference (ground-truth objects) vs pipeline objects, {len(results)} scenes", "",
             "Same relation code on both. The reference is what the rules give with perfect objects; the gap is "
             "what perception costs.", "",
             f"Visible ground-truth objects with a reference parent: {n_all}; found by the pipeline: {n_found} "
             f"({pct(n_found, n_all)}).", "",
             "## Support parent (floor or object) and relation", "",
             "| Outcome | n | of found | of all |", "|---|---:|---:|---:|"]
    parent_ok = S["right"] + S["right parent, other relation"]
    for k in ("right", "right parent, other relation", "support not found", "parent is no visible object",
              "wrong parent", "not found"):
        lines.append(f"| {k} | {S[k]} | {pct(S[k], n_found) if k != 'not found' else '-'} | {pct(S[k], n_all)} |")
    lines.append(f"| **parent right, any relation** | {parent_ok} | {pct(parent_ok, n_found)} | {pct(parent_ok, n_all)} |")
    pairs = Counter()
    for r in results:
        pairs.update(r.get("relation_pairs", {}))
    lines += ["", "Right parent, other relation (reference -> pipeline): "
              + ", ".join(f"{k} x{v}" for k, v in pairs.most_common()) or "none"]
    lines += ["", "## Side edges", "",
              "| Relation | reference edges | with both ends found | pipeline edges (mapped) | agree | "
              "recall (found) | recall (all) | precision |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for p in SIDE:
        d = side[p]
        lines.append(f"| {p} | {d['reference']} | {d['reference_found']} | {d['pipeline']} | {d['hit']} | "
                     f"{pct(d['hit'], d['reference_found'])} | {pct(d['hit'], d['reference'])} | "
                     f"{pct(d['hit'], d['pipeline'])} |")
    lines += ["", "## Per scene", "", "| Scene | visible | found | parent right (found) | parent right (all) |",
              "|---|---:|---:|---:|---:|"]
    for r in results:
        s = r["support"]
        n = sum(s.values())
        ok = s.get("right", 0) + s.get("right parent, other relation", 0)
        lines.append(f"| {r['scene']} | {n} | {n - s.get('not found', 0)} | "
                     f"{pct(ok, n - s.get('not found', 0))} | {pct(ok, n)} |")
    lines += ["", "## Wrong parents (first 40)", ""] + [f"- {r['scene']}: {e}" for r in results
                                                       for e in r["wrong_parent"]][:40]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", nargs="+", default=SCENES)
    ap.add_argument("--tag", default="final")
    ap.add_argument("--config", default=str(REPO / "configs" / "pipeline.yaml"))
    ap.add_argument("--out", type=Path, default=Path("/home/ravindu/SceneGraphNav/results/relations_replica"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    for n in ("scene_graph.builder.dovsg_relations", "scene_graph.builder.extra_relations"):
        logging.getLogger(n).setLevel(logging.WARNING)
    cfg = yaml.safe_load(open(args.config))
    from object_fusion._dovsg_import import ensure_dovsg_importable
    ensure_dovsg_importable(cfg["external"]["scene_graph_generation_root"])
    sg = cfg["scene_graph"]
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for s in args.scenes:
        f = args.out / f"{s}.json"
        if f.exists():
            results.append(json.loads(f.read_text()))
            continue
        r = scene_eval(s, sg, args.tag, cfg["external"]["scene_graph_generation_root"])
        f.write_text(json.dumps(r, indent=1))
        results.append(r)
        log.info("%s: support %s", s, r["support"])
    text = report(results)
    (args.out / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
