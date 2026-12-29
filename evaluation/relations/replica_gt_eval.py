#!/usr/bin/env python3
"""Relations on Replica against manually annotated ground truth (evaluation/relations/replica_gt/<scene>_raw.json,
made with the Replica relation annotator page).

1. Normalises the annotation's "on" / "above" by geometry, as the annotation protocol defines them: "on" when the
   two ground-truth objects touch (closest points within --contact_m), "above" when they do not. For the floor,
   an annotated "on" is kept, and "above" becomes "on" when the object's lowest point is less than
   --floor_contact_m above the floor level. Writes <scene>.json (normalised, with the list of changes).
2. Scores the relation rules (configs/pipeline.yaml scene_graph) against it, twice:
     rules     on the ground-truth objects (perfect perception): the rules' own error
     pipeline  on the objects of a finished run (results/replica_<tag>/<scene>/scene_graph/*.pkl), mapped to
               ground-truth ids by nodes.csv: what perception adds
   as precision / recall per predicate over (subject, predicate, object) triples. Support-tree edges are
   (child, on|inside|belong, parent or floor); a tree edge to the floor without a relation is "above floor".
   "next to" is unordered; every wall is "wall".

    python evaluation/relations/replica_gt_eval.py --scene room_0 [--tag yoloe_main] [--out report.json]
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from evaluation.relations import replica_relations as rr  # noqa: E402

GT_DIR = Path(__file__).resolve().parent / "replica_gt"
PREDICATES = ("on", "inside", "belong", "above", "next to", "attached to", "leaning against")
log = logging.getLogger("replica_gt_eval")


def triples(graph, to_gt=lambda x: x) -> set:
    out, unsupported = set(), set()
    root = graph.root.node_id
    for cid, n in graph.object_nodes.items():
        if cid == root or n.parent is None:
            continue
        s = to_gt(cid)
        par = "floor" if n.parent.node_id == root else to_gt(n.parent.node_id)
        if s is None or par is None or s == par:
            continue
        rel = n.parent_relation
        if rel is None:
            if par == "floor":
                unsupported.add(s)               # "above floor" unless something holds it (below)
            continue
        out.add((s, {"belongs": "belong"}.get(rel, rel), par))
    for e in getattr(graph, "next_to", []):
        a, b = to_gt(e["a"]), to_gt(e["b"])
        if a is not None and b is not None and a != b:
            out.add((min(a, b), "next to", max(a, b)))
    for e in getattr(graph, "relations", []):
        a = to_gt(e["subject"])
        b = "wall" if str(e["object"]).startswith("wall_") else to_gt(e["object"])
        if a is not None and b is not None and a != b and e["predicate"] in PREDICATES:
            out.add((a, e["predicate"], b))
    attached = {t[0] for t in out if t[1] == "attached to"}
    out |= {(s, "above", "floor") for s in unsupported - attached}
    return out


def canon(r) -> tuple:
    s, p, o = str(r["s"]), r["p"], str(r["o"])
    if p == "next to" and o not in ("floor", "wall") and s not in ("floor", "wall"):
        s, o = sorted((s, o))
    return s, p, o


def score(pred: set, gt: set, rejected: set, allowed=None) -> dict:
    """Per predicate; allowed (a set of ids) limits both sides to triples whose ends are in it (or floor / wall)."""
    ok = (lambda t: True) if allowed is None else (
        lambda t: t[0] in allowed and (t[2] in allowed or t[2] in ("floor", "wall")))
    pred, gt = {t for t in pred if ok(t)}, {t for t in gt if ok(t)}
    res = {}
    for p in PREDICATES + ("all",):
        P = {t for t in pred if p == "all" or t[1] == p}
        G = {t for t in gt if p == "all" or t[1] == p}
        tp = len(P & G)
        res[p] = {"gt": len(G), "pred": len(P), "tp": tp,
                  "precision": tp / len(P) if P else None, "recall": tp / len(G) if G else None,
                  "fp_rejected": len((P - G) & rejected),
                  "fp": sorted(P - G), "fn": sorted(G - P)}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default="room_0")
    ap.add_argument("--tag", default="yoloe_main")
    ap.add_argument("--results", type=Path, default=Path("/home/ravindu/SceneGraphNav/results/replica_yoloe_main"))
    ap.add_argument("--config", default=str(REPO / "configs" / "pipeline.yaml"))
    ap.add_argument("--contact_m", type=float, default=0.03)
    ap.add_argument("--floor_contact_m", type=float, default=0.10,
                    help="'above floor' becomes 'on' when the lowest point is less than this above the floor")
    ap.add_argument("--no_pipeline", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override scene_graph settings, e.g. hanging_not_on_floor=false next_to_max_gap_m=0.2")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    for n in ("scene_graph.builder.dovsg_relations", "scene_graph.builder.extra_relations"):
        logging.getLogger(n).setLevel(logging.WARNING)
    cfg = yaml.safe_load(open(a.config))
    root = cfg["external"]["scene_graph_generation_root"]
    from object_fusion._dovsg_import import ensure_dovsg_importable
    ensure_dovsg_importable(root)
    from evaluation.replica_gt import load_replica_gt
    sg = cfg["scene_graph"]
    for kv in a.set:
        k, v = kv.split("=", 1)
        *path, leaf = k.split(".")      # extra_relations.above_max_gap_m=0.5 reaches into a sub-dict
        d = sg
        for part in path:
            d = d.setdefault(part, {})
        d[leaf] = yaml.safe_load(v)

    raw = json.loads((GT_DIR / f"{a.scene}_raw.json").read_text())
    name = f"replica_{a.scene}_{a.tag}"
    T = np.asarray(json.loads((REPO / "data" / "processed" / name / "gravity_alignment.json").read_text())["transform"])
    rows = list(csv.DictReader(open(a.results / a.scene / "gt_objects.csv")))
    visible = {int(r["gt_object_id"]) for r in rows if r["kind"] == "countable" and r["visible"] == "True"}
    gt = load_replica_gt(rr.GT_ROOT / a.scene)
    allpts = gt.xyz @ T[:3, :3].T + T[:3, 3]
    keep = rr.grid(allpts, sg["resolution"])
    pts, oid = allpts[keep], gt.object_id[keep]
    floor_ids = [o for o, v in gt.objects.items() if str(v.get("class", "")).lower() == "floor"]
    floor_pts = pts[np.isin(oid, floor_ids)] if floor_ids else np.zeros((0, 3))

    # ── 1. on / above by contact ──
    trees = {}

    def obj_tree(o):
        if o not in trees:
            trees[o] = cKDTree(pts[oid == int(o)])
        return trees[o]

    def touches(s, o) -> float:
        sp = pts[oid == int(s)]
        if o == "floor":
            # height of its lowest point over the floor level: the floor mesh can be missing under a rug, so the
            # nearest floor point says nothing about a table standing on the rug
            floor_z = float(np.median(floor_pts[:, 2])) if len(floor_pts) else 0.0
            return max(0.0, float(sp[:, 2].min()) - floor_z)
        d, _ = obj_tree(o).query(sp, k=1)
        return float(d.min())

    gt_set, changes = set(), []
    for r in raw["relations"]:
        s, p, o = canon(r)
        if p in ("on", "above") and o != "wall":
            gap = touches(s, o)
            if o == "floor":        # an annotated "on floor" stands: scans miss legs, windows end above the floor
                q = "on" if p == "on" or gap < a.floor_contact_m else "above"
            else:
                q = "on" if gap <= a.contact_m else "above"
            if q != p:
                changes.append({"s": s, "o": o, "from": p, "to": q, "gap_m": round(gap, 3),
                                "s_class": gt.label(int(s)), "o_class": o if o == "floor" else gt.label(int(o))})
            p = q
        gt_set.add((s, p, o))
    rejected = {canon(r) for r in raw.get("rejected", [])} - gt_set
    norm = {k: v for k, v in raw.items() if k not in ("relations",)}
    norm.update(relations=[{"s": s, "p": p, "o": o} for s, p, o in sorted(gt_set)],
                rejected=[{"s": s, "p": p, "o": o} for s, p, o in sorted(rejected)],
                normalised={"contact_m": a.contact_m, "floor_contact_m": a.floor_contact_m, "changes": changes})
    (GT_DIR / f"{a.scene}.json").write_text(json.dumps(norm, indent=1))
    log.info("%s: %d GT relations, %d on/above changed by contact", a.scene, len(gt_set), len(changes))

    # ── 2a. the rules on ground-truth objects ──
    inst = []
    for o in sorted(visible):
        idx = np.nonzero(oid == o)[0]
        if len(idx) >= 20:
            inst.append({"class_id": str(o), "class_name": gt.label(o), "indexes": idx})

    class _VD:
        @staticmethod
        def index_to_point(i):
            return pts[np.asarray(i)]

    ref = rr.build(_VD(), inst, sg, root, scene_points=pts)
    out = {"scene": a.scene, "gt_relations": len(gt_set), "changes": changes,
           "rules": score(triples(ref), gt_set, rejected)}

    # ── 2b. the pipeline's objects ──
    if not a.no_pipeline:
        from navigation.voxel_map import PersistedVoxelMap
        from scene_graph.storage.serializer import load_scene_graph
        res = a.results / a.scene
        payload = load_scene_graph(res / "scene_graph" / f"{name}.pkl")
        vm = PersistedVoxelMap.from_dict(payload["voxel_map"])
        pred = rr.build(vm, payload["instance_objects"], sg, root)
        m = {r["node_id"]: r["gt_object_id"] for r in csv.DictReader(open(res / "nodes.csv"))
             if r["gt_object_id"] and int(r["gt_object_id"]) in visible}
        found = set(m.values())
        P = triples(pred, lambda x: m.get(x))
        out["pipeline"] = score(P, gt_set, rejected)
        out["pipeline_found"] = score(P, gt_set, rejected, allowed=found)
        out["found_objects"] = len(found)

    def line(tag, sc):
        return f"{tag:<15}" + "  ".join(
            f"{p}: P {fmt(sc[p]['precision'])} R {fmt(sc[p]['recall'])} ({sc[p]['tp']}/{sc[p]['pred']}/{sc[p]['gt']})"
            for p in ("all",) + PREDICATES if sc[p]["gt"] or sc[p]["pred"])

    fmt = lambda x: "  - " if x is None else f"{100 * x:3.0f}%"  # noqa: E731
    print(f"\n{a.scene}: {len(gt_set)} GT relations ({len(changes)} on/above changed by contact)   P R (tp/pred/gt)")
    for k in ("rules", "pipeline_found", "pipeline"):
        if k in out:
            print(line(k, out[k]))
    if a.out:
        a.out.write_text(json.dumps(out, indent=1, default=list))


if __name__ == "__main__":
    main()
