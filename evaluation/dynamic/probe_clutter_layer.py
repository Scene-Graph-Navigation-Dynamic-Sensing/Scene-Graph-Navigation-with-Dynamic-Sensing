#!/usr/bin/env python3
"""M1 check without a covis run: the anonymous objects hypotheses.clutter_clusters() finds in a memory graph, and how
many of the countable ground-truth objects the graph does NOT hold get one within R (the share of unnamed things
the clutter layer keeps at all). CPU only; for tuning the hyp_* settings.

    python evaluation/dynamic/probe_clutter_layer.py --episode <E> --memory lrs0_ep001_memory \\
        --memory_source <WORK>/raw/<ep>_memory [--set hyp_link_m=0.06 ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT, Path(__file__).resolve().parent, REPO_ROOT / "dynamic_updates" / "covis_gate"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import hypotheses as H  # noqa: E402
import score_infinigen_update as S  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", type=Path, required=True)
    ap.add_argument("--memory", required=True)
    ap.add_argument("--memory_source", type=Path)
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--radius", type=float, default=0.3)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--json", type=Path, help="write the per-object result here")
    args = ap.parse_args()
    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text())
    from object_fusion._dovsg_import import ensure_dovsg_importable
    ensure_dovsg_importable(cfg["external"]["scene_graph_generation_root"])
    from navigation.voxel_map import PersistedVoxelMap
    from scene_graph.storage.serializer import load_scene_graph

    hcfg = dict(H.DEFAULTS)
    for kv in args.set:
        k, v = kv.split("=", 1)
        hcfg[k] = type(hcfg[k])(v)

    mem = load_scene_graph(REPO_ROOT / "outputs" / "scene_graphs" / f"{args.memory}.pkl")
    vm = PersistedVoxelMap.from_dict(mem["voxel_map"])
    idx = np.fromiter(vm.indexes_colors_mapping_dict.keys(), dtype=np.int64)
    pts = vm.index_to_point(idx) + vm.resolution / 2
    row_of = dict(zip(idx.tolist(), range(len(idx))))
    owner = np.full(len(idx), -1, np.int64)
    for n, o in enumerate(mem["instance_objects"]):
        owner[[row_of[i] for i in o["indexes"] if i in row_of]] = n
    t = time.time()
    cl = H.clutter_clusters(pts, owner, hcfg)
    dt = time.time() - t

    align = json.loads((REPO_ROOT / "data" / "processed" / args.memory / "gravity_alignment.json").read_text())
    shift_z = -float(np.asarray(align["transform"])[2, 3])
    mem_state = max(json.loads((args.memory_source / "source.json").read_text())["states"]) if args.memory_source else 0
    gt, _ = S.load_state(args.episode, mem_state)
    held = {g for g in S.match(S.graph_objects(args.memory, shift_z), gt, 0.3).values() if g}
    cents = np.array([h["centroid"] + [0, 0, shift_z] for h in cl]) if cl else np.zeros((0, 3))
    rows = []
    for g, n in gt.items():
        if n.get("kind") != "countable":
            continue
        c = np.asarray(n["obb"]["center"], float)
        R = max(args.radius, 0.5 * max(n["obb"]["extent"]))
        d = np.linalg.norm(cents - c, axis=1) if len(cents) else np.array([np.inf])
        rows.append({"gt": g, "class": n["class"], "held": g in held, "size_m": round(float(max(n["obb"]["extent"])), 3),
                     "nearest_m": round(float(d.min()), 3), "covered": bool(d.min() <= R)})
    unheld = [r for r in rows if not r["held"]]
    # anonymous objects near no ground-truth countable object: structure or fused leftovers
    gtc = np.array([np.asarray(gt[r["gt"]]["obb"]["center"], float) for r in rows]) if rows else np.zeros((0, 3))
    # where each anonymous object is: inside a ground-truth box (countable or structural), or in none
    where, classes = {"countable": 0, "structural": 0, "none": 0}, {}
    for h in cl:
        p = pts[h["rows"]] + [0, 0, shift_z]
        hits = [(float(np.prod(n["obb"]["extent"])), n.get("kind"), n.get("class")) for n in gt.values()
                if S.inside_share(p, n["obb"]) >= 0.5]
        kind = min(hits)[1] if hits else "none"            # the smallest box: not the room around everything
        where[kind] += 1
        if kind == "structural":
            classes[min(hits)[2]] = classes.get(min(hits)[2], 0) + 1
    print(f"{args.memory}: {len(pts)} voxels, {int((owner == -1).sum())} background; {len(cl)} anonymous objects "
          f"in {dt:.1f} s; sizes (m) median {np.median([h['extent'].max() for h in cl]) if cl else 0:.2f}")
    print(f"countable GT {len(rows)}, held by the graph {len(rows) - len(unheld)}; not held {len(unheld)}, of which "
          f"covered by an anonymous object {sum(r['covered'] for r in unheld)}; anonymous objects not mostly inside a countable GT box: "
          f"{len(cl) - where['countable']}/{len(cl)}; mostly inside a GT box: {where}; structural ones by class: {classes}")
    sz = np.array([h["extent"].max() for h in cl])
    if len(sz):
        print("anonymous sizes:", {f"<{b}": int((sz < b).sum()) for b in (0.15, 0.4, 0.8, 1.7)},
              "heights (z of centre):", np.percentile([h["centroid"][2] for h in cl], [10, 50, 90]).round(2).tolist())
    for r in sorted(unheld, key=lambda r: r["nearest_m"]):
        print(f"  {'+' if r['covered'] else '-'} {r['class']}_{r['gt']} ({r['size_m']} m): nearest {r['nearest_m']} m")
    if args.json:
        args.json.write_text(json.dumps({"anonymous": len(cl), "where": where, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
