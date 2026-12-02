#!/usr/bin/env python3
"""Score scene updates on an Infinigen dynamic episode against its ground truth.

The memory graph is built from the episode's memory slice and each update
method (co-visibility gate, DoVSG baseline, ...) from the new slice
(scripts/prepare_infinigen_episode.py). Every predicted object is matched to
the ground-truth object holding the largest share of its voxels inside its
oriented box (state graphs, scene_graphs/state_KK.json), at least
--min_share. Then:

  changes     each ground-truth change between the end of the memory slice and
              the new slice (events.json): what the method did with the
              objects matched to it -- kept the id and moved it, removed it,
              re-added it under a new id, or left it in place
  false       unchanged ground-truth objects the method moved or removed
  support     the "on" parent of every matched object against the ground truth
              ("on the floor" included), in the memory and in each updated graph
  duplicates  ground-truth objects matched by more than one predicted object

    python evaluation/dynamic/score_infinigen_update.py --episode <E> \\
        --memory infinigen_lr0_ep000_memory --updated infinigen_lr0_ep000_covis infinigen_lr0_ep000_dovsg
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MOVE_M = 0.10          # a centroid shift above this is a move


def load_state(ep: Path, k: int) -> tuple[dict, dict]:
    """(objects {gt id: node}, on-parent {gt id: gt id}) of state k."""
    d = json.loads((ep / "scene_graphs" / f"state_{k:02d}.json").read_text())
    objs = {str(n["id"]): n for n in d["nodes"] if n.get("kind") in ("countable", "structural") and "obb" in n}
    on = {str(e["subject"]): str(e["object"]) for e in d["edges"] if e["relation"] in ("on", "under")}
    return objs, on


def inside_share(pts: np.ndarray, obb: dict, margin: float = 0.05) -> float:
    c, e, yaw = np.asarray(obb["center"]), np.asarray(obb["extent"]) / 2 + margin, obb["yaw"]
    d = pts - c
    cs, sn = np.cos(-yaw), np.sin(-yaw)
    x, y = cs * d[:, 0] - sn * d[:, 1], sn * d[:, 0] + cs * d[:, 1]
    return float(np.mean((np.abs(x) <= e[0]) & (np.abs(y) <= e[1]) & (np.abs(d[:, 2]) <= max(e[2], margin + 0.02))))


def graph_objects(scene: str, shift_z: float) -> dict:
    """{pred id: {"pts", "centroid", "class", "parent", "relation"}} of a saved scene graph."""
    from scene_graph.storage.serializer import load_scene_graph
    from navigation.voxel_map import PersistedVoxelMap

    data = load_scene_graph(REPO_ROOT / "outputs" / "scene_graphs" / f"{scene}.pkl")
    vm = PersistedVoxelMap.from_dict(data["voxel_map"])
    g = data["scene_graph"]
    out = {}
    for o in data["instance_objects"]:
        cid = o["class_id"]
        pts = vm.index_to_point(np.asarray(o["indexes"], dtype=np.int64)) + vm.resolution / 2
        pts[:, 2] += shift_z                        # back to the episode's world (undo the floor shift)
        node = g.object_nodes.get(cid)
        parent = node.parent.node_id if node is not None and node.parent is not None else None
        out[cid] = {"pts": pts, "centroid": pts.mean(0) if len(pts) else np.full(3, np.nan), "class": o["class_name"],
                    "parent": parent, "relation": node.parent_relation if node is not None else None}
    return out


def match(pred: dict, gt: dict, min_share: float) -> dict:
    """pred id -> gt id (or None)."""
    out = {}
    for cid, p in pred.items():
        best, share = None, 0.0
        if len(p["pts"]):
            for gid, n in gt.items():
                if np.linalg.norm(np.asarray(n["obb"]["center"][:2]) - p["centroid"][:2]) > 3.0:
                    continue
                s = inside_share(p["pts"], n["obb"])
                if s > share:
                    best, share = gid, s
        out[cid] = best if share >= min_share else None
    return out


def support_accuracy(pred: dict, m: dict, gt_on: dict, gt_objs: dict, root: str) -> tuple[int, int]:
    floors = {gid for gid, n in gt_objs.items() if n["class"] == "floor"}
    ok = n = 0
    for cid, p in pred.items():
        gid = m.get(cid)
        if gid is None or gid not in gt_on or gt_objs[gid]["kind"] != "countable":
            continue
        n += 1
        want = gt_on[gid]
        got = p["parent"]
        if got == root:
            ok += want in floors and p["relation"] == "on"
        else:
            ok += m.get(got) == want and p["relation"] == "on"
    return ok, n


def outcome(change: str, did: str) -> str:
    """right / id lost (removed and re-added) / removed (a moved object not found again) / missed (left in
    place) / wrong, or "not in memory"."""
    if did == "-":
        return "not in memory"
    if change in ("move", "carry"):
        if did.startswith("moved"):
            return "right"
        if "re-added" in did:
            return "id lost"
        return "removed" if did.startswith("removed") else ("missed" if did.startswith("left") else "wrong")
    if change in ("remove", "group remove"):
        return "right" if did.startswith("removed") and "re-added" not in did else (
            "missed" if did.startswith("left") else "wrong")
    return "wrong"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", type=Path, required=True)
    ap.add_argument("--memory", required=True, help="scene name of the memory graph")
    ap.add_argument("--updated", nargs="+", required=True, help="scene names of updated graphs")
    ap.add_argument("--memory_source", type=Path, help="the memory slice's raw dir (source.json): its last state")
    ap.add_argument("--new_state", type=int, default=None, help="default: the episode's last state")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--min_share", type=float, default=0.3)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text())
    from object_fusion._dovsg_import import ensure_dovsg_importable
    ensure_dovsg_importable(cfg["external"]["scene_graph_generation_root"])

    ep = args.episode
    timeline = json.loads((ep / "scene_graphs" / "timeline.json").read_text())
    last = timeline["states"][-1]["state"]
    mem_state = (max(json.loads((args.memory_source / "source.json").read_text())["states"])
                 if args.memory_source else 0)
    new_state = last if args.new_state is None else args.new_state
    mem_end = next(s["end_frame"] for s in timeline["states"] if s["state"] == mem_state)
    events = [e for e in json.loads((ep / "events.json").read_text())["events"]
              if e["type"] != "light" and e["frame"] >= mem_end]
    align = json.loads((REPO_ROOT / "data" / "processed" / args.memory / "gravity_alignment.json").read_text())
    shift_z = -float(np.asarray(align["transform"])[2, 3])

    gt_mem, on_mem = load_state(ep, mem_state)
    gt_new, on_new = load_state(ep, new_state)
    mem = graph_objects(args.memory, shift_z)
    m_mem = match(mem, gt_mem, args.min_share)
    root = "floor_0"
    lines = [f"# Scene update on {ep.name}: memory = state {mem_state}, new visit = state {new_state}", "",
             f"Memory graph `{args.memory}`: {len(mem)} objects, {sum(v is not None for v in m_mem.values())} "
             f"matched to {len({v for v in m_mem.values() if v})} ground-truth objects "
             f"(of {sum(n['kind'] == 'countable' for n in gt_mem.values())} countable).", ""]
    ok, n = support_accuracy(mem, m_mem, on_mem, gt_mem, root)
    lines += [f"Memory support ('on' parent right): {ok}/{n}", "", "## Changes after the memory visit", ""]
    changed = {}
    for e in events:
        typ = "group remove" if e["type"] == "remove" and e.get("group") else e["type"]
        for oid in e["objects"]:
            changed[str(oid)] = (typ, e["description"])
    lines += [f"- {gid}: {t}: {d}" for gid, (t, d) in changed.items()]

    results = {}
    for scene in args.updated:
        upd = graph_objects(scene, shift_z)
        m_upd = match(upd, gt_new, args.min_share)
        rows, false = [], []
        for gid, (typ, desc) in changed.items():
            preds = [c for c, g in m_mem.items() if g == gid]
            if not preds:
                rows.append((gid, typ, "not in memory", "-"))
                continue
            for c in preds:
                if c not in upd:
                    twins = [u for u, g in m_upd.items() if g == gid and u not in mem]
                    did = f"removed; re-added as {twins}" if twins else "removed"
                else:
                    shift = float(np.linalg.norm(upd[c]["centroid"] - mem[c]["centroid"]))
                    did = f"moved {shift:.2f} m, id kept" if shift > MOVE_M else "left in place"
                    if m_upd.get(c) != gid and m_upd.get(c) is not None:
                        did += f" (now matches {m_upd[c]})"
                rows.append((gid, typ, c, did))
        outcomes = [{"gt": g, "change": t, "memory": c, "did": d, "outcome": outcome(t, d)} for g, t, c, d in rows]
        for c, gid in m_mem.items():
            if gid is None or gid in changed:
                continue
            if c not in upd:
                false.append(f"{c} ({gid}) removed")
            elif np.linalg.norm(upd[c]["centroid"] - mem[c]["centroid"]) > MOVE_M:
                false.append(f"{c} ({gid}) moved")
        by_gt = defaultdict(list)
        for c, g in m_upd.items():
            if g is not None:
                by_gt[g].append(c)
        dup = {g: cs for g, cs in by_gt.items() if len(cs) > 1}
        ok, n = support_accuracy(upd, m_upd, on_new, gt_new, root)
        results[scene] = {"rows": outcomes, "false": false, "dup": dup, "support": (ok, n),
                          "added": sorted(set(upd) - set(mem)), "removed": sorted(set(mem) - set(upd))}
        lines += ["", f"## `{scene}`", "", f"Support ('on' parent right): {ok}/{n}. Added {results[scene]['added'] or 'none'}; "
                  f"removed {results[scene]['removed'] or 'none'}.", "",
                  "| GT object | change | memory object | what the update did |", "|---|---|---|---|"]
        lines += [f"| {g} | {t} | {c} | {d} |" for g, t, c, d in rows]
        lines += ["", f"False changes on unchanged objects: {false or 'none'}",
                  f"Ground-truth objects with more than one predicted object: {dup or 'none'}"]
    report = "\n".join(lines) + "\n"
    out = args.out or (REPO_ROOT / "outputs" / "dynamic_eval" / f"{ep.name}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report)
    out.with_suffix(".json").write_text(json.dumps(
        {"episode": ep.name, "memory_state": mem_state, "new_state": new_state, "memory_objects": len(mem),
         "memory_matched_gt": len({v for v in m_mem.values() if v}),
         "gt_countable": sum(n["kind"] == "countable" for n in gt_mem.values()),
         "memory_support": support_accuracy(mem, m_mem, on_mem, gt_mem, root), "methods": results}, indent=1))
    print(report)


if __name__ == "__main__":
    main()
