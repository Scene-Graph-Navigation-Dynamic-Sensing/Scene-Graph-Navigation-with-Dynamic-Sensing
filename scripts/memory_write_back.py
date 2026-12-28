#!/usr/bin/env python3
"""
memory_write_back.py — Put a found object at its new place in a scene-graph memory.
==================================================================================
    python scripts/memory_write_back.py SRC DST TARGET NODE "X Y Z" [ORIGINAL]

SRC: the memory to update (the last change-detection output of the search, or
the memory it started from); DST: where the updated memory goes
(outputs/scene_graphs/<scene>_latest.pkl, the next search starts from it).
TARGET: the class searched for; NODE: its node id (of any class), or "" for the nearest node of
that class. X Y Z: where the search saw it (map frame = memory frame). ORIGINAL:
the memory the search started from; when given, the node kept is one it had (the
change detection may already have added the found object as a new node: that
duplicate, within 0.5 m of X Y Z, is dropped).

Objects that ORIGINAL had and SRC has not are kept in DST as "missing_objects"
(scene_graph/storage/missing_objects.py). When the found target is one of them,
it gets its node back, under its old id, at X Y Z.

The voxels and colours shift with the centroid. For displacements of at least
10 cm, the simulator places the object on the floor and we discard its old
side relations. Smaller refinements keep its support and relations.
scripts/sim_go_to.sh --dynamic
calls this when the target was found away from its remembered place.
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from navigation.voxel_map import PersistedVoxelMap  # noqa: E402
from scene_graph.builder.relation_updates import shift_objects  # noqa: E402
from scene_graph.storage.missing_objects import missing_after, node_colours, put_back  # noqa: E402
from scene_graph.storage.serializer import as_full_payload, build_voxel_map_snapshot, load_scene_graph  # noqa: E402
from scene_graph.storage.place_history import MIN_MOVE_M, invalidate_edges, previous_context, record_move  # noqa: E402


def main() -> int:
    src, dst, target, node, xyz = sys.argv[1:6]
    original = sys.argv[6] if len(sys.argv) > 6 else None
    xyz = np.array([float(v) for v in xyz.split()], dtype=float)
    d = load_scene_graph(src)                   # a change file (update) comes back whole: its base applied
    sg = d["scene_graph"]
    nodes = sg.object_nodes
    o = load_scene_graph(Path(original)) if original else d
    missing = d.get("missing_objects") or []
    if original:
        first = PersistedVoxelMap.from_dict(o["voxel_map"])
        missing = missing_after(o, d, first, keep=node)
        d["node_colours"] = {k: c for k, c in node_colours(o, first).items() if k in nodes}
    d["missing_objects"] = missing
    rec = next((r for r in missing if r["id"] == node), None)
    if rec is not None:
        return found_again(d, rec, xyz, src, dst, target, set(o["scene_graph"].object_nodes))
    cands = [k for k, n in nodes.items() if n.node_class.lower() == target.lower() and d["node_centroids"].get(k) is not None]
    near = lambda c: np.linalg.norm(np.asarray(d["node_centroids"][c][:2]) - xyz[:2])  # noqa: E731
    if node in nodes and d["node_centroids"].get(node) is not None and node not in cands:
        cands.append(node)          # the planner's node for the target, whatever the memory calls it
    if not cands:
        # the memory may know the object under another name (a stool mapped as "ottoman", a basket as
        # "shoe"). A node of another class is never moved: at 0.46 m the nearest one was a sofa (room_0
        # test R2_pot, 2026-12-09). A node that close means the memory already has something there.
        others = [k for k in nodes if d["node_centroids"].get(k) is not None]
        k = min(others, key=near, default=None)
        where = f"{k} ({nodes[k].node_class}) {near(k):.2f} m away" if k else "no node"
        # the task itself succeeded: a memory with no node for the target is not an error. The room's other
        # changes are saved all the same
        pickle.dump(as_full_payload(d), open(dst, "wb"))
        print(f"no {target} node in {src} (nearest: {where}): its place in the memory not updated; "
              f"the other changes saved to {dst}{missing_note(d)}")
        return 0
    known = cands
    if original:
        known = [c for c in cands if c in o["scene_graph"].object_nodes] or cands
    k = node if node in cands else min(known, key=near)
    dropped = [c for c in cands if c != k and c not in known and near(c) < 0.5]
    previous = previous_context(sg, k)
    for c in dropped:       # the change detection's new node for the same object
        drop_node(d, c)
    old = np.asarray(d["node_centroids"][k], dtype=float)

    # voxels: shifted by (new place - their centroid), so the object keeps its shape
    vmap = PersistedVoxelMap.from_dict(d["voxel_map"])          # its colour dict is edited, then written back below
    obj = next((o for o in d["instance_objects"] if o["class_id"] == k), None)
    shifted = []
    if obj is not None and len(obj["indexes"]):
        res = float(vmap.resolution)
        centre = (vmap.index_to_point(np.asarray(obj["indexes"], dtype=np.int64)) + res / 2).mean(0)
        shifted = shift_objects(d["instance_objects"], {k: k}, {k: xyz - centre}, vmap)
        d["voxel_map"] = build_voxel_map_snapshot(vmap)       # the shifted voxels, in the array format

    # Keep the support and current relations for a small centroid refinement.
    moved = np.linalg.norm(xyz - old) >= MIN_MOVE_M
    n, root = nodes[k], sg.root
    if moved and n.parent is not None and n.parent is not root:
        n.parent.children.pop(k, None)
        root.children[k] = n
        n.parent = root
        n.parent_relation = "on" if n.parent_relation not in ("on",) else n.parent_relation
    record_move(sg, k, old, xyz, previous, "verification")

    d["node_centroids"][k] = [float(v) for v in xyz]     # plain floats: the task plan is written as JSON
    return save(d, k, old, xyz, bool(shifted), dropped, src, dst, moved=moved)


def drop_node(d: dict, c: str) -> None:
    n = d["scene_graph"].object_nodes.pop(c)
    if n.parent is not None:
        n.parent.children.pop(c, None)
    d["node_centroids"].pop(c, None)
    (d.get("node_embeddings") or {}).pop(c, None)
    d["instance_objects"] = [x for x in d["instance_objects"] if x["class_id"] != c]


def found_again(d: dict, rec: dict, xyz, src: str, dst: str, target: str, known: set) -> int:
    """The target is a missing object: its node again, where it was found."""
    names = {target.lower(), rec["class"].lower()}
    dropped = [c for c, n in d["scene_graph"].object_nodes.items()
               if c not in known and n.node_class.lower() in names and d["node_centroids"].get(c) is not None
               and np.linalg.norm(np.asarray(d["node_centroids"][c][:2]) - xyz[:2]) < 0.5]
    for c in dropped:       # the change detection's new node for it
        drop_node(d, c)
    vmap = PersistedVoxelMap.from_dict(d["voxel_map"])
    placed = put_back(d, rec, xyz, vmap)
    d["voxel_map"] = build_voxel_map_snapshot(vmap)
    d["missing_objects"] = [r for r in d["missing_objects"] if r["id"] != rec["id"]]
    old = rec["last_place"] if rec["last_place"] is not None else xyz
    previous = {"support": rec.get("support"), "relation": rec.get("relation"),
                "also": ["next to " + n for n in rec.get("next_to", [])]}
    record_move(d["scene_graph"], rec["id"], old, xyz, previous, "rediscovery")
    return save(d, rec["id"], old, xyz, placed, dropped, src, dst)


def missing_note(d: dict) -> str:
    return f"; missing: {', '.join(r['id'] for r in d['missing_objects'])}" if d.get("missing_objects") else ""


def save(d: dict, k: str, old, xyz, shifted: bool, dropped: list, src: str, dst: str, moved=True) -> int:
    graph = d["scene_graph"]
    parent = graph.object_nodes[k].parent or graph.root
    invalidate_edges(graph, {k, *dropped} if moved else set(dropped))
    if not moved:
        for name in ("object_status", "last_parent"):
            (getattr(graph, name, None) or {}).pop(k, None)
    note = d.setdefault("memory_updates", [])
    old_notes = Path(dst.replace(".pkl", "_updates.json"))
    if not note and old_notes.exists():     # a change-detection output does not carry the history: from the last save
        note.extend(json.loads(old_notes.read_text()))
    note.append({"node": k, "from": [round(float(v), 3) for v in old], "to": [round(float(v), 3) for v in xyz],
                 "voxels_moved": shifted, "parent": parent.node_id, "duplicates_dropped": dropped,
                 "time": time.strftime("%Y-%m-%d %H:%M:%S"), "by": "sim_go_to.sh --dynamic"})
    pickle.dump(as_full_payload(d), open(dst, "wb"))       # a full memory of its own (the next search's base)
    json.dump(note, open(dst.replace(".pkl", "_updates.json"), "w"), indent=1)
    print(f"memory from {Path(src).name}: {k} moved {note[-1]['from']} -> {note[-1]['to']} (voxels {'moved' if shifted else 'not moved'}, "
          f"on {parent.node_id}); saved {dst}{missing_note(d)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
