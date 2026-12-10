"""Objects the memory knows but cannot place: the change detection saw that they are gone from where they stood and
has not seen them since. It takes their node out of the graph; scripts/memory_write_back.py keeps them in the saved
memory as payload["missing_objects"], a list of records (plain dicts):

  id, class, embedding     as the node had them
  relation, support        how and on which node it rested ("on", "coffee table_1")
  next_to                  its neighbours then, "flower_0 (flower)"
  colour                   median hue (degrees), saturation, brightness of its voxels, or None
  last_place               its centroid then, map frame
  points, colours, object  its voxels (map frame) and its instance object, to put it back when it is found

Without this the planner does not know that the object exists (room_0 test C2_pot, 2026-12-10: the white pot was gone
from the coffee table, and the gold vase, the only vase left on the floor, was taken for it), and an object found
again has no node to be saved to (M4_basket, R3_handbag).
"""
from __future__ import annotations

import colorsys
from types import SimpleNamespace

import numpy as np

from scene_graph.builder.relation_updates import shift_objects

STRUCTURAL = {"wall", "floor", "ceiling", "window", "curtain", "blind", "blinds", "door", "picture", "projector",
              "light switch", "light bulb", "bulletin board", "mirror", "painting", "carpet", "rug"}
# cosine at which a new node of the same class is the missing object: the change detection's own limit for a second
# view of a known object, per embedding space
SAME_OBJECT = {"clip": 0.85, "yoloe": 0.745}


def median_colour(rgb) -> tuple[float, float, float] | None:
    """(hue in degrees, saturation, brightness) of the median of some voxel colours (0..1 or 0..255)."""
    if not len(rgb):
        return None
    rgb = np.asarray(rgb, dtype=float)[:, :3]
    h, s, v = colorsys.rgb_to_hsv(*(np.median(rgb, axis=0) / (255 if rgb.max() > 1.5 else 1)))
    return h * 360, s, v


def node_colours(data: dict, vmap=None) -> dict:
    """{node id: median_colour()} of a loaded memory. An object keeps the colour it was first mapped with
    (payload["node_colours"], saved by memory_write_back.py): seen again at its new place, from a few views and in
    other light, room_0's gold vase went from saturation 0.37 to 0.23, next to the white pot's 0.19."""
    out = dict(data.get("node_colours") or {})
    todo = [o for o in data.get("instance_objects") or [] if o["class_id"] not in out]
    if todo and vmap is None:
        from navigation.voxel_map import PersistedVoxelMap
        vmap = PersistedVoxelMap.from_dict(data["voxel_map"])
    for o in todo:
        rgb = [vmap.indexes_colors_mapping_dict[i] for i in np.asarray(o["indexes"]).tolist()
               if i in vmap.indexes_colors_mapping_dict]
        if rgb:
            out[o["class_id"]] = median_colour(rgb)
    return out


def record(data: dict, node_id: str, vmap) -> dict:
    """The record of a node of `data` (a loaded memory that still has it); vmap: data's PersistedVoxelMap."""
    sg = data["scene_graph"]
    n = sg.object_nodes[node_id]
    near = [e["b"] if e["a"] == node_id else e["a"] for e in getattr(sg, "next_to", None) or []
            if node_id in (e["a"], e["b"])]
    obj = next((o for o in data["instance_objects"] if o["class_id"] == node_id), None)
    ids = [i for i in (np.asarray(obj["indexes"]).tolist() if obj is not None else [])
           if i in vmap.indexes_colors_mapping_dict]
    colours = np.asarray([vmap.indexes_colors_mapping_dict[i] for i in ids], dtype=np.float32).reshape(len(ids), -1)
    place = data["node_centroids"].get(node_id)
    return {"id": node_id, "class": n.node_class, "embedding": (data.get("node_embeddings") or {}).get(node_id),
            "relation": n.parent_relation, "support": n.parent.node_id if n.parent is not None else None,
            "next_to": [f"{k} ({sg.object_nodes[k].node_class})" for k in near if k in sg.object_nodes],
            "colour": (data.get("node_colours") or {}).get(node_id) or median_colour(colours), "last_place": None if place is None else [float(v) for v in place],
            "points": vmap.index_to_point(np.asarray(ids, dtype=np.int64)) + float(vmap.resolution) / 2 if ids else None,
            "colours": colours, "object": obj}


def missing_after(before: dict, after: dict, vmap_before, keep: str = "") -> list[dict]:
    """The records of `after`: what `before` already missed and every object it had that `after` has not, without
    those that `after` has again, under their id or as a new node of the same class that looks the same (one new node
    stands for one missing object, the one it resembles most). keep: a missing object that stays in the list whatever
    looks like it, the target the robot has just found: the caller puts it back."""
    had, has = before["scene_graph"].object_nodes, after["scene_graph"].object_nodes
    records = [r for r in before.get("missing_objects") or [] if r["id"] not in has]
    records += [record(before, k, vmap_before) for k, n in had.items()
                if k not in has and n.node_class.lower() not in STRUCTURAL]
    limit = SAME_OBJECT[after.get("embedding_space") or "clip"]
    emb = after.get("node_embeddings") or {}
    pairs = []
    for r in records:
        for k, n in has.items():
            if r["id"] == keep or k in had or n.node_class != r["class"] or emb.get(k) is None or r["embedding"] is None:
                continue
            a, b = np.asarray(emb[k], dtype=float), np.asarray(r["embedding"], dtype=float)
            pairs.append((float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))), r["id"], k))
    back, used = set(), set()
    for cos, rid, k in sorted(pairs, reverse=True):
        if cos >= limit and rid not in back and k not in used:
            back.add(rid)
            used.add(k)
    return [r for r in records if r["id"] not in back]


def put_back(data: dict, rec: dict, xyz, vmap) -> bool:
    """Gives a missing object its node again, under its old id, on the floor at xyz; its voxels go into vmap there.
    True when it had voxels to place."""
    sg, k = data["scene_graph"], rec["id"]
    node = type(sg.root)(parent=sg.root, node_class=rec["class"], node_id=k, parent_relation="on", is_part=False)
    sg.root.add_child(node)
    sg.object_nodes[k] = node
    data["node_centroids"][k] = [float(v) for v in xyz]
    if rec["colour"] is not None:
        data.setdefault("node_colours", {})[k] = rec["colour"]
    if rec["embedding"] is not None:
        data.setdefault("node_embeddings", {})[k] = rec["embedding"]
    if rec["object"] is None or rec["points"] is None:
        return False
    pts = np.asarray(rec["points"], dtype=float)
    obj = dict(rec["object"], indexes=np.asarray(vmap.point_to_index(pts)).tolist())
    # shifted on a map of its own: at its old place something else may stand now
    own = SimpleNamespace(resolution=vmap.resolution, voxel_num=vmap.voxel_num, index_to_point=vmap.index_to_point,
                          point_to_index=vmap.point_to_index,
                          indexes_colors_mapping_dict=dict(zip(obj["indexes"], rec["colours"])))
    moved = shift_objects([obj], {k: k}, {k: np.asarray(xyz, dtype=float) - pts.mean(0)}, own)
    if not moved:
        return False
    for i, c in own.indexes_colors_mapping_dict.items():
        vmap.indexes_colors_mapping_dict[i] = c
    data["instance_objects"].append(obj)
    return True
