"""Persists the static scene graph: a pickle carrying everything (including
NOVIC embeddings, for a future dynamic-update stage to diff against without
re-running fusion), and a human-readable nested JSON summary (embeddings
omitted, children nested under their parent) for quick inspection.
"""
from __future__ import annotations

import json
import pickle
import uuid
from pathlib import Path

import numpy as np


# DoVSG spells the part-of relation "belong"; the graph uses three in total.
RELATION_NAMES = {"on": "on", "inside": "inside", "belong": "belongs"}


def scene_graph_to_relations(scene_graph) -> list[dict]:
    """Flattens the tree into a list of {parent, child, relation} edges via
    the same BFS graph.py's own visualize() uses. Relations are one of
    "on" (supported by), "inside" (contained in) or "belongs" (part of)."""
    relations = []
    queue = [scene_graph.root]
    while queue:
        node = queue.pop(0)
        for child in node.children.values():
            relations.append({
                "parent": node.node_id,
                "child": child.node_id,
                "child_class": child.node_class,
                "relation": RELATION_NAMES.get(child.parent_relation, child.parent_relation),
                "is_part": child.is_part,
            })
            queue.append(child)
    return relations


def scene_graph_to_next_to(scene_graph) -> list[dict]:
    """The lateral "next to" edges, {a, b, gap_m} with a < b. Kept apart from
    scene_graph_to_relations() because they are not parent/child edges of the
    tree. Empty for graphs built without them (old pickles, flat fallback)."""
    return list(getattr(scene_graph, "next_to", []))


def scene_graph_to_extra_relations(scene_graph) -> list[dict]:
    """The typed edges kept beside the tree ({subject, predicate, object, ...};
    predicates "attached to", "above", "leaning against"); see
    scene_graph/builder/extra_relations.py. Empty when they were not built."""
    return list(getattr(scene_graph, "relations", []))


def scene_graph_to_walls(scene_graph) -> list[dict]:
    """Wall anchors ({id, normal, offset, n_points}) without their points."""
    return [{"id": w["id"], "normal": [round(float(v), 4) for v in w["normal"]],
             "offset": round(float(w["offset"]), 4), "n_points": int(len(w["points"]))}
            for w in getattr(scene_graph, "walls", [])]


def node_naming_info(instance_objects, top_k: int = 5) -> dict[str, dict]:
    """node_id -> NOVIC score and its top-k beam guesses, for the JSON tree."""
    info = {}
    for obj in instance_objects:
        if "class_id" not in obj or "novic_score" not in obj:
            continue
        info[obj["class_id"]] = {
            "novic_score": round(float(obj["novic_score"]), 3),
            "name_confidence": (round(float(obj["name_confidence"]), 3)
                                if "name_confidence" in obj else None),
            "novic_label": obj.get("novic_label"),
            "top_k": [{"label": label, "score": round(float(score), 3)}
                      for label, score in (obj.get("novic_top_k") or [])[:top_k]],
        }
    return info


def scene_graph_to_tree(scene_graph, node_embeddings: dict, node_centroids: dict | None = None,
                        node_naming: dict | None = None) -> dict:
    """Nests the graph into its actual shape: each node embeds its children
    directly (ObjectNode.children), instead of the flat (parent, child) edge
    list scene_graph_to_relations() produces. The root has relation=None.
    Each node also lists `next_to`: its lateral neighbours (not tree edges),
    and `relations`: its outgoing extra typed edges. The root also lists the
    wall anchors those edges can point to. After a scene update a node can
    have `status` "stale" (its support was removed or moved, and it was not
    seen since: look again; `last_parent` is that support); see
    scene_graph/builder/relation_updates.py. Otherwise `status` is null."""
    node_centroids = node_centroids or {}
    node_naming = node_naming or {}
    neighbours: dict[str, list[dict]] = {}
    for edge in scene_graph_to_next_to(scene_graph):
        neighbours.setdefault(edge["a"], []).append({"node_id": edge["b"], "gap_m": edge["gap_m"]})
        neighbours.setdefault(edge["b"], []).append({"node_id": edge["a"], "gap_m": edge["gap_m"]})
    outgoing: dict[str, list[dict]] = {}
    for edge in scene_graph_to_extra_relations(scene_graph):
        outgoing.setdefault(edge["subject"], []).append({k: v for k, v in edge.items() if k != "subject"})
    status = getattr(scene_graph, "object_status", {}) or {}
    last_parent = getattr(scene_graph, "last_parent", {}) or {}

    def build(node) -> dict:
        naming = node_naming.get(node.node_id, {})
        return {
            "node_id": node.node_id,
            "node_class": node.node_class,
            "novic_score": naming.get("novic_score"),
            "name_confidence": naming.get("name_confidence"),
            "novic_label": naming.get("novic_label"),
            "top_k": naming.get("top_k", []),
            "has_embedding": node.node_id in node_embeddings,
            "centroid": node_centroids.get(node.node_id),
            "relation": RELATION_NAMES.get(node.parent_relation, node.parent_relation),
            "is_part": node.is_part,
            "status": status.get(node.node_id),
            "last_parent": last_parent.get(node.node_id),
            "next_to": neighbours.get(node.node_id, []),
            "relations": outgoing.get(node.node_id, []),
            "children": [build(child) for child in node.children.values()],
        }

    tree = build(scene_graph.root)
    tree["walls"] = scene_graph_to_walls(scene_graph)
    return tree


def compute_node_centroids(instance_objects, view_dataset) -> dict[str, list[float]]:
    """World-space centroid per node, in metres, for every node that has a
    matching fused instance (join key: ObjectNode.node_id == instance
    'class_id', the same key graph_builder.py uses to attach embeddings).
    Nodes with no matching instance (e.g. the synthetic 'floor_0' root) are
    simply absent from the result.

    Needs view_dataset because a node itself carries no position -- only the
    instance's voxel 'indexes' do, and those only resolve to real-world XYZ
    through view_dataset.index_to_point(). view_dataset is never persisted,
    so this must run at save time, while the caller's pipeline run still has
    it in scope (see scripts/run_static_scene_graph.py's save_scene_graph
    call).
    """
    centroids: dict[str, list[float]] = {}
    for obj in instance_objects:
        indexes = obj.get("indexes")
        if indexes is None or len(indexes) == 0:
            continue
        points = view_dataset.index_to_point(indexes)
        centroids[obj["class_id"]] = np.asarray(points).mean(axis=0).tolist()
    return centroids


def build_voxel_map_snapshot(view_dataset) -> dict:
    """Minimal, self-contained snapshot of a ViewDataset's voxel index --
    resolution, world bounds, and the occupied-voxel -> color mapping --
    persisted alongside the scene graph so navigation/ can rebuild a 2D
    occupancy grid from a saved .pkl without needing the raw recorder
    frames or a live ViewDataset (which is never itself persisted; see
    compute_node_centroids's docstring above for why).

    Kept in sync by contract with navigation/voxel_map.py::PersistedVoxelMap,
    which reimplements just enough of ViewDataset's read-only voxel-index API
    (index_to_point etc.) to consume this snapshot -- if either side's
    encoding changes, the other must change with it.

    The voxels are stored as two arrays, voxel_indexes (N,) int64 and
    voxel_colors (N, 3) float32, not as the {index: colour} dict: a whole
    explored room at 1 cm has millions of voxels, and pickling them as a dict
    took 42 s of the change detection's 70 s graph update on room_0 (6.65 M
    voxels); as arrays it is a plain write. A map that can give its arrays
    directly (voxel_arrays(): PersistedVoxelMap, the change detection's
    ChangedMap) is not read voxel by voxel.
    """
    from navigation.voxel_map import voxel_dict_to_arrays

    if hasattr(view_dataset, "voxel_arrays"):
        idx, cols = view_dataset.voxel_arrays()
    else:
        idx, cols = voxel_dict_to_arrays(view_dataset.indexes_colors_mapping_dict)
    return {
        "resolution": view_dataset.resolution,
        "bounds": (
            view_dataset.bounds.xmin, view_dataset.bounds.xmax,
            view_dataset.bounds.ymin, view_dataset.bounds.ymax,
            view_dataset.bounds.zmin, view_dataset.bounds.zmax,
        ),
        "voxel_indexes": np.ascontiguousarray(idx, dtype=np.int64),
        "voxel_colors": np.ascontiguousarray(cols, dtype=np.float32),
    }


EMBEDDING_DIMS = {512: "yoloe", 1024: "clip"}   # YOLOE-26 text space; CLIP DFN5B ViT-H-14 (NOVIC's embedder)


def embedding_space_of(node_embeddings: dict) -> str | None:
    """The embedding space of a graph's node embeddings, from their size: "yoloe" (512-d, the detector's own
    embedding, semantic_decoding/yoloe_embedder.py) or "clip" (1024-d); None when there are none. Vectors of
    one space can only be compared with vectors and text of the same space."""
    for e in (node_embeddings or {}).values():
        if e is not None and np.size(e):
            n = int(np.size(e))
            if n not in EMBEDDING_DIMS:
                raise ValueError(f"node embeddings of size {n}: neither YOLOE (512) nor CLIP (1024)")
            return EMBEDDING_DIMS[n]
    return None


def _write_pickle(path: Path, payload: dict) -> None:
    """Written to a temporary file and renamed, so a reader never sees half a file."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def _write_json_tree(out_dir: Path, scene_name: str, scene_graph, node_embeddings, node_centroids,
                     instance_objects) -> Path:
    tree = scene_graph_to_tree(scene_graph, node_embeddings, node_centroids, node_naming_info(instance_objects))
    json_path = out_dir / f"{scene_name}.json"
    tmp = json_path.with_name(json_path.name + ".tmp")      # as _write_pickle: never half a file
    with open(tmp, "w") as f:
        json.dump(tree, f, indent=2)
    tmp.replace(json_path)
    return json_path


def save_scene_graph(
    out_dir: Path,
    scene_name: str,
    scene_graph,
    instance_objects,
    node_embeddings: dict,
    view_dataset=None,
) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    instance_objects = list(instance_objects)
    node_centroids = (
        compute_node_centroids(instance_objects, view_dataset)
        if view_dataset is not None else {}
    )
    voxel_map = build_voxel_map_snapshot(view_dataset) if view_dataset is not None else None

    pkl_path = out_dir / f"{scene_name}.pkl"
    _write_pickle(pkl_path, {
        "scene_graph": scene_graph,
        "instance_objects": instance_objects,
        "node_embeddings": node_embeddings,
        "node_centroids": node_centroids,
        "voxel_map": voxel_map,
        "embedding_space": embedding_space_of(node_embeddings),
        "save_id": uuid.uuid4().hex,        # a change file saved on top of this one records it (load checks it)
    })
    json_path = _write_json_tree(out_dir, scene_name, scene_graph, node_embeddings, node_centroids, instance_objects)
    return pkl_path, json_path


# ─── change files: an update saved as what changed on top of the memory it started from ───
#
# A change-detection update touches a few objects of a memory that holds millions of voxels (room_0: one shoe,
# ~3,600 of 6.65 M voxels), yet a full save rewrote all of it (6.3 s). save_scene_graph_changes() writes only what
# changed against its base, the memory file the update started from: voxel ids removed and set (with colours), the
# objects that are new or differ, the object order, and the graph, embeddings and centroids in full (small).
# load_scene_graph() reads the base (itself possibly a change file) and applies the changes, so readers get the same
# payload as from a full file. After MAX_CHANGE_CHAIN change files in a row the next save is a full one (compaction),
# so loading never walks a long chain. The base must stay as it was: a change file records the base's save_id (or,
# for a base saved before save ids, its size and mtime) and loading refuses a base that changed since.

CHANGES_FORMAT = "scene_graph_changes/1"
MAX_CHANGE_CHAIN = 5


class BaseChangedError(RuntimeError):
    """The memory a change file was saved on top of was overwritten or removed since."""


def _fingerprint(path: Path, payload: dict) -> str:
    sid = payload.get("save_id")
    if sid:
        return str(sid)
    st = Path(path).stat()
    return f"stat:{st.st_size}:{st.st_mtime_ns}"


def _same(a, b) -> bool:
    if a is b:
        return True
    try:
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return np.array_equal(np.asarray(a), np.asarray(b))
        return bool(a == b)
    except Exception:   # noqa: BLE001 -- values that cannot be compared count as changed
        return False


def _object_changed(obj: dict, base_obj: dict | None, ignore=("mask",)) -> bool:
    if base_obj is None:
        return True
    keys = set(obj) - set(ignore)
    if keys != set(base_obj) - set(ignore):
        return True
    return any(not _same(obj[k], base_obj[k]) for k in keys)


def save_scene_graph_changes(
    out_dir: Path,
    scene_name: str,
    scene_graph,
    instance_objects,
    node_embeddings: dict,
    view_dataset,
    base_path: Path,
    base_payload: dict,
) -> tuple[Path, Path]:
    """The update as changes against base_path (the memory it started from, as loaded: base_payload). view_dataset
    must give voxel_changes() -> (removed ids, set ids, set colours) against the base's voxels (the change
    detection's ChangedMap). Falls back to a full save when the base is a long chain of change files already, lives
    in another folder, or the map cannot give its changes."""
    out_dir = Path(out_dir)
    base_path = Path(base_path)
    depth = int(base_payload.get("change_depth", 0))
    if (depth + 1 > MAX_CHANGE_CHAIN or base_path.resolve().parent != out_dir.resolve()
            or not hasattr(view_dataset, "voxel_changes") or base_path.stem == scene_name):
        return save_scene_graph(out_dir, scene_name, scene_graph, instance_objects, node_embeddings, view_dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    instance_objects = list(instance_objects)
    base_by_id = {o["class_id"]: o for o in base_payload.get("instance_objects") or []}
    changed = {o["class_id"]: o for o in instance_objects if _object_changed(o, base_by_id.get(o["class_id"]))}
    removed_ids, set_ids, set_cols = view_dataset.voxel_changes()
    node_centroids = compute_node_centroids(instance_objects, view_dataset)
    pkl_path = out_dir / f"{scene_name}.pkl"
    _write_pickle(pkl_path, {
        "format": CHANGES_FORMAT,
        "base": base_path.name,
        "base_fingerprint": base_payload.get("fingerprint") or _fingerprint(base_path, base_payload),
        "save_id": uuid.uuid4().hex,
        "scene_graph": scene_graph,
        "node_embeddings": node_embeddings,
        "node_centroids": node_centroids,
        "embedding_space": embedding_space_of(node_embeddings),
        "object_order": [o["class_id"] for o in instance_objects],
        "changed_objects": changed,
        "voxel_changes": {"removed": np.asarray(removed_ids, np.int64), "set_ids": np.asarray(set_ids, np.int64),
                          "set_colors": np.asarray(set_cols, np.float32).reshape(-1, 3)},
    })
    json_path = _write_json_tree(out_dir, scene_name, scene_graph, node_embeddings, node_centroids, instance_objects)
    return pkl_path, json_path


def _apply_changes(payload: dict, base: dict) -> dict:
    from navigation.voxel_map import voxel_dict_to_arrays

    vm = base.get("voxel_map")
    if vm is not None:
        if "voxel_indexes" in vm:
            idx, cols = np.asarray(vm["voxel_indexes"], np.int64), np.asarray(vm["voxel_colors"], np.float32)
        else:
            idx, cols = voxel_dict_to_arrays(vm["indexes_colors_mapping_dict"])
        ch = payload["voxel_changes"]
        drop = np.union1d(ch["removed"], ch["set_ids"])
        keep = ~np.isin(idx, drop) if len(drop) else np.ones(len(idx), bool)
        vm = {"resolution": vm["resolution"], "bounds": vm["bounds"],
              "voxel_indexes": np.concatenate([idx[keep], ch["set_ids"]]),
              "voxel_colors": np.concatenate([cols[keep], ch["set_colors"]])}
    base_by_id = {o["class_id"]: o for o in base.get("instance_objects") or []}
    changed = payload["changed_objects"]
    objects = [changed[c] if c in changed else base_by_id[c] for c in payload["object_order"]]
    out = {k: v for k, v in payload.items() if k not in ("voxel_changes", "changed_objects", "object_order")}
    out.update(instance_objects=objects, voxel_map=vm, change_depth=int(base.get("change_depth", 0)) + 1)
    return out


def as_full_payload(payload: dict) -> dict:
    """A loaded payload (load_scene_graph, change files already applied) ready to be pickled as a full file of its
    own: without the keys that tie it to a base, with a new save_id."""
    out = {k: v for k, v in payload.items() if k not in ("format", "base", "base_fingerprint", "fingerprint",
                                                         "change_depth")}
    out["save_id"] = uuid.uuid4().hex
    return out


def load_scene_graph(pkl_path: Path) -> dict:
    """The saved scene graph as one payload: a full file as it is; a change file (save_scene_graph_changes) applied on
    top of its base, loaded the same way. "fingerprint" identifies this save, "change_depth" counts the change files
    applied (0 for a full file)."""
    pkl_path = Path(pkl_path)
    with open(pkl_path, "rb") as f:
        payload = pickle.load(f)
    if payload.get("format") == CHANGES_FORMAT:
        base_path = pkl_path.parent / payload["base"]
        if not base_path.exists():
            raise BaseChangedError(f"{pkl_path.name} holds changes on top of {payload['base']}, which is gone")
        base = load_scene_graph(base_path)
        if base["fingerprint"] != payload["base_fingerprint"]:
            raise BaseChangedError(f"{pkl_path.name} holds changes on top of {payload['base']}, which was overwritten "
                                   "since; the update can no longer be read")
        payload = _apply_changes(payload, base)
    else:
        payload.setdefault("change_depth", 0)
    payload["fingerprint"] = _fingerprint(pkl_path, payload)
    if payload.pop("indexes_as_arrays", False):     # saved by perf/realtime-update's write_scene_payload
        for o in payload.get("instance_objects") or []:
            if isinstance(o, dict) and isinstance(o.get("indexes"), np.ndarray):
                o["indexes"] = o["indexes"].tolist()
    # Pickles saved before navigation/ was added have no "voxel_map" key --
    # tolerate that instead of a KeyError so existing callers (task_planning)
    # that never touch it are unaffected; navigation/planner.py surfaces a
    # clear, actionable error for the None case instead.
    payload.setdefault("voxel_map", None)
    if payload.get("embedding_space") is None:      # saved before the key existed
        payload["embedding_space"] = embedding_space_of(payload.get("node_embeddings") or {}) or "clip"
    return payload
