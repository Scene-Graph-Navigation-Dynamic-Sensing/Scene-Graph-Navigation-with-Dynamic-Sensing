"""Keeps object relations right when the scene changes: the rules of
docs/relation_updates_design.md (R2-R7).

All update methods (DoVSG baseline, co-visibility gate, live gate,
Dynamic_Attention) end in scripts/update_scene_graph.update_scene_graph().
That function calls plan_status_update() and apply_carry() from here when the
caller knows each object's status; the DoVSG baseline does not, and behaves
exactly as before.

Statuses (the co-visibility gate's labels):
  present   seen in place          moved     seen elsewhere (id kept)
  removed   seen gone              deferred  not observed well enough
  added     new this visit (not in the status dict; anything unlisted counts as observed)

R2  Parts ("belong") follow their object: a deferred part of a removed object
    is removed, a deferred part of a moved object is carried.
R3  Stale: a deferred object whose support (any ancestor) was removed. It is
    kept, placed under the root with relation "unknown", remembers
    `last_parent`, and gets no "attached to" / "above" / "leaning against".
R4  Carried: a deferred object whose support (any ancestor) moved. Its voxels
    get the support's rigid move, and it is placed again from them.
R5  Walls persist across updates: see match_walls().
R6  Ids of removed objects are retired and never given to a new object.
R7  Every object carries `pose_version`, bumped when it is moved or carried.
"""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

OBSERVED = ("present", "moved", "added")


# ─── R5: persistent walls ───

def match_walls(previous: list[dict], found: list[dict], max_angle_deg: float = 10.0,
                max_offset_m: float = 0.10) -> list[dict]:
    """Walls after a new RANSAC run. A found plane takes the id of the first
    previous wall whose normal is within max_angle_deg and whose plane is
    within max_offset_m (the sign of (normal, offset) is ignored). Unmatched
    found planes get new ids after the largest previous one. Previous walls
    that were not found again are kept: walls do not disappear in an update."""
    cos_max = np.cos(np.radians(max_angle_deg))
    next_id = 1 + max((int(w["id"].rsplit("_", 1)[1]) for w in previous), default=-1)
    out = {w["id"]: w for w in previous}
    taken: set[str] = set()
    for plane in found:
        n = np.asarray(plane["normal"], dtype=np.float64)
        match = None
        for w in previous:
            if w["id"] in taken:
                continue
            m = np.asarray(w["normal"], dtype=np.float64)
            dot = float(n @ m)
            sign = 1.0 if dot >= 0 else -1.0
            if abs(dot) >= cos_max and abs(plane["offset"] - sign * w["offset"]) <= max_offset_m:
                match = w["id"]
                break
        if match is None:
            match = f"wall_{next_id}"
            next_id += 1
        taken.add(match)
        out[match] = {**plane, "id": match}
    return sorted(out.values(), key=lambda w: int(w["id"].rsplit("_", 1)[1]))


# ─── R4: the rigid move of a moved object ───

def _yaw(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def estimate_rigid_move(old_points, new_points, max_points: int = 2000, iterations: int = 30,
                        fit_m: float = 0.05, min_fitness: float = 0.3) -> np.ndarray:
    """4x4 transform taking an object's old points onto its new ones: a turn
    about the vertical axis plus a shift (objects stay upright in a
    gravity-aligned world). Point-to-point ICP from eight start yaws (every
    45 deg, about the centroid); the result with the highest fitness
    (share of old points within fit_m of a new point) wins. Below
    min_fitness it falls back to the centroid shift alone."""
    from scipy.spatial import cKDTree

    old = np.asarray(old_points, dtype=np.float64)
    new = np.asarray(new_points, dtype=np.float64)
    shift = np.eye(4)
    if len(old) == 0 or len(new) == 0:
        return shift
    c_old, c_new = old.mean(axis=0), new.mean(axis=0)
    shift[:3, 3] = c_new - c_old
    if len(old) < 10 or len(new) < 10:
        return shift
    if len(old) > max_points:
        old = old[np.linspace(0, len(old) - 1, max_points).astype(int)]
    tree = cKDTree(new)

    best, best_fit = shift, -1.0
    for start in np.arange(8) * np.pi / 4:
        R = _yaw(start)
        t = c_new - R @ c_old
        for _ in range(iterations):
            moved = old @ R.T + t
            _, j = tree.query(moved)
            a, b = moved - moved.mean(axis=0), new[j] - new[j].mean(axis=0)
            # best turn about z for the matched pairs (2D Kabsch)
            theta = np.arctan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]),
                               np.sum(a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]))
            dR = _yaw(theta)
            R = dR @ R
            t = dR @ t + (new[j].mean(axis=0) - dR @ moved.mean(axis=0))
            if abs(theta) < 1e-4:
                break
        d, _ = tree.query(old @ R.T + t)
        fit = float(np.mean(d <= fit_m))
        if fit > best_fit:
            best_fit = fit
            best = np.eye(4)
            best[:3, :3], best[:3, 3] = R, t
    return best if best_fit >= min_fitness else shift


def _move_indexes(view_dataset, indexes, T: np.ndarray) -> tuple[list[int], list[int]]:
    """(old, new) voxel index pairs, row for row, for the voxels that stay on
    the grid after moving by T: the index must be within the grid's voxel
    count and map back to the moved point (a y or z overflow wraps)."""
    idx = np.asarray(indexes, dtype=np.int64)
    if len(idx) == 0:
        return [], []
    res = float(view_dataset.resolution)
    pts = view_dataset.index_to_point(idx) + res / 2          # voxel centres
    moved = pts @ T[:3, :3].T + T[:3, 3]
    out = np.asarray(view_dataset.point_to_index(moved), dtype=np.int64)
    back = view_dataset.index_to_point(out) + res / 2
    on_grid = np.all(np.abs(back - moved) <= res, axis=1) & (out >= 0)
    if getattr(view_dataset, "voxel_num", None) is not None:
        on_grid &= out < int(np.prod(np.asarray(view_dataset.voxel_num, dtype=np.int64)))
    return idx[on_grid].tolist(), out[on_grid].tolist()


def transform_indexes(view_dataset, indexes, T: np.ndarray) -> list[int]:
    """Voxel indexes moved by T on the same grid, without duplicates."""
    return list(dict.fromkeys(_move_indexes(view_dataset, indexes, T)[1]))


# ─── R2-R4: what happens to the objects a change touches ───

def plan_status_update(history_graph, status: dict, removed_ids) -> dict:
    """Walks the memory tree below every removed and moved object and decides
    for each descendant (R2-R4):

      remove   a deferred part of a removed object (with its own subtree)
      carry    {id: moved ancestor}: deferred descendants of a moved object
               that sit on deferred (or carried) objects all the way up to it
      stale    {id: last parent}: deferred non-part descendants of a removed
               object (parts of a stale object are attached to it again)
      replace  objects marked stale or carried in an earlier visit that are
               observed now: their nodes are taken out and placed again

    A descendant that was observed (present / moved / added) is left alone:
    the evidence of where it is wins over its old support."""
    removed_ids = set(removed_ids)
    moved_ids = {cid for cid, s in status.items() if s == "moved"}
    remove, carry, stale = set(), {}, {}

    def observed(cid):
        return status.get(cid, "added") in OBSERVED

    def walk(node, root_change: str, root_id: str):
        for child in node.children.values():
            cid = child.node_id
            if cid in removed_ids or observed(cid):
                continue  # decided by its own evidence
            if child.is_part and root_change == "removed":
                if node.node_id in removed_ids:    # a part of the removed object itself goes with it
                    stack = [child]
                    while stack:
                        n = stack.pop()
                        remove.add(n.node_id)
                        stack.extend(n.children.values())
                # a part of a stale object is attached again to what it touches (its stale object)
                continue
            if root_change == "moved":
                carry[cid] = root_id
            else:
                stale[cid] = node.node_id
            walk(child, root_change, root_id)

    for cid in removed_ids:
        node = history_graph.object_nodes.get(cid)
        if node is not None:
            walk(node, "removed", cid)
    for cid in moved_ids:
        node = history_graph.object_nodes.get(cid)
        if node is not None:
            walk(node, "moved", cid)

    previous = getattr(history_graph, "object_status", {}) or {}
    replace = {cid for cid, s in previous.items()
               if s in ("stale", "carried") and observed(cid) and cid in history_graph.object_nodes
               and cid not in removed_ids | moved_ids}
    return {"remove": remove, "carry": carry, "stale": stale, "replace": replace}


def apply_carry(objects: list[dict], carry: dict, moves: dict, view_dataset) -> list[str]:
    """R4 on the instance objects (in place): each carried object's voxels
    get its moved ancestor's transform from `moves`, and their colours move
    with them in view_dataset's map. Returns the ids that were carried."""
    by_id = {o["class_id"]: o for o in objects}
    colours = getattr(view_dataset, "indexes_colors_mapping_dict", None)
    done = []
    for cid, ancestor in carry.items():
        obj, T = by_id.get(cid), moves.get(ancestor)
        if obj is None or T is None:
            continue
        old_all = np.asarray(obj["indexes"], dtype=np.int64).tolist()
        old, new = _move_indexes(view_dataset, old_all, np.asarray(T))
        if not new:
            continue
        if colours is not None:
            cols = [colours.get(i) for i in old]
            for i in old_all:                # the object leaves its old place
                colours.pop(i, None)
            for i, c in zip(new, cols):
                if c is not None:
                    colours[i] = c
        obj["indexes"] = list(dict.fromkeys(new))
        obj["pose_version"] = int(obj.get("pose_version", 0)) + 1
        done.append(cid)
    return done


# ─── R6: ids never reused ───

def retired_ids(scene_graph) -> set[str]:
    """Ids of objects removed in earlier updates. Pass them to renumber()
    together with the memory's ids, so a new object never takes one."""
    return set(getattr(scene_graph, "retired_ids", ()) or ())
