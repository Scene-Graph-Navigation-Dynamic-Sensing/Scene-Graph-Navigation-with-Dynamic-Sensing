"""Keeps object relations right when the scene changes: the rules of
docs/relation_updates_design.md (R2, R3, R5, R6).

All update methods (DoVSG baseline, co-visibility gate, live gate,
Dynamic_Attention) end in scripts/update_scene_graph.update_scene_graph().
That function calls plan_status_update() from here when the caller knows each
object's status; the DoVSG baseline does not, and behaves exactly as before.

The robot only navigates: the scene changes between visits (people move
things), never during a task. An object the new video did not observe is
judged by what happened to its support, and marked so the robot knows it was
inferred, not seen.

Statuses (the co-visibility gate's labels):
  present   seen in place          moved     seen elsewhere (id kept)
  removed   seen gone              deferred  not observed well enough
  added     new this visit (not in the status dict; anything unlisted counts as observed)

A support and everything on it (its subtree) is one group. Things cannot
float, and what stands on a table usually moves with it:

R2  Removed with the support (inferred): an object not observed this visit
    whose support (any ancestor) was removed is removed with it: dropped from
    the graph and the map, its id retired. Parts too. Logged as "inferred",
    and the dynamism model learns nothing from it.
R3  Stale: an object not observed this visit whose support (any ancestor)
    moved. The co-visibility gate first tries to match it to a new detection
    on the support's new place (decide._group_moves); this is what is left.
    It cannot still be at the old place, so its voxels are shifted with the
    support (the support's centroid shift), it is placed under the root with
    relation "unknown", remembers `last_parent` (look there), and gets no
    side edges ("next to", "attached to", "above", "leaning against"). A
    later visit tests it at that place and places it again once observed.
R5  Walls persist across updates: see match_walls().
R6  Ids of removed objects are retired and never given to a new object.

An object observed this visit is always decided by its own evidence.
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


# ─── R2, R3: what happens to the objects a change touches ───

def seen_again(history_graph, status: dict) -> set[str]:
    """Objects marked stale in an earlier visit that this visit observed: their
    nodes are taken out and placed again by geometry."""
    previous = getattr(history_graph, "object_status", {}) or {}
    return {cid for cid, s in previous.items()
            if s == "stale" and status.get(cid, "added") in OBSERVED and cid in history_graph.object_nodes}


def plan_status_update(history_graph, status: dict, removed_ids) -> dict:
    """Walks the memory tree below every removed and moved object and decides
    for each descendant not observed this visit (R2, R3):

      remove     removed with its removed support (with its own subtree)
      inferred   the part of `remove` that is not a part of a removed object
                 itself ("belong"): removed by inference, not by evidence
      stale      {id: last parent}: below a moved support
      shift_with {id: moved ancestor}: whose move its voxels follow
      replace    objects stale since an earlier visit that are observed now
                 (seen_again)

    A descendant that was observed (present / moved / added) is left alone,
    and so is what lies below it: the evidence of where it is wins."""
    taken_out = set(removed_ids)               # callers pass removed + moved ids
    moved_ids = {cid for cid, s in status.items() if s == "moved"}
    removed_ids = taken_out - moved_ids
    remove, inferred, stale, shift_with = set(), set(), {}, {}

    def observed(cid):
        return status.get(cid, "added") in OBSERVED

    def walk(node, root_id: str, removed: bool):
        for child in node.children.values():
            cid = child.node_id
            if cid in taken_out or observed(cid):
                if removed and status.get(cid) == "present" and node.node_id in removed_ids:
                    logger.warning(f"[relations] {cid} is seen in place on removed {node.node_id}: "
                                   "the removal of its support may be wrong")
                continue  # decided by its own evidence
            if removed:
                remove.add(cid)
                if not (child.is_part and node.node_id in removed_ids):
                    inferred.add(cid)
            else:
                stale[cid] = node.node_id
                shift_with[cid] = root_id
            walk(child, root_id, removed)

    for cid in removed_ids:
        node = history_graph.object_nodes.get(cid)
        if node is not None:
            walk(node, cid, True)
    for cid in moved_ids:
        node = history_graph.object_nodes.get(cid)
        if node is not None:
            walk(node, cid, False)

    replace = seen_again(history_graph, status) - removed_ids - moved_ids
    return {"remove": remove, "inferred": inferred, "stale": stale, "shift_with": shift_with,
            "replace": replace}


def shift_objects(objects: list[dict], shift_with: dict, shifts: dict, view_dataset) -> list[str]:
    """R3 on the instance objects (in place): each object in `shift_with` is
    moved by its moved ancestor's shift (`shifts`: id -> xyz), voxels and
    their colours, so it is not left floating at a place it cannot be.
    Voxels that would leave the grid are dropped. Returns the ids shifted."""
    by_id = {o["class_id"]: o for o in objects}
    colours = getattr(view_dataset, "indexes_colors_mapping_dict", None)
    res = float(view_dataset.resolution)
    size = getattr(view_dataset, "voxel_num", None)
    done = []
    for cid, ancestor in shift_with.items():
        obj, d = by_id.get(cid), shifts.get(ancestor)
        if obj is None or d is None or not len(obj["indexes"]):
            continue
        old = np.asarray(obj["indexes"], dtype=np.int64)
        pts = view_dataset.index_to_point(old) + res / 2 + np.asarray(d, dtype=np.float64)
        new = np.asarray(view_dataset.point_to_index(pts), dtype=np.int64)
        ok = np.all(np.abs(view_dataset.index_to_point(new) + res / 2 - pts) <= res, axis=1) & (new >= 0)
        if size is not None:
            ok &= new < int(np.prod(np.asarray(size, dtype=np.int64)))
        if not ok.any():
            continue
        if colours is not None:
            cols = [colours.get(int(i)) for i in old]
            for i in old.tolist():
                colours.pop(i, None)
            for i, c, keep in zip(new.tolist(), cols, ok):
                if keep and c is not None:
                    colours[i] = c
        obj["indexes"] = list(dict.fromkeys(new[ok].tolist()))
        done.append(cid)
    return done


def drop_voxels(objects: list[dict], ids, view_dataset) -> None:
    """Takes the voxels of the objects `ids` out of view_dataset's map (R2)."""
    colours = getattr(view_dataset, "indexes_colors_mapping_dict", None)
    if colours is None:
        return
    for o in objects:
        if o["class_id"] in ids:
            for i in o["indexes"]:
                colours.pop(int(i), None)


# ─── R6: ids never reused ───

def retired_ids(scene_graph) -> set[str]:
    """Ids of objects removed in earlier updates. Pass them to renumber()
    together with the memory's ids, so a new object never takes one."""
    return set(getattr(scene_graph, "retired_ids", ()) or ())
