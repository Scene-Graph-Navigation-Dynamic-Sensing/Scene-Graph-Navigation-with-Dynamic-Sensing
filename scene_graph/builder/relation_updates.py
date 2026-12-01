"""Keeps object relations right when the scene changes: the rules of
docs/relation_updates_design.md (R2, R3, R5, R6).

All update methods (DoVSG baseline, co-visibility gate, live gate,
Dynamic_Attention) end in scripts/update_scene_graph.update_scene_graph().
That function calls plan_status_update() from here when the caller knows each
object's status; the DoVSG baseline does not, and behaves exactly as before.

The robot only navigates: the scene changes between visits (people move
things), never during a task. So an object the new video did not observe is
not guessed into a new place; it is marked stale, and the robot looks again
when it needs it.

Statuses (the co-visibility gate's labels):
  present   seen in place          moved     seen elsewhere (id kept)
  removed   seen gone              deferred  not observed well enough
  added     new this visit (not in the status dict; anything unlisted counts as observed)

R2  A deferred part ("belong") of a removed object is removed with it.
R3  Stale: a deferred object whose support (any ancestor) was removed or
    moved. It is kept, placed under the root with relation "unknown",
    remembers `last_parent` (where to look again), and gets no side edges
    ("next to", "attached to", "above", "leaning against"). It is placed
    again by geometry once a visit observes it.
R5  Walls persist across updates: see match_walls().
R6  Ids of removed objects are retired and never given to a new object.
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
    for each deferred descendant (R2, R3):

      remove   a deferred part of a removed object (with its own subtree)
      stale    {id: last parent}: every other deferred descendant of a removed
               or moved object
      replace  objects stale since an earlier visit that are observed now
               (seen_again)

    A descendant that was observed (present / moved / added) is left alone:
    the evidence of where it is wins over its old support."""
    taken_out = set(removed_ids)               # callers pass removed + moved ids
    moved_ids = {cid for cid, s in status.items() if s == "moved"}
    removed_ids = taken_out - moved_ids
    remove, stale = set(), {}

    def observed(cid):
        return status.get(cid, "added") in OBSERVED

    def walk(node, removed: bool):
        for child in node.children.values():
            cid = child.node_id
            if cid in removed_ids or observed(cid):
                continue  # decided by its own evidence
            if child.is_part and removed and node.node_id in removed_ids:
                stack = [child]           # a part of the removed object itself goes with it
                while stack:
                    n = stack.pop()
                    remove.add(n.node_id)
                    stack.extend(n.children.values())
                continue
            stale[cid] = node.node_id
            walk(child, removed)

    for cid in removed_ids:
        node = history_graph.object_nodes.get(cid)
        if node is not None:
            walk(node, True)
    for cid in moved_ids:
        node = history_graph.object_nodes.get(cid)
        if node is not None:
            walk(node, False)

    replace = seen_again(history_graph, status) - removed_ids - moved_ids
    return {"remove": remove, "stale": stale, "replace": replace}


# ─── R6: ids never reused ───

def retired_ids(scene_graph) -> set[str]:
    """Ids of objects removed in earlier updates. Pass them to renumber()
    together with the memory's ids, so a new object never takes one."""
    return set(getattr(scene_graph, "retired_ids", ()) or ())
