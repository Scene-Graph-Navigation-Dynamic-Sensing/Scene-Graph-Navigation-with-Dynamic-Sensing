"""RelateAnything3D edges in the pipeline's scene graph (config `tracking3d.relations`).

The relation stage (stage.py) scores pairs of 3D-tracker tracks in every mapping frame and pools them into
track edges: (track, on / in / mounted_on / near, track or floor / ceiling / wall). Here those edges become edges
between graph nodes:

  track       -> the graph objects whose detections carried that track id (resolved through the tracker's merges)
  floor       -> the graph's root (floor_0)
  wall        -> the geometric wall (graph.walls, extra_relations.find_walls) whose plane matches the
                 RelateAnything3D wall plane (axis-aligned, structure.py) within `wall_match_m`; unmatched walls
                 are dropped
  ceiling     -> dropped (the graph has no ceiling node)

Predicates are renamed to the graph's own: on -> "on", in -> "inside", mounted_on -> "attached to",
near -> "next to". An object keeps one "on" / "inside" parent and one "attached to" anchor (the best score), as
the relation stage does per track.

The support tree (on / inside / belongs, dovsg_relations.py) is not changed. `mode` decides the side relations
(graph.relations, which the planner's room JSON lists as "also"):

  ra3d    only RelateAnything3D's edges; the geometric ones stay in graph.relations_geometric for comparison,
          and the geometric "next to" (graph.next_to, which change detection also uses) is left out of the
          room JSON (graph.side_source)
  both    the geometric edges and RelateAnything3D's, without duplicates

In a scene update (scripts/update_scene_graph.py), the edges between objects the update did not change are kept;
objects it changed (moved, added, removed, placed again) get the geometric edges of the rebuild, since the relation
stage runs only during mapping.
"""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

SOURCE = "relate_anything_3d"
PREDICATES = {"on": "on", "in": "inside", "mounted_on": "attached to", "near": "next to"}
ONE_PER_SUBJECT = ({"on", "inside"}, {"attached to"})


def _wall_match(planes: dict, walls: list, max_m: float) -> dict:
    """RelateAnything3D wall id -> graph wall id. planes: {id: (direction, offset)}, direction 0..3 = normal
    +x, +y, -x, -y (structure.py), the wall at x = offset (even) or y = offset (odd); walls: graph.walls
    ({id, normal, offset}: normal . p + offset = 0)."""
    out = {}
    for sid, (direction, off) in planes.items():
        axis = int(direction) % 2
        best, best_d = None, max_m
        for w in walls:
            n = np.asarray(w["normal"], float)
            if abs(n[axis]) < 0.9:
                continue
            d = abs(-float(w["offset"]) / n[axis] - float(off))
            if d <= best_d:
                best, best_d = w["id"], d
        if best is not None:
            out[sid] = best
    return out


def graph_edges(track_edges: list[dict], objects: list[dict], resolve, node_ids, root_id: str,
                planes: dict, walls: list, wall_match_m: float = 0.25) -> tuple[list[dict], dict]:
    """track_edges: RelationStage.edges(); objects: the graph's instance objects (track_ids per detection);
    node_ids: ids of the graph's nodes. Returns (edges, stats)."""
    from .structure import CEILING, FLOOR

    by_track: dict[int, set] = {}
    for o in objects:
        if o["class_id"] not in node_ids:
            continue
        for t in o.get("track_ids") or []:
            if t >= 0:
                by_track.setdefault(int(resolve(int(t))), set()).add(o["class_id"])
    wall_of = _wall_match(planes, walls, wall_match_m)
    stats = {"track_edges": len(track_edges), "unmapped_track": 0, "unmatched_wall": 0, "ceiling": 0}

    def nodes(i: int) -> list:
        if i == FLOOR:
            return [root_id]
        if i == CEILING:
            stats["ceiling"] += 1
            return []
        if i > CEILING:
            if i not in wall_of:
                stats["unmatched_wall"] += 1
                return []
            return [wall_of[i]]
        found = sorted(by_track.get(int(i), ()))
        if not found:
            stats["unmapped_track"] += 1
        return found

    best: dict[tuple, float] = {}
    for e in track_edges:
        p = PREDICATES.get(e["relation"])
        if p is None:
            continue
        for s in nodes(int(e["subject"])):
            if s == root_id:
                continue
            for o in nodes(int(e["object"])):
                if o == s:
                    continue
                key = (s, p, o) if p != "next to" else (min(s, o), p, max(s, o))
                best[key] = max(best.get(key, 0.0), float(e["score"]))
    for group in ONE_PER_SUBJECT:            # one parent / one anchor per object
        top: dict[str, tuple] = {}
        for (s, p, o), sc in best.items():
            if p in group and (s not in top or sc > top[s][1]):
                top[s] = ((s, p, o), sc)
        keep = {k for k, _ in top.values()}
        best = {k: v for k, v in best.items() if k[1] not in group or k in keep}
    edges = [{"subject": s, "predicate": p, "object": o, "score": round(sc, 4), "kind": "spatial",
              "source": SOURCE, "status": "current"} for (s, p, o), sc in sorted(best.items())]
    counts: dict[str, int] = {}
    for e in edges:
        counts[e["predicate"]] = counts.get(e["predicate"], 0) + 1
    stats.update(edges=len(edges), by_predicate=counts, walls_matched=len(wall_of), walls_found=len(planes))
    return edges, stats


def apply(graph, edges: list[dict], mode: str) -> None:
    """Put the edges into graph.relations (see the module docstring for `mode`)."""
    geometric = [e for e in (getattr(graph, "relations", None) or []) if e.get("source") != SOURCE]
    if mode == "ra3d":
        graph.relations_geometric = geometric
        graph.relations = list(edges)
        graph.side_source = SOURCE
    elif mode == "both":
        have = {(e["subject"], e["predicate"], e["object"]) for e in geometric}
        graph.relations = geometric + [e for e in edges if (e["subject"], e["predicate"], e["object"]) not in have]
        graph.side_source = "both"
    else:
        raise ValueError(f"tracking3d.relations.mode: {mode!r} (ra3d or both)")
    graph.relations3d_mode = mode


def carry_over(history_graph, graph, changed: set) -> None:
    """After a scene update rebuilt `graph` (geometric side relations): keep the memory's RelateAnything3D edges
    between objects the update did not change; the changed objects keep the rebuild's geometric edges."""
    mode = getattr(history_graph, "relations3d_mode", None)
    if mode is None:
        return
    present = set(graph.object_nodes) | {w["id"] for w in getattr(graph, "walls", []) or []}
    old = [e for e in (getattr(history_graph, "relations", None) or []) if e.get("source") == SOURCE
           and e["subject"] not in changed and e["object"] not in changed
           and e["subject"] in present and e["object"] in present]
    geometric = list(getattr(graph, "relations", None) or [])
    if mode == "ra3d":
        fresh = [e for e in geometric if e["subject"] in changed or e["object"] in changed]
        fresh += [{"subject": e["a"], "predicate": "next to", "object": e["b"], "kind": "spatial", "source": "geometry",
                   "status": "current"} for e in getattr(graph, "next_to", []) or []
                  if e["a"] in changed or e["b"] in changed]
        graph.relations_geometric = geometric
        graph.relations = old + fresh
        graph.side_source = SOURCE
    else:
        have = {(e["subject"], e["predicate"], e["object"]) for e in geometric}
        graph.relations = geometric + [e for e in old if (e["subject"], e["predicate"], e["object"]) not in have]
        graph.side_source = "both"
    graph.relations3d_mode = mode
    logger.info(f"[relations3d] update: kept {len(old)} RelateAnything3D edge(s); changed objects "
                f"{sorted(changed) or 'none'} take the geometric edges")
