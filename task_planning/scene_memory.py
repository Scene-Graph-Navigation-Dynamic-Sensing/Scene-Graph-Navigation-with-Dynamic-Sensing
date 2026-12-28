"""Builds the "Room JSON" (task_planning/prompts.py's expected input shape)
from a loaded scene graph: every node with children becomes a receptacle
entry keyed by node_id, listing its DIRECT contents only. A receptacle
nested inside another (e.g. a shelf on a desk) still gets its own top-level
entry, so the LLM can look further into it if needed.

With `with_relations` (the default) each listed object also carries:
  relation  how it rests in its receptacle: "on", "inside", "belongs" (a part
            of it) or "support unknown"
  also      its side relations as phrases with ids, e.g. "next to lamp_0
            (lamp)", "attached to wall_1 (wall)", "above sink_0 (sink)"
  status    "stale" when it was not seen since its support moved, with
            last_seen_on: where to look
Without it the JSON is exactly the earlier names-only shape, the baseline of
the grounding experiment (evaluation/grounding/).
"""
from __future__ import annotations

RELATION_NAMES = {"on": "on", "inside": "inside", "belong": "belongs", "belongs": "belongs",
                  None: "support unknown", "unknown": "support unknown"}


def graph_edges(scene_graph) -> dict:
    """The parts of a SceneGraph the room JSON needs, as plain data."""
    classes, tree = {}, []
    queue = [scene_graph.root]
    classes[scene_graph.root.node_id] = scene_graph.root.node_class
    while queue:
        node = queue.pop(0)
        for child in node.children.values():
            classes[child.node_id] = child.node_class
            tree.append((child.node_id, node.node_id, getattr(child, "parent_relation", None)))
            queue.append(child)
    for w in getattr(scene_graph, "walls", []) or []:
        classes.setdefault(w["id"], "wall")
    side = [(e["a"], "next to", e["b"]) for e in getattr(scene_graph, "next_to", []) or []]
    if getattr(scene_graph, "side_source", None) == "relate_anything_3d":
        side = []       # side relations from RelateAnything3D only (relations_3d/scene_edges.py, mode ra3d)
    side += [(e["subject"], e["predicate"], e["object"]) for e in getattr(scene_graph, "relations", []) or []]
    return {"root": scene_graph.root.node_id, "classes": classes, "tree": tree, "side": side,
            "status": dict(getattr(scene_graph, "object_status", {}) or {}),
            "last_parent": dict(getattr(scene_graph, "last_parent", {}) or {})}


def room_json_from_edges(root: str, classes: dict, tree: list, side: list = (), status: dict | None = None,
                         last_parent: dict | None = None, with_relations: bool = True) -> dict:
    """tree: (child, parent, relation) in parent-before-child order; side:
    (subject, predicate, object), "next to" read both ways."""
    status, last_parent = status or {}, last_parent or {}
    also: dict[str, list[str]] = {}
    if with_relations:
        for s, p, o in side:
            also.setdefault(s, []).append(f"{p} {o} ({classes.get(o, '?')})")
            if p == "next to":
                also.setdefault(o, []).append(f"next to {s} ({classes.get(s, '?')})")
    room: dict[str, dict] = {}
    for child, parent, relation in tree:
        entry = {"id": child, "class": classes.get(child, "?")}
        if with_relations:
            entry["relation"] = RELATION_NAMES.get(relation, relation)
            if also.get(child):
                entry["also"] = also[child]
            if status.get(child) == "stale":
                entry["status"] = "stale"
                if child in last_parent:
                    entry["last_seen_on"] = last_parent[child]
        room.setdefault(parent, {"class": classes.get(parent, "?"), "contains": []})["contains"].append(entry)
    if root in room:   # the root first, as before
        room = {root: room.pop(root), **room}
    return room


def build_room_json(scene_graph, with_relations: bool = True) -> dict:
    e = graph_edges(scene_graph)
    room = room_json_from_edges(e["root"], e["classes"], e["tree"], e["side"], e["status"], e["last_parent"],
                                with_relations=with_relations)
    if with_relations and getattr(scene_graph, "place_history_enabled", False):
        history = getattr(scene_graph, "place_history", {})
        for container in room.values():
            for item in container["contains"]:
                events = history.get(item["id"])
                if events and events[-1]["previous"]:
                    item["previous_place"] = events[-1]["previous"]
    return room
