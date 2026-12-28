"""Past locations are evidence for identification, never current graph edges."""
from math import dist, isfinite


MIN_MOVE_M = 0.10


def previous_context(graph, key):
    node = graph.object_nodes.get(key)
    context = {}
    if node and node.parent:
        context.update(support=node.parent.node_id, relation=node.parent_relation)
    side = []
    for edge in getattr(graph, "next_to", None) or []:
        a, b = edge["a"], edge["b"]
        if key in (a, b):
            side.append("next to " + (b if key == a else a))
    for edge in getattr(graph, "relations", None) or []:
        if edge.get("status", "current") != "current":
            continue
        if edge["subject"] == key:
            side.append(f"{edge['predicate']} {edge['object']}")
        elif edge["object"] == key and edge["predicate"] == "next to":
            side.append("next to " + edge["subject"])
    if side:
        context["also"] = list(dict.fromkeys(side))
    return context


def record_move(graph, key, old, new, context, source):
    if not getattr(graph, "place_history_enabled", False) or old is None or new is None:
        return
    start, end = ([float(x) for x in point] for point in (old, new))
    if len(start) != 3 or len(end) != 3 or not all(map(isfinite, start + end)):
        return
    # A verifier often refines a centroid just estimated by change detection.
    # Keep the last distinct place visible to the planner across those refinements.
    if dist(start, end) < MIN_MOVE_M:
        return
    if not hasattr(graph, "place_history"):
        graph.place_history = {}
    graph.place_history.setdefault(key, []).append(
        {"from": start, "to": end, "previous": context, "source": source})


def record_detected_moves(before, graph, objects, status, settings):
    graph.place_history_enabled = settings.get("place_history", False)
    if graph.place_history_enabled and status:
        for obj in objects:
            key = obj["class_id"]
            if status.get(key) == "moved" and key in before.object_nodes and key in graph.object_nodes:
                record_move(graph, key, obj.get("moved_from"), obj.get("moved_to"),
                            previous_context(before, key), "change_detection")


def invalidate_edges(graph, changed):
    """Remove both directions, including cached geometry and retired duplicate nodes."""
    for name, a, b in (("next_to", "a", "b"), ("relations", "subject", "object"),
                       ("relations_geometric", "subject", "object")):
        edges = getattr(graph, name, None)
        if edges:
            setattr(graph, name, [e for e in edges if e[a] not in changed and e[b] not in changed])
    for key in changed:
        for name in ("object_status", "last_parent"):
            (getattr(graph, name, None) or {}).pop(key, None)
