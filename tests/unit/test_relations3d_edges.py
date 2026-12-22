"""relations_3d/scene_edges.py: track edges -> graph edges, the modes, the update carry-over; the room JSON."""
from types import SimpleNamespace

from relations_3d import scene_edges
from relations_3d.structure import CEILING, FLOOR, WALL0
from task_planning.scene_memory import graph_edges as room_edges


def _graph(ids, relations=(), next_to=(), walls=()):
    root = SimpleNamespace(node_id="floor_0", node_class="floor", children={})
    nodes = {"floor_0": root}
    for i in ids:
        n = SimpleNamespace(node_id=i, node_class=i.split("_")[0], children={}, parent=root, parent_relation="on")
        root.children[i] = n
        nodes[i] = n
    return SimpleNamespace(root=root, object_nodes=nodes, relations=list(relations), next_to=list(next_to),
                           walls=list(walls))


OBJECTS = [{"class_id": "vase_0", "track_ids": [3, 3, -1]}, {"class_id": "table_0", "track_ids": [7]},
           {"class_id": "painting_0", "track_ids": [9]}, {"class_id": "lamp_0", "track_ids": [11, 12]}]
WALLS = [{"id": "wall_0", "normal": [1.0, 0.0, 0.0], "offset": -2.0, "points": []}]     # x = 2


def _edge(s, r, o, sc=0.9):
    return {"subject": s, "relation": r, "object": o, "score": sc}


def test_graph_edges_maps_tracks_floor_and_walls():
    track = [_edge(3, "on", 7), _edge(7, "on", FLOOR), _edge(9, "mounted_on", WALL0), _edge(11, "near", 7),
             _edge(12, "near", 7, 0.95), _edge(3, "on", CEILING), _edge(99, "on", 7), _edge(9, "mounted_on", WALL0 + 1)]
    planes = {WALL0: (2, 2.1), WALL0 + 1: (3, 5.0)}         # directions -x and -y (structure.py: 0..3)
    edges, stats = scene_edges.graph_edges(track, OBJECTS, lambda t: t, {"vase_0", "table_0", "painting_0", "lamp_0"},
                                           "floor_0", planes, WALLS)
    got = {(e["subject"], e["predicate"], e["object"]): e["score"] for e in edges}
    assert got == {("vase_0", "on", "table_0"): 0.9, ("table_0", "on", "floor_0"): 0.9,
                   ("painting_0", "attached to", "wall_0"): 0.9, ("lamp_0", "next to", "table_0"): 0.95}
    assert all(e["source"] == scene_edges.SOURCE for e in edges)
    assert stats["unmapped_track"] == 1 and stats["unmatched_wall"] == 1 and stats["ceiling"] == 1


def test_one_parent_per_object():
    objects = [{"class_id": "cup_0", "track_ids": [1, 2]}, {"class_id": "table_0", "track_ids": [5]},
               {"class_id": "shelf_0", "track_ids": [6]}]
    track = [_edge(1, "on", 5, 0.8), _edge(2, "in", 6, 0.9)]
    edges, _ = scene_edges.graph_edges(track, objects, lambda t: t, {"cup_0", "table_0", "shelf_0"}, "floor_0", {}, [])
    assert [(e["subject"], e["predicate"], e["object"]) for e in edges] == [("cup_0", "inside", "shelf_0")]


def test_apply_modes_and_room_json():
    geo = [{"subject": "painting_0", "predicate": "attached to", "object": "wall_0", "source": "geometry"}]
    ra = [{"subject": "vase_0", "predicate": "on", "object": "table_0", "source": scene_edges.SOURCE},
          {"subject": "painting_0", "predicate": "attached to", "object": "wall_0", "source": scene_edges.SOURCE}]
    g = _graph(["vase_0", "table_0", "painting_0"], geo, [{"a": "table_0", "b": "vase_0", "gap_m": 0.1}], WALLS)
    scene_edges.apply(g, ra, "ra3d")
    assert g.relations == ra and g.relations_geometric == geo
    assert set(room_edges(g)["side"]) == {("vase_0", "on", "table_0"), ("painting_0", "attached to", "wall_0")}
    g = _graph(["vase_0", "table_0", "painting_0"], geo, [{"a": "table_0", "b": "vase_0", "gap_m": 0.1}], WALLS)
    scene_edges.apply(g, ra, "both")
    assert len(g.relations) == 2 and ("table_0", "next to", "vase_0") in room_edges(g)["side"]


def test_carry_over_keeps_unchanged_edges():
    ra = [{"subject": "vase_0", "predicate": "on", "object": "table_0", "source": scene_edges.SOURCE},
          {"subject": "lamp_0", "predicate": "next to", "object": "table_0", "source": scene_edges.SOURCE}]
    old = _graph(["vase_0", "table_0", "lamp_0"], walls=WALLS)
    scene_edges.apply(old, ra, "ra3d")
    new = _graph(["vase_0", "table_0", "lamp_0"],
                 [{"subject": "vase_0", "predicate": "above", "object": "table_0", "source": "geometry"},
                  {"subject": "painting_0", "predicate": "attached to", "object": "wall_0", "source": "geometry"}],
                 [{"a": "lamp_0", "b": "vase_0", "gap_m": 0.1}], WALLS)
    scene_edges.carry_over(old, new, {"vase_0"})
    got = {(e["subject"], e["predicate"], e["object"]) for e in new.relations}
    assert got == {("lamp_0", "next to", "table_0"), ("vase_0", "above", "table_0"), ("lamp_0", "next to", "vase_0")}
    assert new.relations3d_mode == "ra3d" and new.side_source == scene_edges.SOURCE


def test_carry_over_without_ra3d_memory_changes_nothing():
    old, new = _graph(["a_0"]), _graph(["a_0"], [{"subject": "a_0", "predicate": "above", "object": "b_0"}])
    scene_edges.carry_over(old, new, set())
    assert new.relations == [{"subject": "a_0", "predicate": "above", "object": "b_0"}]
