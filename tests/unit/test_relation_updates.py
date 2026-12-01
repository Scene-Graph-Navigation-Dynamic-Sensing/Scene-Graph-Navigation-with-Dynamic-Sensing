"""Relations through scene changes (scene_graph/builder/relation_updates.py,
docs/relation_updates_design.md): persistent walls, a support and what is on
it as one group (removed with it, shifted with it), stale objects, retired ids. Minimal stand-ins for DoVSG's graph, so it
runs without the vendored Scene-Graph-Generation checkout."""
import numpy as np
from shapely.geometry import MultiPoint

from scene_graph.builder.extra_relations import build_extra_relations
from scene_graph.builder.dovsg_relations import compute_next_to
from scene_graph.builder.relation_updates import (drop_voxels, match_walls, plan_status_update, retired_ids,
                                                  seen_again, shift_objects)

ROOT = "floor_0"


class _Node:
    def __init__(self, node_id, parent=None, relation=None, is_part=False):
        self.node_id, self.parent, self.parent_relation, self.is_part = node_id, parent, relation, is_part
        self.children = {}
        if parent is not None:
            parent.children[node_id] = self


class _Graph:
    def __init__(self):
        self.root = _Node(ROOT)
        self.object_nodes = {ROOT: self.root}

    def add(self, node_id, parent_id, relation="on", is_part=False):
        self.object_nodes[node_id] = _Node(node_id, self.object_nodes[parent_id], relation, is_part)
        return self


class _Grid:
    """index <-> point on a 0.1 m grid of 50 x 50 x 50 voxels from the origin."""
    resolution = 0.1
    voxel_num = (50, 50, 50)

    def __init__(self, colours=None):
        self.indexes_colors_mapping_dict = dict(colours or {})

    def index_to_point(self, idx):
        idx = np.asarray(idx)
        return np.stack([idx // 2500, (idx // 50) % 50, idx % 50], axis=-1) * self.resolution

    def point_to_index(self, pts):
        v = np.floor(np.asarray(pts) / self.resolution + 1e-9).astype(np.int64)
        return v[..., 0] * 2500 + v[..., 1] * 50 + v[..., 2]


def _vox(x, y, z):
    return x * 2500 + y * 50 + z


def _wall(id_, normal, offset):
    return {"id": id_, "normal": list(normal), "offset": offset, "points": np.zeros((0, 3))}


# ─── R5 walls ───

def test_walls_keep_their_ids_when_found_again():
    old = [_wall("wall_0", (1, 0, 0), 0.0), _wall("wall_1", (0, 1, 0), -4.0)]
    found = [_wall("wall_0", (0, -1, 0), 4.03),          # wall_1 with the sign flipped, 3 cm off
             _wall("wall_1", (0.999, 0.04, 0), 0.02),     # wall_0, 2 deg turned
             _wall("wall_2", (1, 0, 0), -3.0)]            # a new wall 3 m away, parallel to wall_0
    out = {w["id"]: w for w in match_walls(old, found)}
    assert set(out) == {"wall_0", "wall_1", "wall_2"}
    assert out["wall_1"]["offset"] == 4.03 and out["wall_0"]["offset"] == 0.02
    assert out["wall_2"]["offset"] == -3.0


def test_a_wall_not_found_again_is_kept():
    old = [_wall("wall_0", (1, 0, 0), 0.0), _wall("wall_1", (0, 1, 0), -4.0)]
    out = match_walls(old, [_wall("wall_0", (1, 0, 0), 0.01)])
    assert [w["id"] for w in out] == ["wall_0", "wall_1"]


def test_update_keeps_the_memory_walls_without_ransac():
    graph = _Graph().add("cup_0", ROOT)
    graph.walls = [_wall("wall_7", (1, 0, 0), 0.0)]
    pts = np.random.default_rng(0).uniform(0, 0.1, (50, 3)) + [2, 2, 0]
    mapping = {"cup_0": {"alpha_shape": MultiPoint(pts[:, :2]).convex_hull, "lower_z": 0.0,
                         "base_z": 0.0, "upper_z": 0.1}}
    scene = np.random.default_rng(1).uniform(0, 4, (5000, 3))   # would give other planes if searched
    build_extra_relations(graph, mapping, {"cup_0": pts}, scene, {"enabled": True},
                          stand_floor_threshold=0.15, alpha_shape_overleaf_rate_threshold=0.1,
                          support_max_gap_m=0.1)
    assert [w["id"] for w in graph.walls] == ["wall_7"]


# ─── R2, R3 who is stale or removed ───

def _room():
    """table_0 { cup_0 { spoon_0 } }, tray_0 { mug_0 }, cabinet_0 { handle_0 (part) },
    box_0 (on table_0) { lid_0 (part) }."""
    g = _Graph()
    g.add("table_0", ROOT).add("cup_0", "table_0").add("spoon_0", "cup_0", "inside")
    g.add("box_0", "table_0").add("lid_0", "box_0", "belong", is_part=True)
    g.add("tray_0", ROOT).add("mug_0", "tray_0")
    g.add("cabinet_0", ROOT).add("handle_0", "cabinet_0", "belong", is_part=True)
    return g


def test_objects_on_a_removed_support_that_were_not_seen_go_with_it():
    status = {"table_0": "removed", "cup_0": "deferred", "spoon_0": "deferred",
              "box_0": "deferred", "lid_0": "deferred"}
    plan = plan_status_update(_room(), status, ["table_0"])
    assert plan["remove"] == {"cup_0", "spoon_0", "box_0", "lid_0"}
    assert plan["inferred"] == {"cup_0", "spoon_0", "box_0", "lid_0"}
    assert plan["stale"] == {}


def test_an_object_seen_after_its_support_went_is_left_to_its_evidence():
    status = {"table_0": "removed", "cup_0": "present", "spoon_0": "deferred", "box_0": "removed",
              "lid_0": "deferred"}
    plan = plan_status_update(_room(), status, ["table_0", "box_0"])
    assert "cup_0" not in plan["remove"] and "spoon_0" not in plan["remove"]   # the seen cup holds the spoon
    assert plan["remove"] == {"lid_0"} and plan["inferred"] == set()           # lid_0: part of removed box_0


def test_a_part_goes_with_its_removed_object():
    plan = plan_status_update(_room(), {"cabinet_0": "removed", "handle_0": "deferred"}, ["cabinet_0"])
    assert plan["remove"] == {"handle_0"} and plan["inferred"] == set() and plan["stale"] == {}


def test_unseen_objects_on_a_moved_support_are_stale_and_follow_it():
    status = {"tray_0": "moved", "mug_0": "deferred", "cabinet_0": "moved", "handle_0": "deferred"}
    plan = plan_status_update(_room(), status, ["tray_0", "cabinet_0"])
    assert plan["stale"] == {"mug_0": "tray_0", "handle_0": "cabinet_0"}
    assert plan["shift_with"] == {"mug_0": "tray_0", "handle_0": "cabinet_0"}
    assert plan["remove"] == set()
    status["mug_0"] = "moved"                            # matched on the tray's new place
    assert "mug_0" not in plan_status_update(_room(), status, ["tray_0", "cabinet_0", "mug_0"])["stale"]


def test_the_whole_unseen_chain_follows_the_moved_support():
    status = {"table_0": "moved", "cup_0": "deferred", "spoon_0": "deferred", "box_0": "present"}
    plan = plan_status_update(_room(), status, ["table_0"])
    assert plan["stale"] == {"cup_0": "table_0", "spoon_0": "cup_0"}
    assert plan["shift_with"] == {"cup_0": "table_0", "spoon_0": "table_0"}


def test_a_stale_object_seen_again_is_placed_again():
    g = _room()
    g.object_status = {"cup_0": "stale", "mug_0": "stale"}
    status = {"cup_0": "present", "mug_0": "deferred"}
    assert seen_again(g, status) == {"cup_0"}
    assert plan_status_update(g, status, [])["replace"] == {"cup_0"}
    assert seen_again(g, {"cup_0": "deferred", "mug_0": "deferred"}) == set()   # nothing to redo


def test_shift_moves_voxels_and_colours_and_drops_off_grid_ones():
    old = [_vox(10, 10, 10), _vox(10, 48, 10)]
    g = _Grid({old[0]: (1, 0, 0), old[1]: (0, 1, 0)})
    objects = [{"class_id": "mug_0", "indexes": list(old)}]
    assert shift_objects(objects, {"mug_0": "tray_0"}, {"tray_0": (0.0, 0.3, 0.0)}, g) == ["mug_0"]
    assert objects[0]["indexes"] == [_vox(10, 13, 10)]                     # y 48 + 3 left the grid
    assert g.indexes_colors_mapping_dict == {_vox(10, 13, 10): (1, 0, 0)}


def test_drop_voxels_takes_an_object_out_of_the_map():
    g = _Grid({_vox(1, 1, 1): (1, 0, 0), _vox(2, 2, 2): (0, 1, 0)})
    drop_voxels([{"class_id": "cup_0", "indexes": [_vox(1, 1, 1)]}, {"class_id": "box_0", "indexes": [_vox(2, 2, 2)]}],
                {"cup_0"}, g)
    assert g.indexes_colors_mapping_dict == {_vox(2, 2, 2): (0, 1, 0)}


# ─── R3 stale objects get no inferred edges; R8 edge records ───

def _picture_scene(rng):
    picture = rng.uniform([0.01, 1.0, 1.4], [0.04, 1.8, 1.9], (600, 3))
    graph = _Graph().add("picture_0", ROOT, None)
    graph.walls = [{"id": "wall_0", "normal": [1.0, 0.0, 0.0], "offset": 0.0,
                    "points": np.column_stack([np.zeros(5000), rng.uniform(0, 4, 5000), rng.uniform(0, 2.5, 5000)])}]
    mapping = {"picture_0": {"alpha_shape": MultiPoint(picture[:, :2]).convex_hull, "lower_z": 1.4,
                             "base_z": 1.42, "upper_z": 1.88}}
    return graph, mapping, {"picture_0": picture}


def _extras(graph, mapping, points, node_status=None):
    build_extra_relations(graph, mapping, points, None, {"enabled": True}, stand_floor_threshold=0.15,
                          alpha_shape_overleaf_rate_threshold=0.1, support_max_gap_m=0.1,
                          node_status=node_status)
    return graph.relations


def test_edges_are_typed_records():
    edges = _extras(*_picture_scene(np.random.default_rng(4)))
    assert edges == [{"subject": "picture_0", "predicate": "attached to", "object": "wall_0",
                      "contact": edges[0]["contact"], "kind": "spatial", "source": "geometry",
                      "status": "current"}]


def test_a_stale_object_gets_no_edges():
    graph, mapping, points = _picture_scene(np.random.default_rng(5))
    assert _extras(graph, mapping, points, {"picture_0": "stale"}) == []


def test_a_stale_object_is_next_to_nothing():
    graph = _Graph().add("sofa_0", ROOT).add("lamp_0", ROOT)
    box = lambda x0: MultiPoint([(x0, 0), (x0 + 1, 0), (x0 + 1, 1), (x0, 1)]).convex_hull
    mapping = {"sofa_0": {"alpha_shape": box(0), "base_z": 0.0, "upper_z": 0.8},
               "lamp_0": {"alpha_shape": box(1.1), "base_z": 0.0, "upper_z": 1.5}}
    edges = compute_next_to(graph, mapping, 0.3, 0.5, 0.1)
    assert [(e["a"], e["b"], e["kind"], e["status"]) for e in edges] == [("lamp_0", "sofa_0", "spatial", "current")]
    assert compute_next_to(graph, mapping, 0.3, 0.5, 0.1, exclude={"lamp_0"}) == []


# ─── R6 ───

def test_retired_ids_default_to_none():
    g = _Graph()
    assert retired_ids(g) == set()
    g.retired_ids = {"mug_0"}
    assert retired_ids(g) == {"mug_0"}
