"""Walls, "attached to", "above" and "leaning against"
(scene_graph/builder/extra_relations.py). Uses a minimal stand-in for DoVSG's
graph, so it runs without the vendored Scene-Graph-Generation checkout."""
import numpy as np
from shapely.geometry import MultiPoint

from scene_graph.builder.extra_relations import build_extra_relations, find_walls

ROOT = "floor_0"


class _Node:
    def __init__(self, node_id, parent=None, relation=None):
        self.node_id, self.parent, self.parent_relation = node_id, parent, relation


class _Graph:
    def __init__(self):
        self.root = _Node(ROOT)
        self.object_nodes = {ROOT: self.root}

    def add(self, node_id, parent_id, relation):
        self.object_nodes[node_id] = _Node(node_id, self.object_nodes[parent_id], relation)


def _box(lo, hi, rng, n=600):
    return rng.uniform(lo, hi, size=(n, 3))


def _wall_points(rng, x=0.0, length=4.0, height=2.5, n=20000):
    """A wall in the plane x = `x`, along y."""
    return np.column_stack([np.full(n, x) + rng.normal(0, 0.005, n),
                            rng.uniform(0, length, n), rng.uniform(0, height, n)])


def _info(points):
    z = points[:, 2]
    return {"alpha_shape": MultiPoint(points[:, :2]).convex_hull, "lower_z": float(z.min()),
            "base_z": float(np.percentile(z, 5)), "upper_z": float(np.percentile(z, 95))}


def _run(objects, tree, scene_extra=(), **options):
    """objects: {id: points}; tree: {id: (parent id, relation)} in placement order."""
    graph = _Graph()
    for cid, (parent, relation) in tree.items():
        graph.add(cid, parent, relation)
    mapping = {cid: _info(p) for cid, p in objects.items()}
    scene = np.vstack(list(objects.values()) + list(scene_extra))
    build_extra_relations(graph, mapping, objects, scene, {"enabled": True, **options},
                          stand_floor_threshold=0.15, alpha_shape_overleaf_rate_threshold=0.1,
                          support_max_gap_m=0.10)
    return graph, {(e["subject"], e["predicate"], e["object"]) for e in graph.relations}


def test_finds_a_wall_but_not_the_floor():
    rng = np.random.default_rng(0)
    floor = np.column_stack([rng.uniform(0, 4, 20000), rng.uniform(0, 4, 20000), rng.normal(0, 0.005, 20000)])
    walls = find_walls(np.vstack([_wall_points(rng), floor]))
    assert len(walls) == 1
    assert abs(abs(walls[0]["normal"][0]) - 1.0) < 0.01          # normal along x: the plane x = 0


def test_picture_on_a_wall_is_attached_to_it():
    rng = np.random.default_rng(1)
    picture = _box([0.01, 1.0, 1.4], [0.04, 1.8, 1.9], rng)       # 1.4 m up, nothing beneath
    graph, edges = _run({"picture_0": picture}, {"picture_0": (ROOT, "on")}, [_wall_points(rng)])
    assert ("picture_0", "attached to", "wall_0") in edges


def test_table_against_a_wall_is_not_attached_to_it():
    rng = np.random.default_rng(2)
    table = _box([0.02, 1.0, 0.0], [0.8, 2.2, 0.75], rng, 3000)  # stands on the floor
    _, edges = _run({"table_0": table}, {"table_0": (ROOT, "on")}, [_wall_points(rng)])
    assert not any(p == "attached to" for _, p, _ in edges)


def test_lamp_hanging_over_a_table_is_above_it_but_a_cup_on_it_is_not():
    rng = np.random.default_rng(3)
    table = _box([1.0, 1.0, 0.0], [2.2, 1.8, 0.75], rng, 3000)
    lamp = _box([1.5, 1.3, 1.5], [1.7, 1.5, 1.7], rng)            # 75 cm over the table top
    cup = _box([1.2, 1.1, 0.75], [1.3, 1.2, 0.85], rng)
    _, edges = _run({"table_0": table, "lamp_0": lamp, "cup_0": cup},
                    {"table_0": (ROOT, "on"), "lamp_0": (ROOT, None), "cup_0": ("table_0", "on")})
    assert ("lamp_0", "above", "table_0") in edges
    assert ("cup_0", "above", "table_0") not in edges             # it is on the table, a tree edge


def test_board_leaning_on_a_wall_is_leaning_against_it():
    rng = np.random.default_rng(4)
    t = rng.uniform(0, 1, 2000)                                    # a 1.5 m board tilted ~25 deg
    board = np.column_stack([0.62 - 0.6 * t + rng.normal(0, 0.01, 2000),     # top edge 2 cm off the wall
                             rng.uniform(1.0, 1.4, 2000), 0.02 + 1.35 * t])
    _, edges = _run({"board_0": board}, {"board_0": (ROOT, "on")}, [_wall_points(rng, x=0.0)])
    assert ("board_0", "leaning against", "wall_0") in edges


def test_upright_cabinet_by_a_wall_is_not_leaning():
    rng = np.random.default_rng(5)
    cabinet = _box([0.02, 1.0, 0.0], [0.5, 1.6, 1.8], rng, 3000)
    _, edges = _run({"cabinet_0": cabinet}, {"cabinet_0": (ROOT, "on")}, [_wall_points(rng)])
    assert not any(p == "leaning against" for _, p, _ in edges)


def test_pillow_left_unsupported_on_a_bed_is_not_attached_to_it():
    rng = np.random.default_rng(6)
    bed = _box([1.0, 1.0, 0.0], [3.0, 2.6, 0.5], rng, 4000)
    pillow = _box([1.2, 1.2, 0.48], [1.7, 1.6, 0.63], rng)         # touches the bed only from below
    _, edges = _run({"bed_0": bed, "pillow_0": pillow}, {"bed_0": (ROOT, "on"), "pillow_0": (ROOT, None)})
    assert not any(p == "attached to" for _, p, _ in edges)


def test_mirror_with_no_wall_surface_behind_it_is_attached():
    rng = np.random.default_rng(7)
    wall = _wall_points(rng)
    behind = (wall[:, 1] > 0.9) & (wall[:, 1] < 1.9) & (wall[:, 2] > 1.1) & (wall[:, 2] < 2.0)
    mirror = _box([0.005, 1.0, 1.2], [0.02, 1.8, 1.9], rng)       # a scan has no wall points behind it
    _, edges = _run({"mirror_0": mirror}, {"mirror_0": (ROOT, None)}, [wall[~behind]])
    assert ("mirror_0", "attached to", "wall_0") in edges


def test_lamp_whose_base_was_missed_is_not_attached_to_the_wall():
    rng = np.random.default_rng(8)
    lamp = _box([0.03, 1.0, 0.2], [0.3, 1.3, 1.6], rng)            # base not seen: starts 20 cm up
    _, edges = _run({"lamp_0": lamp}, {"lamp_0": (ROOT, "on")}, [_wall_points(rng)])
    assert not any(p == "attached to" for _, p, _ in edges)


def test_door_and_curtain_flush_with_a_wall_are_attached_though_on_the_floor():
    rng = np.random.default_rng(9)
    wall = _wall_points(rng)
    door = _box([0.0, 0.5, 0.0], [0.05, 1.4, 2.0], rng, 2000)         # in the wall plane, to the floor
    curtain = _box([0.03, 2.5, 0.02], [0.14, 3.5, 2.3], rng, 2000)    # hangs 3-14 cm off the wall
    objects = {"door_0": door, "curtain_0": curtain}
    _, edges = _run(objects, {"door_0": (ROOT, "on"), "curtain_0": (ROOT, "on")}, [wall])
    assert {("door_0", "attached to", "wall_0"), ("curtain_0", "attached to", "wall_0")} <= edges


def test_nightstand_and_shoe_by_a_wall_are_not_attached():
    rng = np.random.default_rng(10)
    nightstand = _box([0.02, 1.0, 0.0], [0.45, 1.5, 0.6], rng, 2000)  # too deep to be flush
    shoe = _box([0.02, 2.0, 0.0], [0.12, 2.3, 0.12], rng)             # flush but too low
    objects = {"nightstand_0": nightstand, "shoe_0": shoe}
    _, edges = _run(objects, {"nightstand_0": (ROOT, "on"), "shoe_0": (ROOT, "on")}, [_wall_points(rng)])
    assert not any(p == "attached to" for _, p, _ in edges)


def test_pillow_on_a_bed_is_above_the_rug_only_without_the_through_support_skip():
    rng = np.random.default_rng(11)
    rug = _box([0.0, 0.0, 0.0], [3.0, 3.0, 0.02], rng, 3000)
    bed = _box([0.5, 0.5, 0.3], [2.5, 2.5, 0.6], rng, 4000)            # on legs the map missed, over the rug
    pillow = _box([1.0, 1.0, 0.75], [1.5, 1.4, 0.9], rng)              # 15 cm over the mattress top
    lamp = _box([1.4, 0.1, 0.8], [1.6, 0.3, 0.9], rng)                 # hangs 80 cm over the rug, beside the bed
    objects = {"rug_0": rug, "bed_0": bed, "pillow_0": pillow, "lamp_0": lamp}
    tree = {"rug_0": (ROOT, "on"), "bed_0": (ROOT, "on"), "pillow_0": ("bed_0", "on"), "lamp_0": (ROOT, None)}
    _, edges = _run(objects, tree)
    assert ("pillow_0", "above", "rug_0") in edges
    _, edges = _run(objects, tree, above_skip_through_support=True)
    assert ("pillow_0", "above", "rug_0") not in edges                  # only through the bed
    assert ("lamp_0", "above", "rug_0") in edges                        # nothing in between: still above
