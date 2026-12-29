"""Objects with nothing beneath them: DoVSG puts them "on" the floor; with hanging_not_on_floor those that hang
(attached to a wall, at ceiling height, or flush with a wall) keep the floor root but no relation."""
from pathlib import Path

import numpy as np
import yaml

from scene_graph.builder.dovsg_relations import build_scene_graph_dovsg

REPO_ROOT = Path(__file__).resolve().parents[2]
SGG_ROOT = yaml.safe_load((REPO_ROOT / "configs/pipeline.yaml").read_text())["external"][
    "scene_graph_generation_root"]


class _FakeViewDataset:
    def __init__(self, points):
        self.points = np.asarray(points, dtype=np.float32)

    def index_to_point(self, indexes):
        return self.points[np.asarray(indexes)]


def _box(lo, hi, n, rng):
    return rng.uniform(lo, hi, size=(n, 3))


def _wall(rng, n=20000):
    return np.column_stack([rng.normal(0, 0.005, n), rng.uniform(0, 4, n), rng.uniform(0, 2.6, n)])


def _relations(parts, scene_extra=(), extra={}, edges=False, **kwargs):
    points, objects, start = [], [], 0
    for name, pts in parts:
        points.append(pts)
        objects.append({"class_id": f"{name}_0", "class_name": name,
                        "indexes": np.arange(start, start + len(pts))})
        start += len(pts)
    scene = np.vstack(points + list(scene_extra))
    graph = build_scene_graph_dovsg(_FakeViewDataset(np.vstack(points)), objects, SGG_ROOT,
                                    extra_relations={"enabled": True, **extra}, scene_points=scene, **kwargs)
    if edges:
        return graph
    return {cid: (node.parent.node_id, node.parent_relation)
            for cid, node in graph.object_nodes.items() if cid != "floor_0"}


def _room(rng):
    return [
        ("chair", _box([2.0, 2.0, 0.17], [2.5, 2.5, 0.9], 3000, rng)),      # legs missed: lowest point 17 cm up
        ("lamp", _box([2.0, 1.0, 2.55], [2.4, 1.4, 2.6], 1500, rng)),       # on the ceiling
        ("socket", _box([0.0, 3.0, 0.40], [0.03, 3.1, 0.48], 800, rng)),    # on the wall, 40 cm up
        ("window", _box([0.0, 0.5, 0.0], [0.05, 1.5, 2.2], 3000, rng)),     # flush with the wall, to the floor
    ]


def test_dovsg_default_puts_everything_without_support_on_the_floor():
    rel = _relations(_room(np.random.default_rng(0)), [_wall(np.random.default_rng(1))])
    assert all(r == ("floor_0", "on") for r in rel.values())


def test_hanging_objects_are_not_on_the_floor_but_furniture_with_missed_legs_is():
    rel = _relations(_room(np.random.default_rng(0)), [_wall(np.random.default_rng(1))],
                     hanging_not_on_floor=True, hanging_flush=True)
    assert rel["chair_0"] == ("floor_0", "on")
    assert rel["lamp_0"] == ("floor_0", None)        # at ceiling height
    assert rel["socket_0"] == ("floor_0", None)      # attached to the wall
    assert rel["window_0"] == ("floor_0", None)      # flush with the wall


def test_socket_behind_a_table_hangs_on_the_wall_not_on_the_table():
    rng = np.random.default_rng(0)
    parts = [("table", _box([0.0, 1.0, 0.0], [0.8, 2.0, 0.65], 6000, rng)),
             ("socket", _box([0.0, 1.4, 0.40], [0.03, 1.5, 0.50], 800, rng)),
             ("bottle", _box([0.0, 1.7, 0.65], [0.04, 1.74, 0.85], 800, rng))]     # on the table, touching the wall
    wall = [_wall(np.random.default_rng(1))]
    graph = _relations(parts, wall, edges=True, hanging_not_on_floor=True,
                       extra={"attach_wall_share": 0.9, "attach_ignore_beside_m": 0.15})
    node = graph.object_nodes["socket_0"]
    assert (node.parent.node_id, node.parent_relation) == ("floor_0", None)
    assert graph.object_nodes["bottle_0"].parent.node_id == "table_0"
    assert "socket_0" not in graph.object_nodes["table_0"].children
    assert [e["object"][:4] for e in graph.relations if e["subject"] == "socket_0"
            and e["predicate"] == "attached to"] == ["wall"]


def test_chair_standing_on_a_rug_is_not_above_it():
    rng = np.random.default_rng(0)
    parts = [("rug", _box([0, 0, 0.0], [3, 3, 0.02], 6000, rng)),
             ("chair", np.vstack([_box([1, 1, 0.45], [1.5, 1.5, 0.9], 4000, rng),
                                  _box([1, 1, 0.02], [1.05, 1.05, 0.45], 100, rng)]))]
    above = lambda **e: [r for r in _relations(parts, edges=True, extra=e).relations   # noqa: E731
                         if r["predicate"] == "above"]
    assert above() and not above(above_not_standing=True)


def test_types_place_furniture_and_lamps_whose_lower_part_was_not_seen():
    rng = np.random.default_rng(0)
    parts = [("office chair", _box([0.0, 3.0, 0.45], [0.04, 3.5, 1.0], 3000, rng)),     # only the back, at the wall
             ("nightstand", _box([2.0, 2.0, 0.0], [2.5, 2.5, 0.7], 4000, rng)),
             ("table lamp", _box([2.1, 2.1, 1.05], [2.4, 2.4, 1.35], 1500, rng))]       # only the shade
    wall = [_wall(np.random.default_rng(1))]
    plain = _relations(parts, wall, hanging_not_on_floor=True)
    assert plain["office chair_0"] == ("floor_0", None) and plain["table lamp_0"] == ("floor_0", None)
    typed = _relations(parts, wall, edges=True, hanging_not_on_floor=True,
                       floor_standing_classes=["chair", "table", "nightstand"], unseen_base_classes=["lamp"])
    node = typed.object_nodes["office chair_0"]
    assert (node.parent.node_id, node.parent_relation) == ("floor_0", "on")
    assert not [e for e in typed.relations if e["subject"] == "office chair_0" and e["predicate"] == "attached to"]
    assert typed.object_nodes["table lamp_0"].parent.node_id == "nightstand_0"
