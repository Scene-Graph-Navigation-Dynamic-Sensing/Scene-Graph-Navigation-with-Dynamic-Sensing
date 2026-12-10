"""Objects gone from their place stay in the memory as missing, and get their node back when found
(scene_graph/storage/missing_objects.py, scripts/memory_write_back.py, task_planning/planner.py)."""
import copy
import pickle
import sys
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np

from navigation.voxel_map import PersistedVoxelMap
from scene_graph.storage.missing_objects import missing_after
from scene_graph.storage.serializer import build_voxel_map_snapshot, load_scene_graph
from scripts import memory_write_back
from task_planning.planner import colour_text, missing_text, one_if_detailed, parse_matches, plan


class Node:
    def __init__(self, parent, node_class, node_id, parent_relation=None, is_part=False):
        self.parent, self.node_class, self.node_id = parent, node_class, node_id
        self.parent_relation, self.is_part, self.children = parent_relation, is_part, {}

    def add_child(self, c):
        self.children[c.node_id] = c


class Graph:
    def __init__(self, root):
        self.root, self.object_nodes, self.next_to = root, {root.node_id: root}, []


def memory(objects, next_to=()):
    """objects: (id, class, support, xyz, embedding)."""
    vmap = PersistedVoxelMap.from_dict({"resolution": 0.05, "bounds": (-1, 9, -1, 9, -1, 3), "voxel_indexes": [],
                                        "voxel_colors": np.zeros((0, 3), np.float32)})
    g = Graph(Node(None, "floor", "floor_0"))
    d = {"scene_graph": g, "node_centroids": {}, "node_embeddings": {}, "instance_objects": [], "embedding_space": "yoloe"}
    for k, cls, support, xyz, emb in objects:
        n = Node(g.object_nodes[support], cls, k, "on")
        n.parent.add_child(n)
        g.object_nodes[k] = n
        ids = vmap.point_to_index(np.array(xyz) + np.array([[0, 0, 0], [0.05, 0, 0], [0, 0.05, 0.1]]) + 0.01).tolist()
        for i in ids:
            vmap.indexes_colors_mapping_dict[i] = np.array([0.8, 0.8, 0.8], np.float32)
        d["instance_objects"].append({"class_id": k, "class_name": cls, "indexes": ids})
        d["node_centroids"][k] = list(map(float, xyz))
        d["node_embeddings"][k] = np.array(emb, np.float32)
    g.next_to = [{"a": a, "b": b} for a, b in next_to]
    d["voxel_map"] = build_voxel_map_snapshot(vmap)
    return d


TABLE = ("coffee table_1", "coffee table", "floor_0", (3.5, 1, 0.4), (0, 0, 1))
FLOWER = ("flower_0", "flower", "coffee table_1", (3.9, 1, 0.9), (0, 1, 0))
POT = ("vase_1", "vase", "coffee table_1", (3.5, 1.1, 0.6), (1, 0, 0))
GOLD = ("vase_0", "vase", "floor_0", (2.2, 0, 0.2), (0.6, 0, 0.8))


def before():
    return memory([TABLE, FLOWER, POT, GOLD], next_to=[("flower_0", "vase_1")])


def after(*extra):
    return memory([TABLE, FLOWER, GOLD, *extra])


def vmap(d):
    return PersistedVoxelMap.from_dict(d["voxel_map"])


def write_back(tmp_path, src, node, xyz, original, target="pot"):
    for name, d in (("src", src), ("orig", original)):
        pickle.dump(d, open(tmp_path / f"{name}.pkl", "wb"))
    argv = ["x", str(tmp_path / "src.pkl"), str(tmp_path / "out_latest.pkl"), target, node, xyz, str(tmp_path / "orig.pkl")]
    with mock.patch.object(sys, "argv", argv):
        assert memory_write_back.main() == 0
    return load_scene_graph(tmp_path / "out_latest.pkl")


def test_a_removed_object_is_kept_with_its_old_place_and_neighbours():
    b = before()
    (r,) = missing_after(b, after(), vmap(b))
    assert (r["id"], r["support"], r["next_to"]) == ("vase_1", "coffee table_1", ["flower_0 (flower)"])
    assert r["colour"][1] == 0 and len(r["points"]) == 3


def test_it_stays_missing_over_the_next_task_until_something_that_looks_like_it_is_added():
    b, a = before(), after()
    a["missing_objects"] = missing_after(b, a, vmap(b))
    assert [r["id"] for r in missing_after(a, after(), vmap(a))] == ["vase_1"]
    same, other = ("vase_3", "vase", "floor_0", (1, 1, 0.1), (0.95, 0.1, 0)), ("vase_3", "vase", "floor_0", (1, 1, 0.1), (0, 1, 0))
    assert missing_after(a, after(same), vmap(a)) == []
    assert [r["id"] for r in missing_after(a, after(other), vmap(a))] == ["vase_1"]
    assert [r["id"] for r in missing_after(a, after(same), vmap(a), keep="vase_1")] == ["vase_1"]


def test_write_back_keeps_the_missing_object_when_another_target_is_found(tmp_path):
    d = write_back(tmp_path, after(), "vase_0", "2.3 0.1 0.2", before(), target="vase")
    assert [r["id"] for r in d["missing_objects"]] == ["vase_1"]
    assert np.allclose(d["node_centroids"]["vase_0"], [2.3, 0.1, 0.2])


def test_a_found_missing_target_gets_its_node_back_and_replaces_its_duplicate(tmp_path):
    dup = ("vase_3", "vase", "floor_0", (0.95, 1.2, 0.1), (1, 0, 0))
    for extra in ((), (dup,)):
        d = write_back(tmp_path, after(*extra), "vase_1", "0.9 1.2 0.15", before())
        nodes = d["scene_graph"].object_nodes
        assert "vase_3" not in nodes and d["missing_objects"] == []
        assert nodes["vase_1"].parent.node_id == "floor_0" and nodes["vase_1"].node_class == "vase"
        obj = next(o for o in d["instance_objects"] if o["class_id"] == "vase_1")
        pts = vmap(d).index_to_point(np.array(obj["indexes"])) + 0.025
        assert np.linalg.norm(pts.mean(0) - [0.9, 1.2, 0.15]) < 0.06
        assert all(i in vmap(d).indexes_colors_mapping_dict for i in obj["indexes"])


def test_the_other_changes_are_saved_when_no_node_fits_the_target(tmp_path):
    d = write_back(tmp_path, after(), "", "6 6 0.1", before(), target="basket")
    assert [r["id"] for r in d["missing_objects"]] == ["vase_1"]


def test_a_missing_object_may_be_the_match_but_not_the_place_to_go_to():
    text = 'MATCHES: vase_1\nCALL: tool_navigate_to_receptacle("coffee table_1")'
    assert parse_matches(text, {"coffee table_1", "vase_0"}, "coffee table_1", {"vase_1"}) == ["vase_1"]
    assert parse_matches(text, {"coffee table_1", "vase_0"}, "coffee table_1") == []
    classes = {"vase_1": "vase", "vase_2": "vase", "coffee table_1": "coffee table"}
    assert one_if_detailed("go to the white pot", ["vase_1", "vase_2"], "coffee table_1", classes) == ["vase_1"]


def test_the_planner_sends_the_robot_to_a_place_and_the_prompt_changes_only_with_missing_objects(tmp_path):
    b, a = before(), after()
    known = copy.deepcopy(a)
    a["missing_objects"] = missing_after(b, a, vmap(b))
    prompts = []

    def generate(system, user, temperature=None):
        prompts.append(user)
        if "vase_1" not in user:
            return 'THOUGHT: x\nMATCHES: vase_0\nCALL: tool_navigate_to_receptacle("vase_0")'
        called = "coffee table_1" if "belongs in MATCHES" in user else "vase_1"
        return f'THOUGHT: x\nMATCHES: vase_1\nCALL: tool_navigate_to_receptacle("{called}")'

    for name, d in (("with", a), ("without", known), ("empty", known | {"missing_objects": []})):
        pickle.dump(d, open(tmp_path / f"{name}.pkl", "wb"))
    model = NS(generate=generate)
    p = plan(tmp_path / "with.pkl", "go to the pot next to the flowers", model)
    assert (p.receptacle_id, p.target_ids) == ("coffee table_1", ["vase_1"])       # on the second answer
    assert "vase_1 (vase): was on coffee table_1, was next to flower_0 (flower)" in prompts[0]
    del prompts[:]
    plan(tmp_path / "without.pkl", "go to the pot", model)
    plan(tmp_path / "empty.pkl", "go to the pot", model)
    assert prompts[0] == prompts[1] and "MISSING" not in prompts[0] and missing_text(known) == ""


def test_a_moved_object_keeps_the_colour_it_was_first_mapped_with(tmp_path):
    b, a = before(), after()
    for d, rgb in ((b, (0.9, 0.6, 0.3)), (a, (0.6, 0.55, 0.5))):       # the gold vase, then seen again
        m = vmap(d)
        for i in next(o for o in d["instance_objects"] if o["class_id"] == "vase_0")["indexes"]:
            m.indexes_colors_mapping_dict[i] = np.array(rgb, np.float32)
        d["voxel_map"] = build_voxel_map_snapshot(m)
    d = write_back(tmp_path, a, "vase_0", "2.3 0.1 0.2", b, target="vase")
    text = colour_text("go to the white pot on the floor", d, set(d["scene_graph"].object_nodes))
    assert "vase_0 (vase), on floor_0: hue 30, saturation 0.67" in text
    assert "vase_1 (vase), MISSING" in text and "Keep every MISSING one" in text
    assert "MISSING" not in colour_text("go to the white pot", b, {"vase_1"})
