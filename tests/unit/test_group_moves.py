"""Group moves in the co-visibility gate's association (dynamic_updates/covis_gate/decide.py):
an object on a moved support that the old place did not show as absent is matched to its
re-detection on the support's new place, instead of becoming a duplicate new object."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dynamic_updates" / "covis_gate"))
import decide as D  # noqa: E402

CFG = {"match_distance_m": 0.05, "min_geometric": 0.2, "match_threshold": 0.75, "novelty_distance_m": 0.05,
       "min_novelty": 0.4, "shape_distance_m": 0.05, "delta": 0.75, "beta": 1.0,
       "redetection_overrides_absent": True, "group_move_distance_m": 0.3}
E = np.eye(4)


def _obj(cid, k):
    return {"class_id": cid, "semantic_embedding": E[k], "num_detections": 5}


def _scene(rng, cup_label="deferred", cup_k=1):
    """table_0 with cup_0 on it; the new video sees both 2 m to the side (the cup only there)."""
    table = rng.uniform([0, 0, 0], [1.2, 0.8, 0.75], (1500, 3))
    cup = rng.uniform([0.5, 0.3, 0.75], [0.58, 0.38, 0.85], (200, 3))
    wall = rng.uniform([-1, 3, 0], [3, 3.05, 2], (2000, 3))            # the rest of the memory map
    shift = np.array([2.0, 0.0, 0.0])
    memory = [_obj("table_0", 0), _obj("cup_0", 1)]
    obs = [_obj("o_table", 0), _obj("o_cup", cup_k)]
    obs_pts = [table + shift, cup + shift + rng.normal(0, 0.003, cup.shape)]
    labels = ["absent", cup_label]
    remaining = cKDTree(np.vstack([cup, wall]) if cup_label != "absent" else wall)
    return memory, [table, cup], labels, obs, obs_pts, ["floor_0", "o_table"], remaining


def _associate(scene, mem_parent):
    memory, mem_pts, labels, obs, obs_pts, obs_parent, remaining = scene
    return D.associate(memory, mem_pts, labels, obs, obs_pts, obs_parent, "floor_0", [{}, {}], 1, remaining, CFG,
                       mem_parent=mem_parent)


def test_a_deferred_cup_moves_with_its_table():
    out = _associate(_scene(np.random.default_rng(0)), {"cup_0": "table_0", "table_0": "floor_0"})
    assert out["labels"] == {"table_0": "moved", "cup_0": "moved"}
    assert [g["memory"] for g in out["group_moved"]] == ["cup_0"] and out["group_moved"][0]["on_support"]
    assert not any(r["decision"] == "added" for r in out["rows"])


def test_without_the_group_step_the_cup_is_duplicated():
    out = _associate(_scene(np.random.default_rng(1)), None)
    assert out["labels"]["cup_0"] == "deferred"
    assert [r["object"] for r in out["rows"] if r["decision"] == "added"] == ["o_cup"]


def test_a_different_object_on_the_moved_table_is_not_taken_for_the_cup():
    out = _associate(_scene(np.random.default_rng(2), cup_k=2), {"cup_0": "table_0", "table_0": "floor_0"})
    assert out["labels"]["cup_0"] == "deferred" and out["group_moved"] == []


def _chair_scene(rng, new_k=0, shift=1.0):
    """chair_0 moved shift m; its old place was judged "present" from a few voxels (not absent)."""
    chair = rng.uniform([0, 0, 0], [0.6, 0.6, 0.9], (1500, 3))
    wall = rng.uniform([-1, 3, 0], [3, 3.05, 2], (2000, 3))
    memory = [_obj("chair_0", 0)]
    obs = [_obj("o_chair", new_k)]
    obs_pts = [chair + np.array([0.0, -shift, 0.0]) + rng.normal(0, 0.003, chair.shape)]
    return memory, [chair], ["present"], obs, obs_pts, ["floor_0"], cKDTree(np.vstack([chair, wall]))


def _associate_weak(scene, weak):
    memory, mem_pts, labels, obs, obs_pts, obs_parent, remaining = scene
    return D.associate(memory, mem_pts, labels, obs, obs_pts, obs_parent, "floor_0", [{}], 1, remaining,
                       {**CFG, "delta_weak": 0.8}, weak=weak)


def test_a_barely_covered_present_chair_is_matched_as_moved():
    out = _associate_weak(_chair_scene(np.random.default_rng(3)), weak=[0])
    assert out["labels"] == {"chair_0": "moved"}
    assert not any(r["decision"] == "added" for r in out["rows"])


def test_without_weak_the_moved_chair_is_a_second_chair():
    out = _associate_weak(_chair_scene(np.random.default_rng(4)), weak=None)
    assert out["labels"] == {"chair_0": "present"}
    assert [r["decision"] for r in out["rows"]] == ["added"]


def test_a_weak_chair_is_not_taken_for_a_different_object():
    out = _associate_weak(_chair_scene(np.random.default_rng(5), new_k=2), weak=[0])
    assert out["labels"] == {"chair_0": "present"}
    assert [r["decision"] for r in out["rows"]] == ["added"]


def _associate_near(scene, near):
    memory, mem_pts, labels, obs, obs_pts, obs_parent, remaining = scene
    return D.associate(memory, mem_pts, labels, obs, obs_pts, obs_parent, "floor_0", [{}], 1, remaining,
                       {**CFG, "delta_weak": 0.8, "near_margin_m": 0.5}, near=near)


def test_a_present_chair_moved_beside_its_old_place_is_matched_as_moved():
    out = _associate_near(_chair_scene(np.random.default_rng(6), shift=0.7), near=[0])   # centre 0.4 m off its old box
    assert out["labels"] == {"chair_0": "moved"}


def test_a_near_chair_is_not_matched_to_one_far_away():
    memory, mem_pts, labels, obs, obs_pts, obs_parent, remaining = _chair_scene(np.random.default_rng(7))
    far = [obs_pts[0] + np.array([0.0, -1.5, 0.0])]
    out = _associate_near((memory, mem_pts, labels, obs, far, obs_parent, remaining), near=[0])
    assert out["labels"] == {"chair_0": "present"} and [r["decision"] for r in out["rows"]] == ["added"]


def test_a_pair_under_the_threshold_does_not_take_a_moved_object():
    """room_0 C1 (2026-12-20): carpet_1 -> the moved pot (s 0.565) outweighed vase_1 -> the pot (s 0.86) once each was
    weighted by its receptacle prior; the carpet pair was then dropped as too weak, and the pot was added as new."""
    rng = np.random.default_rng(5)
    pot = rng.uniform([0, 0, 0.7], [0.2, 0.2, 0.9], (300, 3))
    carpet = rng.uniform([3, 0, 0], [3.2, 0.2, 0.2], (300, 3))     # same size as the pot: shape 1.0, s 0.3 from it
    wall = rng.uniform([-1, 3, 0], [4, 3.05, 2], (2000, 3))
    memory = [_obj("pot_0", 0), _obj("carpet_0", 1)]
    obs = [_obj("o_pot", 0)]
    obs_pts = [pot + np.array([1.5, 1.0, -0.7]) + rng.normal(0, 0.002, pot.shape)]
    receptacles = [{"table_0": 10}, {"floor_0": 10}]   # the pot is always on the table, the carpet on the floor
    out = D.associate(memory, [pot, carpet], ["absent", "absent"], obs, obs_pts, ["floor_0"], "floor_0", receptacles,
                      2, cKDTree(wall), CFG)
    assert out["labels"]["pot_0"] == "moved" and out["labels"]["carpet_0"] == "removed"
    assert not any(r["decision"] == "added" for r in out["rows"])
