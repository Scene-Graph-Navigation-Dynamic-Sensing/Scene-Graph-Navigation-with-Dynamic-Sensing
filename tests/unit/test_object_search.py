import numpy as np
import pytest

from task_planning.object_search import SEARCHED_NOTE, mark_searched, target_found, target_probs
from task_planning.planner import parse_response
from task_planning.prompts import SYSTEM_PROMPT

ROOM = {
    "floor_0": {"class": "floor", "contains": [{"id": "table_0", "class": "table"},
                                               {"id": "sink_0", "class": "sink"}]},
    "table_0": {"class": "table", "contains": [{"id": "mug_0", "class": "mug", "status": "stale",
                                                "last_seen_on": "shelf_0"}]},
}


def test_mark_searched_marks_object_and_receptacle_without_touching_input():
    room = mark_searched(ROOM, ["mug_0", "table_0"])
    mug = room["table_0"]["contains"][0]
    assert mug["status"] == SEARCHED_NOTE and "last_seen_on" not in mug
    assert room["table_0"]["searched"] is True
    assert "searched" not in room["floor_0"]
    assert ROOM["table_0"]["contains"][0]["status"] == "stale"   # input unchanged


def test_prompt_tells_the_model_about_searched_places():
    assert SEARCHED_NOTE in SYSTEM_PROMPT


def test_searched_id_is_rejected_as_answer():
    valid = {"floor_0", "table_0", "sink_0", "mug_0"} - {"mug_0"}
    with pytest.raises(ValueError):
        parse_response('THOUGHT: x\nCALL: tool_navigate_to_receptacle("mug_0")', valid)
    assert parse_response('THOUGHT: x\nCALL: tool_navigate_to_receptacle("sink_0")', valid)[1] == "sink_0"


def test_target_probs_zero_when_other_class_wins():
    text = np.eye(3, dtype=np.float32)               # target, chair, table
    crops = np.array([[1.0, 0.1, 0.0],               # target
                      [0.1, 1.0, 0.0]], np.float32)  # chair
    p = target_probs(crops, text)
    assert p[0] > 0.99 and p[1] == 0.0


def test_target_probs_empty():
    assert target_probs(np.zeros((0, 3)), np.eye(3)).shape == (0,)


def test_target_found_needs_min_frames():
    one = [np.array([0.9]), np.array([0.1]), np.zeros(0)]
    two = [np.array([0.9]), np.array([0.2, 0.7]), np.zeros(0)]
    assert not target_found(one, min_prob=0.5, min_frames=2)
    assert target_found(two, min_prob=0.5, min_frames=2)


# ---- recognising the target (task_planning/object_search.py) ----
from task_planning.object_search import candidate_classes

K = (448.0, 448.0, 640.0, 360.0)
POSE = (1.0, 2.0, np.pi / 2, 0.42)   # base at (1, 2), facing +y


def test_candidate_classes_puts_target_first_and_drops_its_variants():
    c = candidate_classes("vase", ["sofa", "vase", "flower vase", "pot"], extra=["pot", "cup"])
    assert c == ["vase", "cup", "pot", "sofa"]


def test_instance_match_uses_the_nearest_remembered_node():
    from task_planning.object_search import instance_match
    nodes = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    is_target = np.array([True, False, False])
    crops = np.array([[0.9, 0.1, 0.0], [0.6, 0.8, 0.0], [0.0, 0.2, 0.9], [0.71, 0.70, 0.0]])
    # the last crop is nearest the target, but only just: not a match
    assert instance_match(crops, nodes, is_target).tolist() == [True, False, False, False]
    assert instance_match(np.zeros((0, 3)), nodes, is_target).size == 0


def test_extra_points_mark_cells_occupied():
    from types import SimpleNamespace
    from navigation.core.occupancy import build_occupancy_map
    floor = np.array([[x, y, 0.0] for x in np.arange(0, 2, 0.05) for y in np.arange(0, 2, 0.05)])
    vm = SimpleNamespace(bounds=SimpleNamespace(xmin=0.0, ymin=0.0, xdiff=2.0, ydiff=2.0),
                         indexes_colors_mapping_dict={i: None for i in range(len(floor))},
                         index_to_point=lambda idx: floor[idx])
    free = build_occupancy_map(vm, 0.2, 1.4, 0.05, 100, occ_avoid=0)
    assert not free.grid.any()
    basket = np.tile([1.0, 1.0, 0.3], (5, 1))   # 5 hits at 0.3 m
    low = np.tile([0.5, 0.5, 0.05], (5, 1))    # below min_height: the floor, not an obstacle
    occ = build_occupancy_map(vm, 0.2, 1.4, 0.05, 100, occ_avoid=0, extra_points=np.vstack([basket, low]))
    assert occ.grid.sum() == 1 and occ.grid[20, 20]

