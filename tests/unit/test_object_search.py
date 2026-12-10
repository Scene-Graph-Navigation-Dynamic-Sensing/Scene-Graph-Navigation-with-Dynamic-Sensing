import numpy as np
import pytest

from task_planning.object_search import SEARCHED_NOTE, mark_searched, target_found, target_probs
from task_planning.planner import parse_matches, parse_response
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


# ---- geometry of the look-around (task_planning/object_search.py) ----
from task_planning.object_search import (camera_points_to_world, candidate_classes, localize,
                                         visible_nodes, world_points_to_camera)

K = (448.0, 448.0, 640.0, 360.0)
POSE = (1.0, 2.0, np.pi / 2, 0.42)   # base at (1, 2), facing +y


def test_camera_world_round_trip():
    w = camera_points_to_world([100.0, 640.0, 1200.0], [50.0, 360.0, 700.0], [1.0, 2.0, 3.5], POSE, K)
    u, v, d = world_points_to_camera(w, POSE, K)
    assert np.allclose(u, [100, 640, 1200]) and np.allclose(v, [50, 360, 700]) and np.allclose(d, [1, 2, 3.5])


def test_image_centre_is_straight_ahead():
    p = camera_points_to_world(640.0, 360.0, 2.0, POSE, K)
    # facing +y: 2 m ahead of the camera, which sits 0.35 m ahead and 0.06 m left of the base
    assert np.allclose(p, [1.0 - 0.06, 2.0 + 0.35 + 2.0, 0.42 + 0.15])


def test_visible_nodes_respects_range_frustum_and_occlusion():
    ahead = camera_points_to_world(640.0, 360.0, 2.0, POSE, K)
    far = camera_points_to_world(640.0, 360.0, 5.0, POSE, K)
    behind = (1.0, 0.0, 0.5)
    depth = np.full((720, 1280), 2.5)
    nodes = {"ahead": ahead, "far": far, "behind": behind}
    assert visible_nodes(nodes, [(POSE, depth)], K, (1280, 720)) == {"ahead"}
    wall = np.full((720, 1280), 1.0)   # a surface 1 m ahead hides the node at 2 m
    assert visible_nodes(nodes, [(POSE, wall)], K, (1280, 720)) == set()


def test_localize_takes_the_median_point():
    depth = np.full((720, 1280), 2.0)
    box = (600, 320, 680, 400)
    p = localize([(POSE, depth, box)] * 3, K)
    assert np.allclose(p, camera_points_to_world(640.0, 360.0, 2.0, POSE, K))
    assert localize([(POSE, np.zeros((720, 1280)), box)], K) is None


def test_localize_views_counts_frames_per_place():
    from task_planning.object_search import localize_views
    near, far = np.full((720, 1280), 2.0), np.full((720, 1280), 4.0)
    box = (600, 320, 680, 400)
    # two frames of one object, and a look-alike 2 m behind it in a third frame
    groups = localize_views([("a", POSE, near, box), ("a", POSE, near, box), ("b", POSE, near, box),
                             ("c", POSE, far, box)], K)
    assert [n for _, n in groups] == [2, 1]
    assert np.allclose(groups[0][0], camera_points_to_world(640.0, 360.0, 2.0, POSE, K))
    # one frame each of two objects 2 m apart is no place seen twice
    assert [n for _, n in localize_views([("a", POSE, near, box), ("b", POSE, far, box)], K)] == [1, 1]


def test_drop_rejected_keeps_other_places():
    from task_planning.object_search import drop_rejected
    groups = [(np.array([3.8, 1.0, 0.9]), 6), (np.array([5.4, 2.1, 0.3]), 4)]
    assert [n for _, n in drop_rejected(groups, [np.array([3.84, 1.05, 0.87])])] == [4]
    assert len(drop_rejected(groups, [])) == 2


def test_neighbour_frames_surround_near_misses_only():
    from task_planning.object_search import neighbour_frames
    names = [f"{i:03d}" for i in range(0, 60, 5)]
    assert neighbour_frames(names, {"005": 0.0, "030": 0.26, "055": 0.05}) == ["020", "025", "035", "040"]
    assert neighbour_frames(names, {"005": 0.0}) == []


def test_target_probs_must_win_false_keeps_a_runner_up():
    text = np.eye(2, dtype=np.float32)
    crop = np.array([[0.70, 0.71]], dtype=np.float32)
    assert target_probs(crop, text)[0] == 0.0
    assert 0.2 < target_probs(crop, text, must_win=False)[0] < 0.5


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


def test_instance_margin_is_target_minus_best_other():
    from task_planning.object_search import instance_margin
    nodes = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    is_target = np.array([True, False])
    m = instance_margin(np.array([[1.0, 0.0, 0.0], [0.6, 0.8, 0.0]]), nodes, is_target)
    assert np.allclose(m, [1.0, -0.2])
    assert instance_margin(np.zeros((0, 3)), nodes, is_target).size == 0


def test_visible_nodes_uses_true_distance_and_counts_nodes_next_to_the_robot():
    # 60 deg left of the heading, 3.2 m ahead along the axis: 6.4 m away, beyond range
    p = camera_points_to_world(640.0 - 448.0 * np.tan(np.radians(50)), 360.0, 3.2, POSE, K)
    under = (1.0, 2.3, 0.3)   # behind the camera, 0.3 m from the base
    depth = np.full((720, 1280), 9.0)
    assert visible_nodes({"edge": p, "under": under}, [(POSE, depth)], K, (1280, 720)) == {"under"}


def test_next_place_is_the_nearest_unsearched_node():
    from task_planning.object_search import next_place
    c = {"a": (0.0, 1.0, 0.0), "b": (0.0, 3.0, 0.0), "w": (0.0, 0.5, 0.0)}
    assert next_place(c, ["a"], (0.0, 0.0), skip_classes=["wall"], node_class={"w": "wall"}) == "b"
    assert next_place(c, ["a", "b", "w"], (0.0, 0.0)) is None


def test_obstacle_points_back_projects_the_depth():
    from task_planning.object_search import obstacle_points
    depth = np.zeros((720, 1280))
    depth[360, 640] = 2.0            # one reading straight ahead, the rest empty
    pts = obstacle_points([(POSE, depth)], K, stride=8)
    assert pts.shape == (1, 3)
    assert np.allclose(pts[0], camera_points_to_world(640.0, 360.0, 2.0, POSE, K))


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


def test_tilted_pose_round_trip_and_floor_stays_flat():
    from task_planning.object_search import base_rotation
    tilted = (1.0, 2.0, 0.7, 0.42, np.radians(4), np.radians(-5))
    w = camera_points_to_world([100.0, 900.0], [600.0, 700.0], [1.5, 2.2], tilted, K)
    u, v, d = world_points_to_camera(w, tilted, K)
    assert np.allclose(u, [100, 900]) and np.allclose(v, [600, 700]) and np.allclose(d, [1.5, 2.2])
    R = base_rotation(tilted)
    assert np.allclose(R @ R.T, np.eye(3))
    # a floor point 2 m ahead, seen from the tilted robot, comes back at z = 0
    floor = np.array([[1.0 + 2.0 * np.cos(0.7), 2.0 + 2.0 * np.sin(0.7), 0.0]])
    u, v, d = world_points_to_camera(floor, tilted, K)
    assert np.allclose(camera_points_to_world(u, v, d, tilted, K), floor)


def test_obstacle_points_give_one_vote_per_frame_and_cell():
    from task_planning.object_search import obstacle_points
    depth = np.zeros((720, 1280))
    depth[352:368, 632:648] = 2.0      # a 16x16 patch: 4 sampled pixels in one 5 cm cell
    one = obstacle_points([(POSE, depth)], K, stride=8)
    assert 1 <= len(one) < 4           # the patch's samples merge into its cell(s)
    assert len(obstacle_points([(POSE, depth)] * 3, K, stride=8)) == 3 * len(one)   # one vote per frame


def test_node_with_hidden_floor_around_it_is_not_seen():
    # a chair 2 m ahead: its centroid (0.6 m up) shows, but a low table in front hides the floor
    chair = camera_points_to_world(640.0, 360.0, 2.0, POSE, K)
    chair[2] = 0.6
    u, v, _ = world_points_to_camera(chair[None], POSE, K)
    depth = np.full((720, 1280), 1.2)              # the table's front, 1.2 m ahead ...
    depth[: int(v[0]) + 10] = 9.0                  # ... reaches up to just below the chair's centroid
    assert visible_nodes({"chair": chair}, [(POSE, depth)], K, (1280, 720)) == set()
    open_room = np.full((720, 1280), 9.0)
    assert visible_nodes({"chair": chair}, [(POSE, open_room)], K, (1280, 720)) == {"chair"}


def test_parse_matches_names_the_target_nodes_only_when_the_answer_is_one():
    ids = {"vase_0", "vase_1", "table_0"}
    call = '\nCALL: tool_navigate_to_receptacle("vase_1")'
    assert parse_matches("THOUGHT: x\nMATCHES: vase_1" + call, ids, "vase_1") == ["vase_1"]
    assert parse_matches("THOUGHT: x\nMATCHES: [vase_0, vase_1]" + call, ids, "vase_1") == ["vase_0", "vase_1"]
    assert parse_matches("THOUGHT: x\nMATCHES: none" + call, ids, "vase_1") == []
    assert parse_matches("THOUGHT: x" + call, ids, "vase_1") == []
    # the answer is only a likely place
    assert parse_matches("THOUGHT: x\nMATCHES: vase_0" + call, ids, "table_0") == []
    assert parse_response("THOUGHT: x\nMATCHES: vase_1" + call, ids) == ("x", "vase_1")


def test_a_node_behind_the_robot_is_not_seen_by_standing_next_to_it():
    depth = np.full((720, 1280), 0.5)
    x, y, yaw = POSE[:3]
    at = lambda d: (x + d * np.cos(yaw), y + d * np.sin(yaw), 0.1)  # noqa: E731
    assert visible_nodes({"front": at(0.9), "behind": at(-0.9)}, [(POSE, depth)], K, (1280, 720)) == {"front"}


def test_depth_on_the_mask_places_a_thin_object_in_front_of_the_wall():
    from scripts.verify_target import on_object

    depth = np.full((720, 1280), 4.3)       # the wall
    mask = np.zeros((720, 1280), bool)
    mask[300:500, 638:643] = True           # a thin neck, 3.2 m away
    depth[mask] = 3.2
    box = np.array([600.0, 300.0, 680.0, 500.0])
    wall, vase = localize([(POSE, depth, box)], K), localize([(POSE, *on_object(depth, (box, mask)))], K)
    assert abs(np.hypot(*(wall - vase)[:2]) - 1.1) < 1e-6


def test_a_detection_counts_where_the_memory_update_saw_the_target():
    from scripts.verify_target import backed_by_memory

    depth = np.full((720, 1280), 2.0)
    d = (POSE, depth, np.array([600.0, 300.0, 680.0, 500.0]))
    here = localize([d], K)
    far = here + np.array([1.0, 0.0, 0.0])
    assert backed_by_memory([0.1], [0.02], [d], [here], K, 0.5)[0] == 0.5      # named "toy", looks like the vase
    assert backed_by_memory([0.1], [-0.09], [d], [here], K, 0.5)[0] < 0.5      # a look-alike
    assert backed_by_memory([0.1], [0.02], [d], [far], K, 0.5)[0] < 0.5        # the update saw it elsewhere
