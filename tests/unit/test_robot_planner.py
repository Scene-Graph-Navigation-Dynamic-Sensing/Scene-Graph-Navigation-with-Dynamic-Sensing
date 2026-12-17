from types import SimpleNamespace

import pytest

pytest.importorskip("yaml")

from scripts.robot_planner import goal_message  # noqa: E402


def plan(target, node="table_0", cls="table"):
    return SimpleNamespace(navigation_target=target, receptacle_id=node, receptacle_class=cls)


def test_goal_carries_target_and_stop_distance():
    g = goal_message(7, plan([1.23456, -2.0, 0.8]), 1.0)
    assert g == {"id": 7, "x": 1.235, "y": -2.0, "z": 0.8, "stop_distance": 1.0,
                 "node": "table_0", "label": "table", "planner": "scene graph planner"}


def test_no_goal_without_a_usable_position():
    assert goal_message(1, plan(None), 1.0) is None
    assert goal_message(1, plan([]), 1.0) is None
    assert goal_message(1, plan([float("nan"), 0.0, 0.0]), 1.0) is None


def test_two_d_target_gets_zero_height():
    assert goal_message(1, plan([0.5, 0.5]), 0.8)["z"] == 0.0
