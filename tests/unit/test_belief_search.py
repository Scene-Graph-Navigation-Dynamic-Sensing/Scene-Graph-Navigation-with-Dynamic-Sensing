"""The detection-only baseline's place score (task_planning/belief_search.py, CMAR-search eq. 3)."""
import pytest

from task_planning.belief_search import parse_likelihoods, selection_scores


def test_likelihoods_from_the_answer():
    got = parse_likelihoods("- bed_0: 7\ncoffee table_1: 10\nlamp_9: 5\nchair_0: 25", ["bed_0", "coffee table_1", "chair_0", "sofa_0"])
    assert got == {"bed_0": 0.7, "coffee table_1": 1.0, "chair_0": 1.0, "sofa_0": 0.0}


def test_eq3_by_hand():
    s = selection_scores({"a": 0.8, "b": 0.2}, {"a": 3.0, "b": 1.0})
    assert s["a"] == pytest.approx(0.4 * 0 + 0.4 * 1 + 0.2 * 0.8)
    assert s["b"] == pytest.approx(0.4 * 1 + 0.4 * 0 + 0.2 * 0.2)


def test_equal_distances_leave_the_likelihood_to_decide():
    s = selection_scores({"a": 0.1, "b": 0.9, "c": 0.5}, {"a": 0.0, "b": 0.0, "c": 0.0})
    assert max(s, key=s.get) == "b"


def test_one_place_left():
    assert selection_scores({"a": 0.0}, {"a": 2.0})["a"] == pytest.approx(1.0)
