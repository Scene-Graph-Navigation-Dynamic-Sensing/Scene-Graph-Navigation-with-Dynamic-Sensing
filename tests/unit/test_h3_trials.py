"""The success rule of the H3 search trials (evaluation/dynamic/h3_isaac_trials.py), on layout 1's true positions."""
from evaluation.dynamic.h3_isaac_trials import judge

TRUTH = {"plant_stand_55": [3.874, 0.995], "vase_45": [4.61, 0.43], "chair_73": [5.699, 1.492], "chair_74": [5.696, 0.506]}


def test_a_find_on_another_object_is_no_success():
    assert not judge([3.908, 0.994, 0.753], TRUTH, ("vase_45",), 1.0)       # counted as a success by distance alone


def test_a_find_at_the_target_is():
    assert judge([4.5, 0.45, 0.17], TRUTH, ("vase_45",), 0.6)
    assert not judge([4.61, -0.43, 0.17], TRUTH, ("vase_45",), 0.6)         # nearest, but too far away


def test_either_of_two_equal_objects_counts():
    assert judge([5.611, 0.508, 0.523], TRUTH, ("chair_73", "chair_74"), 0.6)
    assert not judge([5.611, 0.508, 0.523], TRUTH, ("chair_73",), 1.0)


def test_a_small_object_beside_the_target_does_not_overrule_it():
    truth = {**TRUTH, "book_90": [5.21, 0.5]}
    assert judge([5.442, 0.877, 0.532], truth, ("chair_73", "chair_74"), 0.6)       # chair 0.45 m, book 0.44 m away


def test_nothing_found():
    assert not judge(None, TRUTH, ("vase_45",), 0.6) and not judge([], TRUTH, ("vase_45",), 0.6)
