"""An object is only "on" something whose top meets its base."""
from shapely.geometry import box

from scene_graph.builder.dovsg_relations import _find_support


def _info(class_id, lower_z, upper_z, footprint=box(0, 0, 1, 1)):
    return {"ins_obj": {"class_id": class_id}, "lower_z": lower_z, "base_z": lower_z,
            "upper_z": upper_z, "alpha_shape": footprint}


def _support(child, *others):
    mapping = {i["ins_obj"]["class_id"]: i for i in (child, *others)}
    found, _ = _find_support(child["ins_obj"]["class_id"], child, mapping, 0.1, 0.10, 0.15)
    return None if found is None else found["class_id"]


def test_object_resting_on_a_desk_top_is_on_it():
    assert _support(_info("laptop", 0.81, 1.0), _info("desk", 0.0, 0.90)) == "desk"


def test_object_floating_above_a_low_object_is_not_on_it():
    # a chair's reconstructed part 22 cm above a flip flop on the floor
    assert _support(_info("chair", 0.38, 1.0), _info("flip flop", 0.0, 0.16)) is None


def test_object_sunk_into_a_taller_one_is_not_on_it():
    # a laptop whose base is 22 cm below the other object's top
    assert _support(_info("laptop", 0.83, 1.0), _info("person", 0.38, 1.05)) is None


def test_the_support_whose_top_meets_the_base_wins():
    assert _support(_info("mug", 0.91, 1.0), _info("rug", 0.0, 0.02), _info("table", 0.0, 0.90)) == "table"


def test_reports_whether_anything_lies_beneath():
    chair = _info("chair", 0.38, 1.0)
    mapping = {"chair": chair, "flip flop": _info("flip flop", 0.0, 0.16)}
    assert _find_support("chair", chair, mapping, 0.1, 0.10, 0.15) == (None, True)
    desk = _info("desk", 0.45, 0.9)
    assert _find_support("desk", desk, {"desk": desk}, 0.1, 0.10, 0.15) == (None, False)


# ── surfaces the camera never sees: the local top under the object ──
import numpy as np  # noqa: E402

from scene_graph.builder.dovsg_relations import _xy_keys  # noqa: E402


def _with_points(info, points):
    pts = np.asarray(points, dtype=float)
    keys = _xy_keys(pts)
    return {**info, "points": pts, "xy_keys": keys, "xy_cells": np.unique(keys)}


def _grid(x0, x1, y0, y1, z, step=0.02):
    xs, ys = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    return np.c_[xs.ravel(), ys.ravel(), np.full(xs.size, z)]


def _sofa(seat_hole=True):
    """Seat at z 0.45 over x 0-2, backrest up to 0.9 at y 0.8-1; with seat_hole the
    seat under the cushion (x 0.5-1.0, y 0.1-0.6) was never seen."""
    seat = _grid(0, 2, 0, 0.8, 0.45)
    if seat_hole:
        seat = seat[~((seat[:, 0] > 0.45) & (seat[:, 0] < 1.05) & (seat[:, 1] > 0.05) & (seat[:, 1] < 0.65))]
    front = _grid(0, 2, 0, 0.02, 0.30)                   # the seat's front face, seen from the room
    back = np.vstack([_grid(0, 2, 0.8, 1.0, z) for z in (0.6, 0.75, 0.9)])
    pts = np.vstack([seat, front, back, _grid(0, 2, 0, 1.0, 0.0)])
    return _with_points(_info("sofa", 0.0, 0.9, box(0, 0, 2, 1)), pts)


def _cushion():
    pts = np.vstack([_grid(0.5, 1.0, 0.0, 0.6, z) for z in (0.52, 0.6, 0.68)])
    return _with_points(_info("cushion", 0.52, 0.68, box(0.5, 0.0, 1.0, 0.6)), pts)


def test_cushion_on_a_sofa_seat_is_on_the_sofa_not_beside_its_backrest():
    # global top 0.9 (backrest) is 0.38 m above the cushion's base: the plain test fails;
    # under the cushion the seat's seen edge is 0.07 m below it
    child, sofa = _cushion(), _sofa()
    mapping = {"cushion": child, "sofa": sofa}
    assert _find_support("cushion", child, mapping, 0.1, 0.10, 0.15)[0] is None
    found, _ = _find_support("cushion", child, mapping, 0.1, 0.10, 0.15, occluded_max_gap_m=0.10)
    assert found["class_id"] == "sofa"


def test_local_top_does_not_reach_across_large_gaps():
    child = _cushion()
    low = _with_points(_info("rug", 0.0, 0.02, box(0, 0, 2, 1)), _grid(0, 2, 0, 1.0, 0.01))
    mapping = {"cushion": child, "rug": low}
    assert _find_support("cushion", child, mapping, 0.1, 0.10, 0.15, occluded_max_gap_m=0.10)[0] is None
