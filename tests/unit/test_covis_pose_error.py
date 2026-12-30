"""evidence.classify_frame with pose_err_m: a voxel drawn beside its object is no evidence that the object left; an object
that did leave still is seen through."""
import sys
from pathlib import Path

import numpy as np
import pytest

R = Path(__file__).resolve().parents[2]
for p in ("dynamic_updates/covis_gate", "dynamic_updates/projection_method"):
    sys.path.insert(0, str(R / p))
import evidence as E  # noqa: E402
import theory as T  # noqa: E402
from frame_align import pose_offset  # noqa: E402

K = np.array([[200.0, 0, 80], [0, 200, 60], [0, 0, 1]])
CFG = {"max_depth_m": 6.0, "sigma0_m": 0.005, "sigma_k1": 0.01, "sigma_k2": 0.002, "residual": "signed", "colour_refine": True,
       "colour_thresh": 0.45, "pose_err_colour": 0.35}
RED, GREY = np.array([0.8, 0.1, 0.1]), np.array([0.6, 0.6, 0.6])


def frame(box=True, wall=3.0, left=70, colour=RED):
    """A grey wall 3 m away and a 20 px wide box at 2 m (20 cm), its left side at column `left`."""
    depth, rgb = np.full((120, 160), wall), np.tile(GREY, (120, 160, 1))
    if box:
        depth[50:70, left:left + 20], rgb[50:70, left:left + 20] = 2.0, colour
    ok = np.ones((120, 160), bool)
    return {"depth": depth, "rgb": rgb, "valid": ok, "mask": ok, "intrinsic": K, "pose": np.eye(4)}


def voxels():       # the box as the memory has it: columns 70 to 90
    u, v = np.meshgrid(np.arange(72, 89, 2), np.arange(52, 69, 2))
    return np.stack([(u.ravel() - 80) / 100, (v.ravel() - 60) / 100, np.full(u.size, 2.0)], 1)


def votes(o, err):
    p = voxels()
    out = E.classify_frame(o, p, np.tile(RED, (len(p), 1)), {**CFG, "pose_err_m": err})[3]
    return {k: int((out == v).sum()) for k, v in (("hit", T.HIT), ("through", T.THROUGH))}


def test_a_shifted_view_is_no_evidence_of_absence():
    o = frame(left=88)          # 18 px = 18 cm off
    assert votes(o, 0.0)["through"] > 60
    assert votes(o, 0.05)["through"] > 40       # the margin is smaller than the error
    assert votes(o, 0.25)["through"] == 0


def test_an_object_that_left_is_still_seen_through():
    assert votes(frame(box=False), 0.25) == votes(frame(box=False), 0.0) == {"hit": 0, "through": 81}


def test_another_thing_beside_it_does_not_hide_that_it_left():
    assert votes(frame(left=92, colour=np.array([0.1, 0.2, 0.8])), 0.25)["through"] == 81      # same depth, blue


def test_a_shift_along_one_surface_does_not_vote_by_colour():
    o = frame(wall=2.0, left=88)        # red patch on a grey wall at the same depth
    assert votes(o, 0.0)["through"] > 60 and votes(o, 0.25)["through"] == 0
    assert votes(frame(wall=2.0, box=False), 0.25)["through"] == 81       # the patch is really gone


def test_without_the_setting_nothing_changes():
    p, c = voxels(), np.tile(RED, (81, 1))
    a, b = E.classify_frame(frame(left=80), p, c, CFG), E.classify_frame(frame(left=80), p, c, {**CFG, "pose_err_m": 0.0})
    assert all((x == y).all() for x, y in zip(a, b)) and len(a[0]) == 81


def test_pose_offset():
    B = np.eye(4); B[:3, 3] = [0.03, 0.04, 0]
    assert pose_offset(np.random.default_rng(0).random((20, 3)), np.eye(4), B) == pytest.approx(0.05)


def test_a_voxel_on_a_person_is_known():
    import people
    p = voxels()
    o, mask = frame(), np.zeros((120, 160), bool)
    mask[50:70, 60:80] = True       # the left half of the box
    share = people.person_share(p, [(o["depth"], o["valid"], o["pose"], K, mask)] * 2, lambda z: 0.1 + 0 * z)
    left = p[:, 0] < -0.005
    assert (share[left] == 1).all() and (share[~left] == 0).all()
    assert (people.person_share(p, [(o["depth"] - 1, o["valid"], o["pose"], K, mask)], lambda z: 0.1 + 0 * z) == 0).all()   # hidden


def test_near_and_judged():
    import hypotheses as H
    p = np.array([[0, 0, 0], [0.1, 0, 0], [1, 0, 0]], float)
    assert H.near_any(p, p[:1], 0.15).tolist() == [True, True, False]
    assert not H.near_any(p, p[:1], 0.0).any() and not H.near_any(p, p[:0], 0.15).any()
    tot = np.array([[0, 4, 0], [1, 1, 9], [4, 0, 0], [0, 9, 0]])
    assert H.judged_voxels(np.arange(4), tot, np.array([True, True, True, False]), 4) == 2
