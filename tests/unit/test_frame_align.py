"""Per-frame alignment (dynamic_updates/covis_gate/frame_align.py): takes out pose drift, leaves a real change alone."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("open3d")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dynamic_updates" / "covis_gate"))
import frame_align as FA  # noqa: E402

CFG = {**FA.DEFAULTS, "frame_fit_distance_m": 0.03}


def room(rng, n=20000):
    """A floor and two walls of a 4 x 3 m corner."""
    a, b = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    k = rng.integers(0, 3, n)[:, None]
    return np.where(k == 0, np.c_[4 * a, 3 * b, 0 * a], np.where(k == 1, np.c_[4 * a, 0 * a, 2 * b], np.c_[0 * a, 3 * a, 2 * b]))


def drift(shift, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    T = np.eye(4); T[:2, :2] = [[c, -s], [s, c]]; T[:3, 3] = shift
    return T


def test_drift_is_taken_out():
    rng = np.random.default_rng(0)
    anchors = FA.anchor_cloud(room(rng, 60000))
    true = room(rng, 6000); D = drift([0.10, -0.06, 0.02], 2.0)
    T, row = FA.align_points(true @ D[:3, :3].T + D[:3, 3], anchors, 0.03, CFG)
    assert row["used"] and row["fit_after"] > 0.95
    left = (true @ (T @ D)[:3, :3].T + (T @ D)[:3, 3]) - true
    assert np.median(np.linalg.norm(left, axis=1)) < 0.01


def test_a_new_object_does_not_pull_the_frame():
    rng = np.random.default_rng(1)
    anchors = FA.anchor_cloud(room(rng, 60000))
    box = rng.uniform([1.5, 1.0, 0.0], [1.9, 1.4, 0.4], (1500, 3))
    T, _ = FA.align_points(np.r_[room(rng, 6000), box], anchors, 0.03, CFG)
    assert np.abs(T[:3, 3]).max() < 0.01


def test_a_large_correction_is_refused():
    rng = np.random.default_rng(2)
    anchors = FA.anchor_cloud(room(rng, 60000))
    T, row = FA.align_points(room(rng, 6000) + [0.1, 0.1, 0.1], anchors, 0.03, {**CFG, "frame_icp_max_m": 0.02})
    assert not row["used"] and np.array_equal(T, np.eye(4))


def test_map_frame_keeps_the_robots_poses():
    o = {0: {"c2b": drift([1.0, 2.0, 0.3], 30.0)}}
    r = FA.map_frame_poses(o)
    assert np.allclose(o[0]["pose"], o[0]["c2b"]) and r["scale"] == 1.0 and r["demoted"] == []


def test_a_visit_with_drifting_poses_is_straightened():
    from scripts.align_visit_poses import align_visit
    rng = np.random.default_rng(3)
    true = [drift([0.05 * k, 0.03 * k, 0.4], 3.0 * k) for k in range(5)]
    cams = []
    for T in true:
        w = room(rng, 6000); cams.append((w - T[:3, 3]) @ T[:3, :3])
    noisy = [drift([0.02 * k, -0.015 * k, 0.0], 0.7 * k) @ T for k, T in enumerate(true)]
    got, rows = align_visit(noisy, cams, CFG)
    assert all(r["used"] for r in rows)
    assert max(np.linalg.norm(a[:3, 3] - b[:3, 3]) for a, b in zip(noisy, true)) > 0.05
    assert max(np.linalg.norm(a[:3, 3] - b[:3, 3]) for a, b in zip(got, true)) < 0.015


def test_the_aligned_visit_goes_back_to_the_map_frame():
    from scripts.align_visit_poses import back_to_map_frame
    robot = [drift([0.3 * k, 0.1 * k * k, 0.4], 20.0 * k) for k in range(6)]
    got = back_to_map_frame([drift([0.5, -0.2, 0.1], 12.0) @ p for p in robot], robot)
    assert np.allclose(got, robot, atol=1e-9)
