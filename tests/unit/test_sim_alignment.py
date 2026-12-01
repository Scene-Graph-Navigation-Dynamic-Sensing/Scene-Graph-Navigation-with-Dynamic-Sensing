"""navigation/sim_alignment.py: map frame -> Isaac Sim frame."""
import json
import math

import numpy as np

from navigation import sim_alignment as sa


def _rot_x(deg):
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def test_replica_scene_from_name():
    assert sa.replica_scene_from_name("replica_room_2_final") == "room_2"
    assert sa.replica_scene_from_name("replica_office_0") == "office_0"
    assert sa.replica_scene_from_name("replica_apartment_0_x") == "apartment_0"
    assert sa.replica_scene_from_name("synth_stride2_test_v5") is None
    assert sa.replica_scene_from_name("lap_in_1_m2f") is None


def test_quaternion_matches_rotation():
    half = math.radians(10) / 2
    R = sa.quat_wxyz_to_matrix([math.cos(half), math.sin(half), 0.0, 0.0])
    assert np.allclose(R, _rot_x(10))


def test_replica_scan_to_sim_matches_create_replica_env():
    # sim = R(orient) @ scan + (0, 0, clearance - floor_z)
    cfg = {"orient": [math.cos(0.05), math.sin(0.05), 0.0, 0.0], "floor_z": -1.5}
    T = sa.replica_scan_to_sim(cfg)
    p = np.array([1.0, 2.0, 3.0])
    expected = sa.quat_wxyz_to_matrix(cfg["orient"]) @ p + [0, 0, sa.REPLICA_FLOOR_CLEARANCE + 1.5]
    assert np.allclose(sa.apply(T, p)[0], expected)


def test_map_to_sim_recovers_scan_points(tmp_path):
    # a tilted scan: the sim levels it one way, gravity alignment another (same tilt,
    # different floor offset); a map point must land where the sim put the scan point
    rng = np.random.default_rng(0)
    scan = rng.uniform(-3, 3, (50, 3))
    T_align = np.eye(4)
    T_align[:3, :3] = _rot_x(-8.7)
    T_align[:3, 3] = [0.1, -0.2, 2.06]
    cfg = {"orient": [math.cos(math.radians(-8.7) / 2), math.sin(math.radians(-8.7) / 2), 0, 0], "floor_z": -2.06}
    S = sa.replica_scan_to_sim(cfg)
    map_pts = sa.apply(T_align, scan)
    T = sa.map_to_sim_transform(T_align, S)
    assert np.allclose(sa.apply(T, map_pts), sa.apply(S, scan))
    # and the gravity alignment alone (the follower's old assumption) does not
    assert not np.allclose(sa.apply(np.linalg.inv(T_align), map_pts), sa.apply(S, scan), atol=0.05)


def test_follower_alignment_is_inverse(tmp_path):
    # waypoint_follower.py computes p_sim = inv(transform) @ p_map
    T = np.eye(4)
    T[:3, :3] = _rot_x(5)
    T[:3, 3] = [1, 2, 3]
    out = sa.write_follower_alignment(T, tmp_path / "a.json", scene="x")
    stored = np.asarray(json.loads(out.read_text())["transform"])
    assert np.allclose(np.linalg.inv(stored), T)


def test_sim_recorded_scene_uses_gravity_alignment_only(tmp_path):
    T_align = np.eye(4)
    T_align[2, 3] = 0.7
    (tmp_path / "gravity_alignment.json").write_text(json.dumps({"transform": T_align.tolist()}))
    T = sa.scene_map_to_sim(tmp_path, replica_scene=None)
    assert np.allclose(T, np.linalg.inv(T_align))
