import math

import numpy as np

from navigation.nav2_goal_pose import map_pose_to_sim, ring_pose, safe_pose, standoff_pose


def test_stops_on_the_path_at_the_stop_distance_facing_the_goal():
    wps = [(0, 0, 0), (4, 0, 0)]
    x, y, yaw = standoff_pose(wps, (4.0, 0.0), 1.0)
    assert math.isclose(x, 3.0, abs_tol=1e-9) and math.isclose(y, 0.0) and math.isclose(yaw, 0.0)


def test_already_close_stays_and_faces_the_goal():
    x, y, yaw = standoff_pose([(0, 0, 0), (0.5, 0, 0)], (0.0, 0.8), 1.0)
    assert (x, y) == (0.0, 0.0) and math.isclose(yaw, math.pi / 2)


def test_no_goal_keeps_the_last_waypoint_and_heading():
    assert standoff_pose([(0, 0, 0), (1, 2, 0.7)], None, 1.0) == (1.0, 2.0, 0.7)


def test_map_to_sim_inverts_the_alignment():
    c, s = math.cos(0.3), math.sin(0.3)
    T = np.array([[c, -s, 0, 1.0], [s, c, 0, -2.0], [0, 0, 1, 0], [0, 0, 0, 1]])   # sim -> map
    x, y, yaw = map_pose_to_sim((1.0, -2.0, 0.3), T)
    assert math.isclose(x, 0.0, abs_tol=1e-9) and math.isclose(y, 0.0, abs_tol=1e-9)
    assert math.isclose(yaw, 0.0, abs_tol=1e-9)


def test_ring_pose_is_free_near_the_robot_and_faces_the_goal():
    free = np.ones((100, 100), bool)          # 5 x 5 m, origin (0, 0)
    free[:, 40:60] = False                    # a wall band x 2-3 m
    x, y, yaw = ring_pose(free, 0.05, (0.0, 0.0), (2.5, 2.5), (4.5, 2.5), 1.0)
    assert x > 3.0                            # robot's side of the wall
    assert math.isclose(math.hypot(x - 2.5, y - 2.5), 1.0, abs_tol=0.3)
    assert math.cos(yaw - math.atan2(2.5 - y, 2.5 - x)) > 0.99


def test_safe_pose_moves_off_the_wall_and_keeps_facing_the_goal():
    free = np.ones((100, 100), bool)
    free[:, :20] = False                      # wall x < 1 m
    x, y, yaw = safe_pose(free, 0.05, (0.0, 0.0), (1.1, 2.5, 0.0), (0.5, 2.5), 0.45)
    assert x >= 1.4 and math.isclose(y, 2.5, abs_tol=0.05)
    assert math.cos(yaw - math.pi) > 0.99
    assert safe_pose(free, 0.05, (0.0, 0.0), (3.0, 2.5, 0.3), (0.5, 2.5), 0.45) == (3.0, 2.5, 0.3)


def test_ring_pose_avoids_the_side_that_did_not_work():
    free = np.ones((100, 100), bool)
    first = ring_pose(free, 0.05, (0.0, 0.0), (2.5, 2.5), (4.5, 2.5), 1.0)
    other = ring_pose(free, 0.05, (0.0, 0.0), (2.5, 2.5), (4.5, 2.5), 1.0, avoid=first[:2])
    assert np.hypot(other[0] - first[0], other[1] - first[1]) >= 0.8
    assert abs(np.hypot(other[0] - 2.5, other[1] - 2.5) - 1.0) < 1e-6
