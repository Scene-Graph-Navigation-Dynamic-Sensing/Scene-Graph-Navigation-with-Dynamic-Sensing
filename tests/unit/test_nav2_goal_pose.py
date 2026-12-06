import math

import numpy as np

from navigation.nav2_goal_pose import map_pose_to_sim, standoff_pose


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
