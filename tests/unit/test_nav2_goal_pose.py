import math

import numpy as np

from navigation.nav2_goal_pose import map_pose_to_sim, ring_pose, safe_pose, standoff_pose, ways_out
from scripts.nav2_goal import StandStill, describe_commands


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


def test_way_out_is_back_along_the_trail_first():
    trail = [(0.05 * i, 0.0) for i in range(41)]                 # walked 2 m along x, stuck at its end
    x, y, name = ways_out((2.0, 0.0, 0.0), trail)[0]
    assert name == "the way it came" and math.isclose(x, 1.5, abs_tol=0.051) and y == 0.0


def test_way_out_uses_an_earlier_walk_when_this_one_hardly_moved():
    earlier = [(1.0, 0.1 * i) for i in range(11)]                # walked along y, then a walk that stuck at once
    x, y, name = ways_out((1.0, 1.0, 0.0), earlier + [(1.0, 1.0), (1.02, 1.01)])[0]
    assert name == "the way it came" and math.isclose(y, 0.5, abs_tol=0.01)


def test_way_out_without_a_usable_trail_takes_the_side_with_most_room():
    assert [w[2] for w in ways_out((0.0, 0.0, 0.0), [])] == ["back", "left", "right", "forward"]
    assert ways_out((0.0, 0.0, 0.0), [(5.0, 0.0)])[0][2] == "back"        # trail too far away
    room = {(-0.4, 0.0): 0.1, (0.0, 0.4): 0.3, (0.0, -0.4): 0.9, (0.4, 0.0): 0.0}
    ways = ways_out((0.0, 0.0, 0.0), [], lambda x, y: room[(round(x, 1) + 0.0, round(y, 1) + 0.0)])
    assert [w[2] for w in ways] == ["right", "left"]


def test_stand_still_counts_until_the_robot_moves_or_turns():
    s = StandStill()
    assert s.update(0, 0, 0, 10) == 0
    assert s.update(0.03, 0, 0.1, 18) == 8                       # sways, does not walk
    assert s.update(0.06, 0, 0, 19) == 0                         # 6 cm
    assert s.update(0.06, 0, math.radians(11), 25) == 0          # turned
    assert s.update(0.06, 0, math.radians(11) - 2 * math.pi, 30) == 5


def test_slow_creep_is_not_standing_still():
    s = StandStill()
    assert max(s.update(0.01 * t, 0, 0, t) for t in range(60)) <= 6


def test_describe_commands():
    assert describe_commands([]) == "no speed command"
    assert "100% walk, 0% turn" in describe_commands([(0, 0.3, 0, 0), (1, 0.3, 0, 0)])
    assert "0% walk, 100% turn" in describe_commands([(0, 0.0, 0, 0.8)])


def test_a_pose_that_sees_the_target():
    from navigation.nav2_goal_pose import ring_pose, sees
    free = np.ones((80, 80), bool)                       # 4 x 4 m, 5 cm cells; a wall at x = 1.5 up to y = 2.6
    free[:52, 30] = False
    o, goal = (0.0, 0.0), (2.0, 2.0)
    assert not sees(free, 0.05, o, (0.9, 2.0), goal) and sees(free, 0.05, o, (3.0, 2.0), goal)
    blind = ring_pose(free, 0.05, o, goal, (0.5, 2.0), 1.0)
    clear = ring_pose(free, 0.05, o, goal, (0.5, 2.0), 1.0, sight=True)
    assert not sees(free, 0.05, o, blind[:2], goal) and sees(free, 0.05, o, clear[:2], goal)
    free[:, 30] = free[:, 50] = free[30, 30:51] = free[50, 30:51] = False      # walled in on every side
    assert ring_pose(free, 0.05, o, goal, (0.5, 2.0), 1.0, sight=True) is None
