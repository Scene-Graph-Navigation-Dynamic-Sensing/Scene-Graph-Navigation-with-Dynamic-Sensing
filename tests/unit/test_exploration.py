import itertools
import math

import numpy as np

from navigation.exploration import (FREE, OCCUPIED, UNKNOWN, ExplorationGrid, ExploreParams, _held_karp,
                                    _tour_time, clusters, coverage, frame_to_grid, frontier_mask, plan_next,
                                    quality_mask, traversability, visible_cells)

RES = 0.05


def _cell_state(grid, xy):
    c = grid.to_cell(xy)[0]
    return grid.state()[c[1], c[0]]


# ---- the grid ----

def test_ray_to_a_wall_frees_the_way_and_marks_the_wall():
    g = ExplorationGrid.around((0, 0), half_size=3, resolution=RES)
    g.integrate((0.0, 0.0, 0.5), [[2.0, 0.02, 0.5]])
    assert _cell_state(g, (1.0, 0.02)) == FREE
    assert _cell_state(g, (2.0, 0.02)) == OCCUPIED
    assert _cell_state(g, (2.5, 0.02)) == UNKNOWN
    assert _cell_state(g, (1.0, 1.0)) == UNKNOWN


def test_floor_hit_frees_its_own_cell_and_far_hits_stop_at_max_range():
    g = ExplorationGrid.around((0, 0), half_size=8, resolution=RES, max_range=4.0)
    g.integrate((0.0, 0.0, 0.5), [[1.5, 0.02, 0.0], [0.02, 6.0, 0.5]])
    assert _cell_state(g, (1.5, 0.02)) == FREE
    assert _cell_state(g, (0.02, 3.9)) == FREE
    assert _cell_state(g, (0.02, 4.3)) == UNKNOWN
    assert _cell_state(g, (0.02, 6.0)) == UNKNOWN          # too far to call occupied


def test_points_outside_the_height_band_are_ignored():
    g = ExplorationGrid.around((0, 0), half_size=3, resolution=RES)
    g.integrate((0.0, 0.0, 0.5), [[2.0, 0.02, 2.2]])      # ceiling
    assert _cell_state(g, (1.0, 0.02)) == UNKNOWN


def test_occupied_hit_wins_over_a_ray_through_the_same_cell():
    g = ExplorationGrid.around((0, 0), half_size=3, resolution=RES)
    g.integrate((0.0, 0.0, 0.5), [[1.0, 0.02, 0.5], [2.0, 0.02, 0.0]])
    assert _cell_state(g, (1.0, 0.02)) == OCCUPIED


def test_close_hits_are_marked_seen_close():
    g = ExplorationGrid.around((0, 0), half_size=5, resolution=RES, close_range=2.5)
    g.integrate((0.0, 0.0, 0.5), [[2.0, 0.02, 0.5], [0.02, 3.5, 0.5]])
    near, far = g.to_cell([[2.0, 0.02], [0.02, 3.5]])
    assert g.close_seen[near[1], near[0]] and not g.close_seen[far[1], far[0]]


def test_frame_to_grid_projects_a_flat_wall():
    # camera 2 m in front of a wall: every pixel has depth 2 m (optical axis)
    g = ExplorationGrid.around((0, 0), half_size=4, resolution=RES)
    depth = np.full((72, 128), 2.0, np.float32)
    K = (44.8, 44.8, 64.0, 36.0)
    frame_to_grid(g, (0.0, 0.0, 0.0, 0.4), depth, K, stride=4)
    s = g.state()
    occ_x = g.to_xy(np.argwhere(s == OCCUPIED)[:, ::-1])[:, 0]
    assert len(occ_x) and np.allclose(occ_x, 2.35, atol=0.06)    # camera mount is 0.35 m ahead of the base


# ---- traversability and targets ----

def test_traversability_keeps_hard_radius_and_charges_the_soft_band():
    s = np.full((40, 40), FREE, np.int8)
    s[:, 20] = OCCUPIED
    tr = traversability(s, RES, hard_radius=0.25, soft_radius=0.45)
    assert not tr.traversable[10, 16]                   # 0.20 m from the wall
    assert tr.traversable[10, 14] and tr.cost[10, 14] > 1   # 0.30 m: allowed, costs more
    assert tr.cost[10, 5] == 1                          # 0.75 m: plain floor


def test_frontier_is_free_next_to_unknown_and_long_ones_split():
    s = np.full((40, 80), UNKNOWN, np.int8)
    s[:, :40] = FREE
    f = frontier_mask(s)
    assert f[:, 39].all() and f.sum() == 40
    parts = clusters(f, min_cells=4, max_extent_cells=15)
    assert len(parts) >= 3 and sum(len(p) for p in parts) == 40


def test_quality_targets_are_surfaces_not_seen_close():
    s = np.full((20, 20), FREE, np.int8)
    s[:, 10] = OCCUPIED
    seen = np.zeros_like(s, bool)
    seen[:10, 10] = True
    q = quality_mask(s, seen)
    assert q[15, 10] and not q[5, 10] and q.sum() == 10


def test_view_stops_at_walls_and_peeks_into_unknown():
    s = np.full((60, 60), FREE, np.int8)
    s[:, 40] = OCCUPIED                       # wall at x = 2.0 m
    s[:, 41:] = UNKNOWN
    s[:5, :] = UNKNOWN
    seen = visible_cells(s, (10.5, 30.5), 0.0, RES, fov=math.radians(20), max_range=4.0)
    ix = seen % 60
    assert ix.max() == 40                     # the wall is seen, nothing behind it
    s2 = s.copy()
    s2[:, 20:] = UNKNOWN
    seen2 = visible_cells(s2, (10.5, 30.5), 0.0, RES, fov=math.radians(10), max_range=4.0, peek=0.5)
    assert (seen2 % 60).max() <= 20 + int(0.5 / (RES / 2)) // 2 + 1


# ---- order ----

def test_held_karp_matches_brute_force():
    rng = np.random.default_rng(0)
    n = 6
    start = rng.uniform(1, 10, n)
    T = rng.uniform(1, 10, (n, n))
    best = min(itertools.permutations(range(n)), key=lambda o: _tour_time(list(o), start, T))
    assert math.isclose(_tour_time(_held_karp(start, T), start, T), _tour_time(list(best), start, T))


# ---- the whole loop in a made-up room ----

def _room():
    """True map, 0.05 m cells: an L-shaped flat (6 x 4 m room + 2 x 3 m side room
    through a 1 m door) with a 1 x 0.6 m table and a sofa."""
    occ = np.zeros((160, 200), bool)            # y 0..8 m, x 0..10 m in the grid of the test
    def box(x0, y0, x1, y1):
        occ[int(y0 / RES):int(y1 / RES), int(x0 / RES):int(x1 / RES)] = True
    box(1, 1, 7.1, 1.1); box(1, 5, 7.1, 5.1); box(1, 1, 1.1, 5.1); box(7, 1, 7.1, 2.5); box(7, 3.5, 7.1, 5.1)
    box(7, 0, 9.1, 0.1); box(7, 0, 7.1, 1.1); box(9, 0, 9.1, 6.1); box(7, 6, 9.1, 6.1); box(7, 5, 7.1, 6.1)
    box(3.5, 2.7, 4.5, 3.3)                     # table
    box(1.2, 4.3, 3.0, 4.9)                     # sofa against the wall
    return occ


def _scan(grid, occ, pose, fov=math.radians(100), n_rays=120, max_range=5.0):
    """A fake depth frame: one ray per column; a wall point (z 0.5) where the
    ray hits, floor points (z 0) every 0.1 m before it."""
    x, y, yaw = pose[:3]
    pts = []
    for a in yaw + np.linspace(-fov / 2, fov / 2, n_rays):
        for t in np.arange(0.1, max_range, RES / 2):
            px, py = x + t * math.cos(a), y + t * math.sin(a)
            ix, iy = int(px / RES), int(py / RES)
            if not (0 <= iy < occ.shape[0] and 0 <= ix < occ.shape[1]) or occ[iy, ix]:
                pts.append((px, py, 0.5))
                break
            if abs((t / 0.1) - round(t / 0.1)) < 1e-6:
                pts.append((px, py, 0.0))
    grid.integrate((x, y, 0.5), pts, robot_xy=(x, y))


def test_exploration_maps_the_whole_flat_and_stops():
    occ = _room()
    truth_free = ~__import__("scipy").ndimage.binary_dilation(occ, iterations=1)
    inside = np.zeros_like(occ)
    inside[int(1.1 / RES):int(5 / RES), int(1.1 / RES):int(7 / RES)] = True
    inside[int(0.1 / RES):int(6 / RES), int(7.1 / RES):int(9 / RES)] = True
    target = truth_free & inside
    g = ExplorationGrid.around((5.0, 4.0), half_size=5.0, resolution=RES)
    pose = [2.0, 2.0, 0.0]
    for a in np.linspace(0, 2 * np.pi, 4, endpoint=False):     # the start turn
        _scan(g, occ, (pose[0], pose[1], a))
    walked, rounds = 0.0, 0
    for rounds in range(1, 40):
        plan = plan_next(g, pose, ExploreParams(quality=False))
        if plan is None:
            break
        pts = np.asarray([pose[:2]] + plan.path_xy)
        walked += float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):      # look while walking
            _scan(g, occ, (bx, by, math.atan2(by - ay, bx - ax)))
        pose = [plan.goal.xy[0], plan.goal.xy[1], plan.goal.yaw]
        _scan(g, occ, pose)
    else:
        raise AssertionError("exploration did not finish")
    s = g.state()
    # grid of the test and grid of the explorer are offset by the explorer's origin (0, -1)
    oy = int(round(-g.origin[1] / RES))
    known = s[oy:oy + occ.shape[0], :occ.shape[1]] == FREE
    frac = (known & target).sum() / target.sum()
    assert frac > 0.9, frac
    assert walked < 60, walked
    assert coverage(g)["free_m2"] > 0.9 * target.sum() * RES ** 2


def test_quality_pass_sends_the_robot_closer_to_far_surfaces():
    occ = _room()
    g = ExplorationGrid.around((5.0, 4.0), half_size=5.0, resolution=RES, close_range=1.0)
    for a in np.linspace(0, 2 * np.pi, 4, endpoint=False):
        _scan(g, occ, (2.0, 2.0, a))
    plan = None
    for _ in range(40):
        plan = plan_next(g, [2.0, 2.0, 0.0], ExploreParams(quality=True))
        if plan is None or plan.phase == "quality":
            break
        _scan(g, occ, (plan.goal.xy[0], plan.goal.xy[1], plan.goal.yaw))
    assert plan is not None and plan.phase == "quality"
    assert plan.goal.gain >= 6


def test_small_unknown_holes_are_not_frontiers():
    s = np.full((40, 40), FREE, np.int8)
    s[10:12, 10:12] = UNKNOWN                 # a 4-cell gap between rays
    s[:, 30:] = UNKNOWN                       # real unknown space
    f = frontier_mask(s, min_hole_cells=20)
    assert not f[9:13, 9:13].any() and f[:, 29].all()
