"""decide.ExcludingTree answers like a tree built over the kept points only."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dynamic_updates" / "covis_gate"))
import decide as D  # noqa: E402


def _check(pts, excluded, queries, bound, k=16):
    ref_d, _ = cKDTree(pts[~excluded]).query(queries, k=1, distance_upper_bound=bound)
    d, _ = D.ExcludingTree(cKDTree(pts), excluded, k=k).query(queries, k=1, distance_upper_bound=bound)
    assert np.array_equal(np.isinf(ref_d), np.isinf(d))
    assert np.allclose(ref_d[np.isfinite(ref_d)], d[np.isfinite(d)])


def test_matches_tree_over_kept_points():
    rng = np.random.default_rng(0)
    pts = rng.uniform(0, 1, (5000, 3))
    excluded = pts[:, 0] < 0.5                         # half the points left out
    queries = rng.uniform(0, 1, (400, 3))
    _check(pts, excluded, queries, 0.05)


def test_dense_excluded_cluster_falls_back_to_ball_query():
    rng = np.random.default_rng(1)
    cluster = rng.normal(0, 0.005, (200, 3))           # 200 excluded points around the origin
    kept = np.array([[0.03, 0.0, 0.0]])                # one kept point beyond the 16 nearest, inside the bound
    pts = np.vstack([cluster, kept])
    excluded = np.r_[np.ones(200, bool), False]
    _check(pts, excluded, np.zeros((1, 3)), 0.05)
    _check(pts, excluded, np.zeros((1, 3)), 0.02)      # kept point outside the bound: inf


def test_nothing_excluded_is_the_plain_tree():
    rng = np.random.default_rng(2)
    pts = rng.uniform(0, 1, (1000, 3))
    _check(pts, np.zeros(len(pts), bool), rng.uniform(0, 1, (50, 3)), 0.05)
