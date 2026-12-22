"""evidence.background_groups: the reliable background voxels within the radius of each object."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dynamic_updates" / "covis_gate"))
import evidence as E  # noqa: E402


def _reference(pts, owner, reliable, targets, cfg):
    """The ball-query version this replaced."""
    bg_rows = np.where((owner == -1) & reliable)[0]
    tree = cKDTree(pts[bg_rows])
    out = {}
    for i in targets:
        mine = pts[owner == i]
        if len(mine) > 3000:
            mine = mine[np.random.default_rng(0).choice(len(mine), 3000, replace=False)]
        hits = tree.query_ball_point(mine, cfg["background_radius_m"])
        rows = np.unique(np.concatenate([np.asarray(h, np.int64) for h in hits])) if len(hits) else np.zeros(0, np.int64)
        if len(rows) >= cfg["background_min_voxels"]:
            out[i] = bg_rows[rows]
    return out


def test_same_groups_as_ball_queries():
    rng = np.random.default_rng(0)
    pts = np.round(rng.uniform(0, 3, (60000, 3)), 2)              # 1 cm grid, like the voxels
    owner = np.full(len(pts), -1)
    owner[(pts[:, 0] < 0.5) & (pts[:, 1] < 0.5)] = 0                   # object 0: a corner block (> 3000 voxels)
    owner[(np.abs(pts[:, 0] - 2) < 0.1) & (np.abs(pts[:, 1] - 2) < 0.1)] = 1   # object 1: a small post
    reliable = rng.uniform(size=len(pts)) > 0.2
    cfg = {"background_weight": 1.0, "background_radius_m": 0.15, "background_min_voxels": 20}
    got = E.background_groups(pts, owner, reliable, [0, 1, 2], cfg)
    ref = _reference(pts, owner, reliable, [0, 1, 2], cfg)
    assert sorted(got) == sorted(ref) == [0, 1]
    for i in ref:
        assert np.array_equal(np.sort(got[i]), np.sort(ref[i]))
