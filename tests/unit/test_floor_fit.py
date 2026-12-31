import numpy as np

from dynamic_updates.covis_gate import hypotheses as H


def scene(floor_z, tilt=0.004):
    g = np.arange(0, 3, 0.02)
    x, y = (v.ravel() for v in np.meshgrid(g, g))
    floor = np.concatenate([np.c_[x, y, floor_z + tilt * x + dz] for dz in (0.0, 0.02)])
    b = np.arange(0, 0.2, 0.02)
    box = np.array([[1 + i, 1 + j, floor_z + tilt + 0.02 + k] for i in b for j in b for k in b])
    return np.concatenate([floor, box]), len(floor)


def cfg(**k):
    return {**H.DEFAULTS, **k}


def test_floor_off_zero_is_removed_and_the_box_on_it_stays_whole():
    for z in (0.09, 0.05, -0.06):
        pts, n = scene(z)
        out = H.clutter_clusters(pts, np.full(len(pts), -1), cfg(hyp_floor_fit=True))
        assert len(out) == 1 and (out[0]["rows"] >= n).all() and max(out[0]["extent"]) < 0.3


def test_no_floor_or_switched_off_keeps_plain_heights():
    pts, _ = scene(0.09)
    assert np.array_equal(H.height_above_floor(pts, cfg()), pts[:, 2])
    small = pts[(pts[:, 0] < 0.3) & (pts[:, 1] < 0.3)]
    assert np.array_equal(H.height_above_floor(small, cfg(hyp_floor_fit=True)), small[:, 2])
