"""Unit tests that need no data and no GPU:  python -m pytest tracking_3d/tests -q  (or python -m tracking_3d.tests.test_units)"""
import numpy as np

from tracking_3d.association.scoring import assign
from tracking_3d.eval.metrics import evaluate, idf1
from tracking_3d.geometry import shape


def test_assign_prefers_match_over_new():
    S = np.array([[0.9, 0.1], [0.2, 0.25]])
    a = assign(S, new_threshold=0.3)
    assert a[0] == 0                # strong match
    assert a[1] == -1               # every score below the new-object threshold -> new


def test_assign_one_node_per_detection():
    S = np.array([[0.9], [0.8]])
    a = assign(S, 0.3)
    assert sorted(a.tolist()) == [-1, 0]


def test_fit_zero_for_same_shape():
    rng = np.random.default_rng(0)
    V = rng.uniform(-0.2, 0.2, (200, 3)).astype(np.float32)
    sp = shape.spacing(V)
    assert shape.fit(V, V, sp) < 1e-6
    assert shape.fit(V + 2.0, V, sp) > 1.0       # far apart


def test_align_undoes_a_shift():
    rng = np.random.default_rng(1)
    V = rng.uniform(-0.3, 0.3, (300, 3)).astype(np.float32)
    sp = shape.spacing(V)
    P = V[:64] + np.array([1.5, -0.7, 0.0], np.float32)          # moved object
    assert shape.align(P, V, sp) < shape.fit(P, V, sp)
    assert shape.align(P, V, sp) < 1.0


def test_idf1_and_switches():
    gt = np.array([1, 1, 1, 2, 2, 2])
    df = np.array([0, 1, 2, 0, 1, 2])
    assert idf1(gt, np.array([5, 5, 5, 6, 6, 6])) == 1.0
    r = evaluate(gt, df, np.arange(3), np.array([5, 7, 7, 6, 6, 6]))
    assert r["id_switches"] == 1 and r["n_tracks"] == 3


if __name__ == "__main__":          # without pytest
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
