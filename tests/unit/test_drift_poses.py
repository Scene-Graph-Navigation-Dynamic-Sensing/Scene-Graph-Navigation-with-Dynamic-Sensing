import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evaluation" / "dynamic"))
from drift_poses import drift  # noqa: E402


def test_drift_has_the_size_asked_for_and_changes_slowly():
    P = np.tile(np.eye(4), (50, 1, 1))
    pts = [np.random.default_rng(i).uniform([-1, -1, 1], [1, 1, 3], (200, 3)) for i in range(50)]
    Q, moved = drift(P, pts, 0.05, seed=3)
    assert abs(np.median(moved) - 0.05) < 1e-3
    assert np.allclose(Q[:, :3, :3] @ Q[:, :3, :3].transpose(0, 2, 1), np.eye(3), atol=1e-9)
    step = np.linalg.norm(np.diff(Q[:, :3, 3], axis=0), axis=1)
    assert np.median(step) < 0.5 * np.median(np.linalg.norm(Q[:, :3, 3], axis=1)) and np.allclose(P[0], np.eye(4))
    assert np.allclose(drift(P, pts, 0.05, seed=3)[0], Q)
