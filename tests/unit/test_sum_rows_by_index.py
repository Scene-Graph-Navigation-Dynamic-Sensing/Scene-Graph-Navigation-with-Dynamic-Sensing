"""view_dataset.sum_rows_by_index gives np.add.at's sums exactly."""
import numpy as np

from object_fusion.view_dataset import sum_rows_by_index


def test_same_as_add_at():
    rng = np.random.default_rng(0)
    inverse = rng.integers(0, 5000, 200000)
    values = rng.uniform(size=(200000, 3)).astype(np.float32)
    ref = np.zeros((5000, 3))
    np.add.at(ref, inverse, values)
    assert np.array_equal(sum_rows_by_index(inverse, values, 5000), ref)


def test_unused_rows_are_zero():
    got = sum_rows_by_index(np.array([2, 2]), np.ones((2, 3)), 4)
    assert got.shape == (4, 3) and got[2].tolist() == [2, 2, 2] and got[[0, 1, 3]].sum() == 0
