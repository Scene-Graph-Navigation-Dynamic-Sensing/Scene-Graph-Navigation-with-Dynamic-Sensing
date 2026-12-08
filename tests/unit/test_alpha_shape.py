"""dovsg_relations.alpha_shape_2d gives the alphashape library's polygon."""
import numpy as np
import pytest

alphashape = pytest.importorskip("alphashape")

from scene_graph.builder.dovsg_relations import alpha_shape_2d  # noqa: E402


def _same(xy, alpha):
    ref = alphashape.alphashape(xy, alpha=alpha)
    got = alpha_shape_2d(xy, alpha)
    assert abs(ref.area - got.area) <= 1e-9 + 1e-6 * ref.area
    assert ref.symmetric_difference(got).area <= 1e-9 + 1e-6 * ref.area


@pytest.mark.parametrize("seed", range(5))
def test_blob_on_a_voxel_grid(seed):
    rng = np.random.default_rng(seed)
    xy = np.unique(np.round(rng.normal(0, 0.3, (3000, 2)), 2), axis=0)       # 1 cm grid, like the voxels
    _same(xy + rng.normal(0, 4e-3, xy.shape), 1.0)


def test_l_shape_and_two_parts():
    rng = np.random.default_rng(7)
    l_shape = np.vstack([rng.uniform([0, 0], [2, 0.3], (1500, 2)), rng.uniform([0, 0], [0.3, 2], (1500, 2))])
    far = rng.uniform([5, 5], [5.5, 5.5], (500, 2))                           # 2+ m away: a second polygon
    _same(np.vstack([l_shape, far]), 1.0)
    _same(l_shape, 5.0)                                                        # tighter alpha: concave corner


def test_three_points_is_the_triangle():
    xy = np.array([[0, 0], [1, 0], [0, 1]], float)
    assert abs(alpha_shape_2d(xy, 1.0).area - 0.5) < 1e-12
