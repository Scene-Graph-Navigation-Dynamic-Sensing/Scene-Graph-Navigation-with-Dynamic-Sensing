"""view_dataset.restore_view_dataset(colours=False) keeps the colours packed until restore_colours()."""
from types import SimpleNamespace

import numpy as np

from object_fusion.view_dataset import restore_colours, restore_view_dataset


def _packed():
    vd = SimpleNamespace(indexes_colors_mapping_dict={})
    vd._packed_colours = (np.array([4, 9], np.int64), np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], np.float32))
    return vd


def test_deferred_colours_match_eager():
    eager = restore_view_dataset(_packed())
    lazy = restore_view_dataset(_packed(), colours=False)
    assert lazy.indexes_colors_mapping_dict == {} and hasattr(lazy, "_packed_colours")
    restore_colours(lazy)
    assert not hasattr(lazy, "_packed_colours") and sorted(lazy.indexes_colors_mapping_dict) == [4, 9]
    for k, c in eager.indexes_colors_mapping_dict.items():
        assert np.array_equal(lazy.indexes_colors_mapping_dict[k], c)
    restore_colours(lazy)                                   # a second call changes nothing
    assert sorted(lazy.indexes_colors_mapping_dict) == [4, 9]


def test_packed_index_to_pcd_gives_the_dict_colours():
    import pytest

    pytest.importorskip("open3d")

    class VD(SimpleNamespace):
        def index_to_point(self, indexes):
            return np.asarray(indexes, float)[:, None].repeat(3, 1)

    def make():
        vd = VD(indexes_colors_mapping_dict={})
        vd._packed_colours = (np.array([9, 4, 30], np.int64),            # unsorted, as a dict's order may be
                              np.array([[0.4, 0.5, 0.6], [0.1, 0.2, 0.3], [0.7, 0.8, 0.9]], np.float32))
        return vd

    lazy = restore_view_dataset(make(), colours=False)
    got = np.asarray(lazy.index_to_pcd([30, 4, 4, 9]).colors)
    want = np.array([[0.7, 0.8, 0.9], [0.1, 0.2, 0.3], [0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], np.float32).astype(float)
    assert np.array_equal(got, want)
    with pytest.raises(KeyError):
        lazy.index_to_pcd([5])
    restore_colours(lazy)
    assert "index_to_pcd" not in lazy.__dict__ and sorted(lazy.indexes_colors_mapping_dict) == [4, 9, 30]
