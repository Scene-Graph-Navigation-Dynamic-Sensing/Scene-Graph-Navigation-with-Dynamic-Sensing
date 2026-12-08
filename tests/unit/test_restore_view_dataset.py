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
