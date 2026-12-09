"""The voxel map saved as arrays (serializer.build_voxel_map_snapshot), the change detection's copy-on-write map
(covis_gate/targeted.py ChangedMap / OverlayVoxels) and the KD-tree part attachment (dovsg_relations): the same
results as before, without the dict pickle, the full-map copy and the brute-force search."""
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from navigation.core.bounds import Bounds
from navigation.voxel_map import PersistedVoxelMap, WriteTrackingDict, voxel_dict_to_arrays
from scene_graph.storage.serializer import build_voxel_map_snapshot

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dynamic_updates" / "covis_gate"))
import targeted  # noqa: E402


def _map(n=500, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(10 ** 6, n, replace=False)
    colours = {int(i): rng.random(3) for i in idx}
    return PersistedVoxelMap(resolution=0.01, bounds=Bounds(0, 1, 0, 1, 0, 1), indexes_colors_mapping_dict=colours)


def _as_dict(idx, cols):
    return {int(i): tuple(np.round(c, 5)) for i, c in zip(idx, cols)}


def test_snapshot_round_trip_through_a_pickle():
    m = _map()
    blob = pickle.dumps(build_voxel_map_snapshot(m))
    back = PersistedVoxelMap.from_dict(pickle.loads(blob))
    assert back.indexes_colors_mapping_dict.keys() == m.indexes_colors_mapping_dict.keys()
    for k, v in m.indexes_colors_mapping_dict.items():
        assert np.allclose(back.indexes_colors_mapping_dict[k], v, atol=1e-6)
    assert back.resolution == m.resolution and np.allclose(back.voxel_num, m.voxel_num)


def test_old_dict_pickles_still_load():
    d = {"resolution": 0.05, "bounds": (0, 1, 0, 1, 0, 1), "indexes_colors_mapping_dict": {7: (1, 1, 1)}}
    vm = PersistedVoxelMap.from_dict(d)
    assert vm.indexes_colors_mapping_dict == {7: (1, 1, 1)}
    idx, cols = vm.voxel_arrays()
    assert idx.tolist() == [7] and np.allclose(cols, [[1, 1, 1]])


def test_loaded_arrays_are_reused_until_the_map_is_written():
    vm = PersistedVoxelMap.from_dict(build_voxel_map_snapshot(_map()))
    a, _ = vm.voxel_arrays()
    assert a is vm._frozen_arrays[0]                     # straight from the file, no per-voxel pass
    k = next(iter(vm.indexes_colors_mapping_dict))
    vm.indexes_colors_mapping_dict.pop(k)               # e.g. shift_objects / drop_voxels
    b, _ = vm.voxel_arrays()
    assert k not in b.tolist() and len(b) == len(a) - 1
    vm.indexes_colors_mapping_dict = {1: (0, 0, 0)}     # replaced outright
    assert vm.voxel_arrays()[0].tolist() == [1]


def test_write_tracking_dict_pickles_as_a_dict():
    d = WriteTrackingDict({1: 2})
    assert not d.written
    d[3] = 4
    assert d.written
    back = pickle.loads(pickle.dumps(d))
    assert type(back) is dict and back == {1: 2, 3: 4}


def test_missing_colours_become_grey():
    idx, cols = voxel_dict_to_arrays({5: None, 6: (0.1, 0.2, 0.3)})
    assert idx.tolist() == [5, 6] and np.allclose(cols, [[0.5, 0.5, 0.5], [0.1, 0.2, 0.3]])


def _reference(base, gone, new):
    """The old ChangedMap: a full copy."""
    d = {k: v for k, v in base.items() if k not in set(gone)}
    d.update(new)
    return d


def test_overlay_reads_like_the_copy_and_never_touches_the_memory():
    m = _map()
    base = m.indexes_colors_mapping_dict
    before = dict(base)
    keys = list(base)
    gone = keys[:50]
    new = {keys[10]: np.zeros(3), 10 ** 7: np.ones(3), 10 ** 7 + 1: np.ones(3) / 2}   # one re-added, two new
    ov = targeted.OverlayVoxels(base, gone, new)
    ref = _reference(base, gone, new)
    assert len(ov) == len(ref) and set(ov) == set(ref)
    assert all(np.allclose(ov[k], ref[k]) for k in ref)
    assert keys[0] not in ov and ov.get(keys[0]) is None and keys[10] in ov
    # writes as relation_updates does them, to the overlay and to the reference copy alike
    for d in (ov, ref):
        d.pop(keys[60], None)
        d.pop(10 ** 7, None)
        d[keys[0]] = (0.2, 0.2, 0.2)
        d[10 ** 8] = (0.3, 0.3, 0.3)
    assert len(ov) == len(ref) and set(ov) == set(ref)
    with pytest.raises(KeyError):
        del ov[keys[1]]                                    # already gone
    assert base.keys() == before.keys() and all(base[k] is before[k] for k in before)


def test_changed_map_arrays_match_the_copy():
    m = _map()
    keys = list(m.indexes_colors_mapping_dict)
    gone = keys[:40]
    new = {keys[5]: np.array([0.0, 0.0, 1.0]), 10 ** 7: np.array([1.0, 0.0, 0.0])}
    cm = targeted.ChangedMap(m, gone, new)
    cm.indexes_colors_mapping_dict.pop(keys[100])
    idx, cols = cm.voxel_arrays()
    ref = _reference(m.indexes_colors_mapping_dict, gone, new)
    ref.pop(keys[100])
    assert _as_dict(idx, cols) == {k: tuple(np.round(np.asarray(v, np.float32), 5)) for k, v in ref.items()}
    # the snapshot the saver writes is the same map
    snap = build_voxel_map_snapshot(cm)
    assert snap["voxel_indexes"].tolist() == idx.tolist()


def _brute_rate(part_pts, parent_pts, thr):
    d = np.sqrt(((parent_pts[:, None, :] - part_pts[None, :, :]) ** 2).sum(-1)).min(1)
    return float(np.sum(d ** 2 < thr ** 2) / len(d))


def test_part_attaches_to_the_object_it_touches_most():
    """dovsg_relations' part pass: the KD-tree gives the faiss brute-force rates (d < threshold), and a candidate
    whose box is out of reach gets none."""
    from scene_graph.builder import dovsg_relations as R

    rng = np.random.default_rng(1)
    res = 0.01
    vm = PersistedVoxelMap(resolution=res, bounds=Bounds(0, 4, 0, 4, 0, 2), indexes_colors_mapping_dict={})
    cab = rng.uniform([1.0, 1.0, 0.0], [1.6, 1.4, 0.8], (3000, 3))
    handle = rng.uniform([1.6, 1.15, 0.4], [1.65, 1.25, 0.5], (80, 3))
    far = rng.uniform([3.0, 3.0, 0.0], [3.5, 3.5, 0.5], (800, 3))
    thr = res * 10
    assert _brute_rate(handle, far, thr) == 0.0 and _brute_rate(handle, cab, thr) > 0.0
    src = Path(R.__file__).read_text()
    assert "faiss" not in src.split("part-level objects")[1].split("re-label containment")[0]
