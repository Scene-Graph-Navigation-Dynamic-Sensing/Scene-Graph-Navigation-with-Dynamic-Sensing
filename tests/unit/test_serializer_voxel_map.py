import pickle

import numpy as np
from types import SimpleNamespace

from scene_graph.storage.serializer import build_voxel_map_snapshot, load_scene_graph


class _FakeBounds:
    xmin, xmax, ymin, ymax, zmin, zmax = 0.0, 5.0, 0.0, 5.0, 0.0, 2.0


def test_build_voxel_map_snapshot_extracts_expected_fields():
    view_dataset = SimpleNamespace(
        resolution=0.01,
        bounds=_FakeBounds(),
        indexes_colors_mapping_dict={1: (0.1, 0.2, 0.3)},
    )
    snapshot = build_voxel_map_snapshot(view_dataset)
    assert snapshot["resolution"] == 0.01
    assert snapshot["bounds"] == (0.0, 5.0, 0.0, 5.0, 0.0, 2.0)
    # the voxels as arrays, not as the dict (see test_voxel_map_arrays.py)
    assert snapshot["voxel_indexes"].tolist() == [1]
    assert np.allclose(snapshot["voxel_colors"], [[0.1, 0.2, 0.3]])
    assert "indexes_colors_mapping_dict" not in snapshot


def test_load_scene_graph_tolerates_missing_voxel_map(tmp_path):
    # Simulates a pickle saved before navigation/ existed -- no "voxel_map" key at all.
    pkl_path = tmp_path / "old_scene.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump({"scene_graph": None, "instance_objects": [], "node_embeddings": {}, "node_centroids": {}}, f)

    data = load_scene_graph(pkl_path)
    assert data["voxel_map"] is None


def test_load_scene_graph_roundtrips_voxel_map(tmp_path):
    pkl_path = tmp_path / "new_scene.pkl"
    voxel_map = {"resolution": 0.05, "bounds": (0, 1, 0, 1, 0, 1), "indexes_colors_mapping_dict": {7: (1, 1, 1)}}
    with open(pkl_path, "wb") as f:
        pickle.dump({"scene_graph": None, "instance_objects": [], "node_embeddings": {},
                     "node_centroids": {}, "voxel_map": voxel_map}, f)

    data = load_scene_graph(pkl_path)
    assert data["voxel_map"] == voxel_map


def test_branch_packed_files_still_load(tmp_path):
    # memories written by perf/realtime-update before the merge: the voxel arrays under main's keys and each
    # object's indexes as an int64 array, flagged "indexes_as_arrays"
    pkl_path = tmp_path / "branch.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump({"scene_graph": None, "node_embeddings": {}, "node_centroids": {}, "indexes_as_arrays": True,
                     "instance_objects": [{"class_id": "cup_0", "indexes": np.array([5, 7], np.int64)},
                                          {"class_id": "floor_0"}],
                     "voxel_map": {"resolution": 0.05, "bounds": (0, 1, 0, 1, 0, 1),
                                   "voxel_indexes": np.array([3, 9], np.int64),
                                   "voxel_colors": np.zeros((2, 3), np.float32)}}, f)
    data = load_scene_graph(pkl_path)
    assert data["instance_objects"][0]["indexes"] == [5, 7] and "indexes_as_arrays" not in data
    assert data["voxel_map"]["voxel_indexes"].tolist() == [3, 9]
