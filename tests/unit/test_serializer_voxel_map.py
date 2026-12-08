import pickle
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
    assert snapshot["indexes_colors_mapping_dict"] == {1: (0.1, 0.2, 0.3)}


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


def test_packed_voxel_map_roundtrips(tmp_path):
    import numpy as np

    from scene_graph.storage.serializer import write_scene_payload

    colours = {3: np.array([0.1, 0.2, 0.3], np.float32), 9: np.array([1.0, 0.5, 0.0], np.float32)}
    voxel_map = {"resolution": 0.05, "bounds": (0, 1, 0, 1, 0, 1), "indexes_colors_mapping_dict": colours}
    pkl_path = tmp_path / "packed.pkl"
    write_scene_payload(pkl_path, {"scene_graph": None, "instance_objects": [], "node_embeddings": {},
                                   "node_centroids": {}, "voxel_map": voxel_map})

    with open(pkl_path, "rb") as f:
        raw = pickle.load(f)
    assert "indexes_colors_mapping_dict" not in raw["voxel_map"]          # stored as two arrays
    assert raw["voxel_map"]["voxel_indexes"].tolist() == [3, 9]

    vm = load_scene_graph(pkl_path)["voxel_map"]
    assert vm["resolution"] == 0.05 and vm["bounds"] == (0, 1, 0, 1, 0, 1)
    assert sorted(vm["indexes_colors_mapping_dict"]) == [3, 9]
    for k, c in colours.items():
        assert np.allclose(vm["indexes_colors_mapping_dict"][k], c)


def test_packed_empty_voxel_map(tmp_path):
    from scene_graph.storage.serializer import write_scene_payload

    pkl_path = tmp_path / "empty.pkl"
    write_scene_payload(pkl_path, {"scene_graph": None, "instance_objects": [], "node_embeddings": {},
                                   "node_centroids": {}, "voxel_map": {"resolution": 0.05, "bounds": (0, 1, 0, 1, 0, 1),
                                                                       "indexes_colors_mapping_dict": {}}})
    assert load_scene_graph(pkl_path)["voxel_map"]["indexes_colors_mapping_dict"] == {}


def test_object_indexes_roundtrip_as_lists(tmp_path):
    import numpy as np

    from scene_graph.storage.serializer import write_scene_payload

    objs = [{"class_id": "cup_0", "indexes": [np.int64(5), np.int64(7)]}, {"class_id": "floor_0"}]
    pkl_path = tmp_path / "objs.pkl"
    write_scene_payload(pkl_path, {"scene_graph": None, "instance_objects": objs, "node_embeddings": {},
                                   "node_centroids": {}, "voxel_map": None})
    with open(pkl_path, "rb") as f:
        assert isinstance(pickle.load(f)["instance_objects"][0]["indexes"], np.ndarray)     # stored as an array
    data = load_scene_graph(pkl_path)
    assert data["instance_objects"][0]["indexes"] == [5, 7] and "indexes_as_arrays" not in data
    assert objs[0]["indexes"] == [5, 7] and isinstance(objs[0]["indexes"], list)            # caller's list untouched
