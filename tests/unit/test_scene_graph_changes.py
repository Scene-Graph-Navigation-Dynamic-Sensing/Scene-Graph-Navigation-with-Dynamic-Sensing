"""An update saved as a change file on top of its memory (serializer.save_scene_graph_changes) loads back exactly as
the same update saved in full; a changed base is refused; long chains are compacted into a full save."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

import scene_graph.storage.serializer as S
from navigation.core.bounds import Bounds
from navigation.voxel_map import PersistedVoxelMap

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dynamic_updates" / "covis_gate"))
import targeted  # noqa: E402


@pytest.fixture(autouse=True)
def _no_json_tree(monkeypatch):
    """The JSON tree needs a real scene graph; these tests use a plain dict as the graph."""
    monkeypatch.setattr(S, "_write_json_tree", lambda out_dir, name, *a: Path(out_dir) / f"{name}.json")


def _memory(tmp_path, name="memory"):
    rng = np.random.default_rng(0)
    vm = PersistedVoxelMap(resolution=0.01, bounds=Bounds(0, 1, 0, 1, 0, 1), indexes_colors_mapping_dict={})
    ids = rng.choice(10 ** 6, 3000, replace=False)
    vm.indexes_colors_mapping_dict = {int(i): rng.random(3) for i in ids}
    objs = [{"class_id": f"obj_{k}", "class_name": "obj", "indexes": [int(i) for i in ids[k * 300:(k + 1) * 300]],
             "semantic_embedding": rng.random(512).astype(np.float32)} for k in range(5)]
    emb = {o["class_id"]: o["semantic_embedding"] for o in objs}
    S.save_scene_graph(tmp_path, name, {"graph": "memory"}, objs, emb, view_dataset=vm)
    return tmp_path / f"{name}.pkl"


def _update(base_payload):
    """Remove obj_1, move obj_2 to new voxels, add obj_new: what the change detection's build_graph does."""
    mem_map = PersistedVoxelMap.from_dict(base_payload["voxel_map"])
    objs = {o["class_id"]: o for o in base_payload["instance_objects"]}
    gone = list(objs["obj_1"]["indexes"]) + list(objs["obj_2"]["indexes"])
    moved_idx = list(range(2_000_000, 2_000_200))
    added_idx = list(range(3_000_000, 3_000_100))
    new_cols = {i: np.array([1.0, 0.0, 0.0]) for i in moved_idx + added_idx}
    vd = targeted.ChangedMap(mem_map, gone, new_cols)
    new_objects = []
    for o in base_payload["instance_objects"]:
        if o["class_id"] == "obj_1":
            continue
        m = dict(o)
        if o["class_id"] == "obj_2":
            m["indexes"] = moved_idx
        new_objects.append(m)
    new_objects.append({"class_id": "obj_new_0", "class_name": "obj_new", "indexes": added_idx,
                        "semantic_embedding": np.ones(512, np.float32)})
    vd.indexes_colors_mapping_dict.pop(int(objs["obj_0"]["indexes"][0]))     # e.g. drop_voxels on another object
    emb = {o["class_id"]: o["semantic_embedding"] for o in new_objects}
    return new_objects, emb, vd


def _voxels(payload):
    vm = payload["voxel_map"]
    return {int(i): tuple(np.round(c, 5)) for i, c in zip(vm["voxel_indexes"], vm["voxel_colors"])}


def test_a_change_file_loads_like_the_full_save(tmp_path):
    base = S.load_scene_graph(_memory(tmp_path))
    objs, emb, vd = _update(base)
    S.save_scene_graph(tmp_path, "full", {"graph": "updated"}, objs, emb, view_dataset=vd)
    objs, emb, vd = _update(S.load_scene_graph(tmp_path / "memory.pkl"))
    S.save_scene_graph_changes(tmp_path, "changes", {"graph": "updated"}, objs, emb, vd, tmp_path / "memory.pkl", base)
    full, ch = S.load_scene_graph(tmp_path / "full.pkl"), S.load_scene_graph(tmp_path / "changes.pkl")
    raw = pickle.loads((tmp_path / "changes.pkl").read_bytes())
    assert raw["format"] == S.CHANGES_FORMAT and set(raw["changed_objects"]) == {"obj_2", "obj_new_0"}
    assert (tmp_path / "changes.pkl").stat().st_size < (tmp_path / "full.pkl").stat().st_size / 3
    assert _voxels(ch) == _voxels(full)
    assert [o["class_id"] for o in ch["instance_objects"]] == [o["class_id"] for o in full["instance_objects"]]
    for a, b in zip(ch["instance_objects"], full["instance_objects"]):
        assert list(a["indexes"]) == list(b["indexes"])
    assert ch["scene_graph"] == {"graph": "updated"} and ch["node_centroids"].keys() == full["node_centroids"].keys()
    assert ch["change_depth"] == 1 and full["change_depth"] == 0
    assert PersistedVoxelMap.from_dict(ch["voxel_map"]).indexes_colors_mapping_dict.keys() == \
        PersistedVoxelMap.from_dict(full["voxel_map"]).indexes_colors_mapping_dict.keys()


def test_an_overwritten_base_is_refused(tmp_path):
    base = S.load_scene_graph(_memory(tmp_path))
    objs, emb, vd = _update(base)
    S.save_scene_graph_changes(tmp_path, "changes", {}, objs, emb, vd, tmp_path / "memory.pkl", base)
    _memory(tmp_path)                                    # the memory saved again: a new save_id
    with pytest.raises(S.BaseChangedError):
        S.load_scene_graph(tmp_path / "changes.pkl")
    (tmp_path / "memory.pkl").unlink()
    with pytest.raises(S.BaseChangedError):
        S.load_scene_graph(tmp_path / "changes.pkl")


def test_long_chains_are_compacted(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "MAX_CHANGE_CHAIN", 2)
    prev = _memory(tmp_path)
    depths = []
    for k in range(4):
        base = S.load_scene_graph(prev)
        objs, emb, vd = _update(base) if k == 0 else (base["instance_objects"], base["node_embeddings"],
                                                      targeted.ChangedMap(PersistedVoxelMap.from_dict(base["voxel_map"]), [], {}))
        S.save_scene_graph_changes(tmp_path, f"u{k}", {}, objs, emb, vd, prev, base)
        prev = tmp_path / f"u{k}.pkl"
        depths.append(S.load_scene_graph(prev)["change_depth"])
    assert depths == [1, 2, 0, 1]                        # the third save is a full one


def test_write_back_payload_is_a_full_file(tmp_path):
    base = S.load_scene_graph(_memory(tmp_path))
    objs, emb, vd = _update(base)
    S.save_scene_graph_changes(tmp_path, "changes", {}, objs, emb, vd, tmp_path / "memory.pkl", base)
    d = S.as_full_payload(S.load_scene_graph(tmp_path / "changes.pkl"))
    (tmp_path / "copy.pkl").write_bytes(pickle.dumps(d))
    back = S.load_scene_graph(tmp_path / "copy.pkl")
    assert back["change_depth"] == 0 and "base" not in back and _voxels(back) == _voxels(
        S.load_scene_graph(tmp_path / "changes.pkl"))
