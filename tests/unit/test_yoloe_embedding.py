"""semantic_decoding.embedding "yoloe": the detector's own YOLOE embeddings in place of CLIP (no CLIP model loaded),
the embedding space recorded with a saved graph, and the thresholds that follow the space."""
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scene_graph.storage.serializer import embedding_space_of, load_scene_graph
from semantic_decoding.yoloe_embedder import YOLOEEmbedder, text_weights_for
from task_planning.object_search import SEARCH_PARAMS, search_params

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dynamic_updates" / "covis_gate"))
import run_covis_update as RC  # noqa: E402


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_embed_crops_takes_the_detections_embeddings():
    e = YOLOEEmbedder(lambda texts: np.ones((len(texts), 512), np.float32))
    v = [np.full(512, 2.0, np.float32), np.arange(512, dtype=np.float32)]
    out = e.embed_crops(v)
    assert out.shape == (2, 512) and out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)
    assert np.allclose(out[1], _unit(v[1]))
    assert e.embed_crops([]).shape == (0, 0)
    with pytest.raises(TypeError):                       # an image crop: the detector is not yoloe_clean
        e.embed_crops([np.zeros((32, 32, 3), np.uint8)])
    with pytest.raises(RuntimeError):
        e.decode_embeddings(out)
    assert e.space == "yoloe" and not e.is_stub


def test_embed_text_goes_through_the_text_tower():
    seen = []
    e = YOLOEEmbedder(lambda texts: seen.append(list(texts)) or np.zeros((len(texts), 512), np.float32))
    assert e.embed_text(("vase", "lamp")).shape == (2, 512)
    assert seen == [["vase", "lamp"]]
    assert text_weights_for("/w/yoloe-26x-seg-pf.pt") == "/w/yoloe-26x-seg.pt"
    assert text_weights_for("/w/yoloe-26x-seg-pf.pt", "/x/t.pt") == "/x/t.pt"


class _FakeDetector:
    def __init__(self, dets):
        self.dets = dets

    def track(self, image):
        return self.dets


def _det(tid, emb, box=(0, 0, 10, 10)):
    m = np.zeros((20, 20), bool)
    m[box[1]:box[3], box[0]:box[2]] = True
    return SimpleNamespace(bbox=np.array(box, np.float32), mask=m, conf=0.9, track_id=tid, embedding=emb)


def _cfg(embedding):
    return {"detection": {}, "semantic_decoding": {"embedding": embedding, "crop_mode": "bbox", "crop_padding_px": 0}}


def test_detect_frame_hands_on_the_yoloe_embeddings_instead_of_crops():
    from object_fusion.streaming import detect_frame
    e1, e2 = _unit(np.random.default_rng(0).normal(size=(2, 512)).astype(np.float32))
    det = _FakeDetector([_det(3, e1), _det(4, e2, (5, 5, 15, 15))])
    img = np.zeros((20, 20, 3), np.uint8)
    boxes, masks, confs, tids, items, w = detect_frame(_cfg("yoloe"), img, det, tracked=True)
    assert len(items) == 2 and np.allclose(items[0], e1) and np.allclose(items[1], e2)
    assert list(tids) == [3, 4] and masks.shape == (2, 20, 20) and np.allclose(w, 1.0)
    # the same detections with "clip": image crops, as before
    _, _, _, _, crops, _ = detect_frame(_cfg("clip"), img, det, tracked=True)
    assert all(c.ndim == 3 for c in crops)
    # a frame with nothing in it
    out = detect_frame(_cfg("yoloe"), img, _FakeDetector([]), tracked=True)
    assert len(out[4]) == 0


def test_detect_frame_refuses_a_detector_without_embeddings():
    from object_fusion.streaming import detect_frame
    with pytest.raises(RuntimeError):
        detect_frame(_cfg("yoloe"), np.zeros((20, 20, 3), np.uint8), _FakeDetector([_det(1, None)]), tracked=True)


def test_embedding_space_from_the_vectors():
    assert embedding_space_of({"a": np.zeros(512), "b": None}) == "yoloe"
    assert embedding_space_of({"a": np.zeros(1024)}) == "clip"
    assert embedding_space_of({}) is None
    with pytest.raises(ValueError):
        embedding_space_of({"a": np.zeros(768)})


def test_old_graphs_get_their_space_on_load(tmp_path):
    for dim, space in ((1024, "clip"), (512, "yoloe")):
        p = tmp_path / f"g{dim}.pkl"
        p.write_bytes(pickle.dumps({"scene_graph": None, "instance_objects": [], "node_embeddings": {"x": np.zeros(dim)},
                                    "node_centroids": {}}))
        assert load_scene_graph(p)["embedding_space"] == space
    p = tmp_path / "empty.pkl"
    p.write_bytes(pickle.dumps({"scene_graph": None, "instance_objects": [], "node_embeddings": {}}))
    assert load_scene_graph(p)["embedding_space"] == "clip"


def test_covis_thresholds_follow_the_embedding_space():
    clip = RC.covis_config({"semantic_decoding": {}})
    assert clip["embedding_space"] == "clip"
    assert all(clip[k] == RC.DEFAULT_CFG[k] for k in RC.YOLOE_THRESHOLDS if k in RC.DEFAULT_CFG)
    y = RC.covis_config({"semantic_decoding": {"embedding": "yoloe"}}, {"obs_identity_threshold": 0.55})
    assert y["embedding_space"] == "yoloe"
    assert all(y[k] == v for k, v in RC.YOLOE_THRESHOLDS.items())
    # the config's own covis_update section still wins
    y = RC.covis_config({"semantic_decoding": {"embedding": "yoloe"}, "covis_update": {"explain_cosine": 0.5}})
    assert y["explain_cosine"] == 0.5


def test_a_memory_of_the_other_space_is_refused():
    ccfg = RC.covis_config({"semantic_decoding": {"embedding": "yoloe"}})
    RC.check_memory_space({"embedding_space": "yoloe"}, ccfg, "m")
    with pytest.raises(SystemExit):
        RC.check_memory_space({"embedding_space": "clip"}, ccfg, "m")


def test_search_params_for_both_spaces():
    assert set(SEARCH_PARAMS) == {"clip", "yoloe"}
    assert set(SEARCH_PARAMS["clip"]) == set(SEARCH_PARAMS["yoloe"])
    p = search_params("yoloe")
    p["min_prob"] = -1                                    # a copy: the table is not changed
    assert SEARCH_PARAMS["yoloe"]["min_prob"] != -1


def test_yoloe_embedding_needs_yoloe_naming():
    from scripts.run_static_scene_graph import build_naming
    detector = SimpleNamespace(evidence=None, names={}, vocab_text=np.zeros((0, 512)), det=SimpleNamespace(weights="w"))
    with pytest.raises(SystemExit):
        build_naming({"embedding": "yoloe", "naming": "novic"}, detector)
    with pytest.raises(SystemExit):
        build_naming({"embedding": "yoloe", "naming": "yoloe"}, SimpleNamespace(names={}))   # no track evidence
    with pytest.raises(SystemExit):
        build_naming({"embedding": "dinov2", "naming": "yoloe"}, detector)
