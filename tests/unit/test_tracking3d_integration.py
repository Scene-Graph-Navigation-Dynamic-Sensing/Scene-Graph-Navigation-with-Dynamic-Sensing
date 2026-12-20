"""tracking_3d in the pipeline (feat/tracking3d):
- covis association (dynamic_updates/covis_gate/decide.py associate, identity=): a new object carrying a memory
  object's 3D-tracker id is that object, moved or in place;
- YOLOE naming evidence follows the 3D tracker's ids (perception/detection/yoloe_clean_detector.py TrackEvidence);
- configs with `base:` (scripts/run_static_scene_graph.py load_config)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dynamic_updates" / "covis_gate"))
import decide as D  # noqa: E402

CFG = {"match_distance_m": 0.05, "min_geometric": 0.2, "match_threshold": 0.75, "novelty_distance_m": 0.05,
       "min_novelty": 0.4, "shape_distance_m": 0.05, "delta": 0.75, "beta": 1.0,
       "redetection_overrides_absent": True}


def _emb(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def _scene(rng, label="present", obs_ids=(3,), cos_like=0.8, shift=2.0):
    """vase_0 (3D-tracker id 3) and box_0 (id 5); the new video sees one vase-like object shift m away. Its
    embedding is only cos_like alike the vase's: under the moved-matching threshold delta."""
    vase = rng.uniform([0, 0, 0.5], [0.15, 0.15, 0.8], (300, 3))
    box = rng.uniform([1, 1, 0], [1.4, 1.4, 0.4], (600, 3))
    wall = rng.uniform([-1, 3, 0], [4, 3.05, 2], (2000, 3))
    memory = [{"class_id": "vase_0", "semantic_embedding": _emb([1, 0, 0]), "num_detections": 9},
              {"class_id": "box_0", "semantic_embedding": _emb([0, 1, 0]), "num_detections": 9}]
    e = _emb([cos_like, 0, np.sqrt(1 - cos_like ** 2)])
    obs = [{"class_id": "o_vase", "semantic_embedding": e, "num_detections": 6, "track_ids": list(obs_ids)}]
    obs_pts = [vase + np.array([shift, 0, 0]) + rng.normal(0, 0.003, vase.shape)]
    remaining = cKDTree(np.vstack([box, wall] + ([vase] if label != "absent" else [])))
    return memory, [vase, box], [label, "present"], obs, obs_pts, ["floor_0"], remaining


IDENT = {"mem": [{3}, {5}], "limit": 10, "min_cosine": 0.5}


def _associate(scene, identity):
    memory, mem_pts, labels, obs, obs_pts, obs_parent, remaining = scene
    return D.associate(memory, mem_pts, labels, obs, obs_pts, obs_parent, "floor_0", [{}, {}], 1, remaining, CFG,
                       identity=identity)


def test_without_identity_a_look_alike_far_away_is_added():
    out = _associate(_scene(np.random.default_rng(0)), None)
    assert out["labels"]["vase_0"] == "present"
    assert out["rows"][0]["decision"] == "added"


def test_the_memory_id_moves_the_object_even_when_it_was_judged_present():
    out = _associate(_scene(np.random.default_rng(1)), IDENT)
    assert out["labels"]["vase_0"] == "moved" and out["moved"] == {"vase_0": 0}
    assert out["rows"][0]["moved_by"] == "identity" and out["rows"][0]["identity"] == "vase_0"


def test_an_absent_object_found_by_identity_is_moved_not_removed():
    out = _associate(_scene(np.random.default_rng(2), label="absent"), IDENT)
    assert out["labels"]["vase_0"] == "moved"


def test_in_place_the_identity_explains_its_object():
    out = _associate(_scene(np.random.default_rng(3), shift=0.0), IDENT)
    assert out["rows"][0]["decision"] == "explains" and out["rows"][0]["memory_id"] == "vase_0"
    assert out["labels"]["vase_0"] == "present"


def test_ids_from_the_windows_and_unlike_embeddings_do_not_count():
    out = _associate(_scene(np.random.default_rng(4), obs_ids=(12,)), IDENT)     # 12 >= limit: born in a window
    assert out["rows"][0]["decision"] == "added"
    out = _associate(_scene(np.random.default_rng(5), cos_like=0.3), IDENT)      # under min_cosine
    assert out["rows"][0]["decision"] == "added"


def test_yoloe_evidence_follows_the_3d_ids():
    pytest.importorskip("ultralytics")
    from perception.detection.yoloe_clean_detector import TrackEvidence

    ev = TrackEvidence()
    ev.add(7, "a1")                         # BoT-SORT track 7 in frame 1 ...
    ev.add(8, "b1")
    ev.rekey([7, 8], [0, 1])
    ev.add(7, "b2")                         # ... switches to the other object in frame 2
    ev.rekey([7], [1])
    assert ev.get([0]) == ["a1"] and sorted(ev.get([1])) == ["b1", "b2"]


def test_config_base_merges_sections(tmp_path):
    pytest.importorskip("yaml")
    sys.path.insert(0, str(ROOT))
    from scripts.run_static_scene_graph import load_config

    (tmp_path / "a.yaml").write_text("x: {p: 1, q: 2}\ny: 3\n")
    (tmp_path / "b.yaml").write_text("base: a.yaml\nx: {q: 5}\nz: 4\n")
    assert load_config(tmp_path / "b.yaml") == {"x": {"p": 1, "q": 5}, "y": 3, "z": 4}
