"""semantic_decoding.naming "yoloe": objects named from YOLOE's per-detection labels of the tracks that fed them,
at track end (instance_fusion) and at naming time (instance_tagger), instead of decoding the CLIP embedding."""
import numpy as np

from object_fusion.instance_fusion import build_instance_fusion_class
from object_fusion.instance_tagger import tag_instances
from object_fusion.yoloe_label_aggregator import LabelEvidence
from perception.detection.yoloe_clean_detector import TrackEvidence, YOLOETrackNamer
from tests.unit.test_track_end_naming import SGG_ROOT, _FakeDecoder, _unit

NAMES = {0: "sofa", 1: "couch", 2: "pillow", 3: "cushion", 4: "lamp"}
IDX = {v: k for k, v in NAMES.items()}


def _ev(label, conf, quality=None):
    return LabelEvidence(label, IDX[label], conf, conf if quality is None else quality, [(IDX[label], conf)],
                         np.ones(4, np.float32) / 2)


def _namer():
    store = TrackEvidence()
    for e in (_ev("pillow", 0.8), _ev("pillow", 0.7), _ev("cushion", 0.3)):
        store.add(1, e)
    store.add(2, _ev("cushion", 0.9))
    store.add(3, _ev("lamp", 0.6))
    return YOLOETrackNamer(store, NAMES, np.eye(5, dtype=np.float32), "quality_vote")


def test_namer_pools_every_track_of_an_object():
    namer = _namer()
    r = namer([1])
    assert r.label == "pillow" and abs(r.score - 1.5 / 1.8) < 1e-6
    assert r.top_k[0][0] == "pillow" and {k for k, _ in r.top_k} == {"pillow", "cushion"}
    assert namer([1, 2]).label == "pillow"            # 1.5 vs 1.2
    assert namer([2, 2]).label == "cushion"           # duplicate ids count once
    assert namer([99]).label == "unknown" and namer([]).score == 0.0


def test_fusion_names_ended_tracks_from_track_ids_not_embeddings():
    fusion = build_instance_fusion_class(SGG_ROOT)()
    objects = [{"clip_ft": _unit(0), "num_detections": 4, "track_names": [], "track_ids": [1, 2]},
               {"clip_ft": _unit(1), "num_detections": 2, "track_names": [], "track_ids": [3]}]
    fusion._track_to_object_index = {2: 0, 3: 1}
    fusion.name_ended_tracks(objects, [2, 3], frame_idx=5, decode_fn=_namer())
    assert objects[0]["track_names"][0]["label"] == "pillow"      # both tracks of object 0, not track 2 alone
    assert objects[1]["track_names"][0]["label"] == "lamp"


def test_fusion_deferred_names_use_the_namer_at_flush():
    fusion = build_instance_fusion_class(SGG_ROOT)()
    import threading
    fusion._lock, fusion._unnamed, fusion._decode_fn, fusion.track_name_log = threading.RLock(), [], _namer(), []
    objects = [{"clip_ft": _unit(0), "num_detections": 1, "track_names": [], "track_ids": [2]}]
    fusion.objects = objects
    fusion._track_to_object_index = {2: 0}
    event = {}
    fusion.name_ended_tracks(objects, [2], frame_idx=3, decode_fn=fusion._decode_fn, defer=True, events=[event])
    assert objects[0]["track_names"][0]["label"] is None
    fusion.flush_track_names()
    assert objects[0]["track_names"][0]["label"] == "cushion" and event["name"] == "cushion"


def test_tag_instances_with_namer_skips_novic_decoding():
    objects = [{"clip_ft": _unit(0), "num_detections": 3, "track_ids": [1, 2], "track_names": []},
               {"clip_ft": _unit(1), "num_detections": 1, "track_ids": [3], "track_names": []}]
    decoder = _FakeDecoder()
    objects = tag_instances(objects, decoder, min_name_score=0.15, namer=_namer())
    assert decoder.decoded_rows == 0
    assert [o["class_name"] for o in objects] == ["pillow", "lamp"]
    assert {o["named_by"] for o in objects} == {"detector_labels"}
    assert np.allclose(objects[0]["semantic_embedding"], _unit(0))   # the CLIP embedding is still the object's
