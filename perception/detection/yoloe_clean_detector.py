"""detection.backend "yoloe_clean": YOLOE-26x-seg-pf with its own clean-up, as the pipeline's detector.

Chosen on Replica room_0 (results/yoloe_only/room_0/report.md, scripts/eval_yoloe_only_frontend.py variant
`pano_probe`): 96.0% frame precision and 52/72 objects found, against 92.1% / 50/72 for Mask2Former panoptic, at
113 ms/frame against 284 ms (results/yoloe_only/speed_room_0.md). Per frame:

  1. YOLOE-26x-seg-pf, one forward pass: masks, YOLOE's own label, its top-k vocabulary scores and a YOLOE
     embedding per detection (perception/detection/yoloe_pf_embedder.py; BGR input, retina masks)
  2. label filter: drop detections whose YOLOE label names a place or surface (wall, floor, room, ...;
     detection.yoloe_clean.nonobject_file)
  3. stuff probe: drop detections a logistic thing / stuff probe on the YOLOE embedding calls stuff
     (scripts/train_yoloe_stuff_probe.py; detection.yoloe_clean.probe)
  4. panoptic resolution: every pixel to one detection, small masks first; a detection owning less than keep_frac
     of its mask is dropped (object_fusion/yoloe_label_aggregator.py panoptic_resolve)
  5. BoT-SORT on what is left

Each detection keeps its YOLOE embedding (TrackedDetection.embedding). With semantic_decoding.embedding "yoloe" it is
the object's embedding for fusion and CLIP is not loaded (semantic_decoding/yoloe_embedder.py); with "clip" it is used
only by the probe and CLIP embeds each crop (semantic_decoding/clip_embedder.py).
YOLOE's per-detection labels are kept per track id in `evidence` (TrackEvidence), which names objects when
semantic_decoding.naming is "yoloe" (YOLOETrackNamer) instead of decoding the CLIP embedding with NOVIC.
"""
from __future__ import annotations

import logging
import threading
from collections import defaultdict
from pathlib import Path

import numpy as np

from perception.detection.tracked_yoloe_detector import TrackedDetection, TrackStats

logger = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[2]


def _repo_path(p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else REPO_ROOT / p


class TrackEvidence:
    """track id -> YOLOE naming evidence (LabelEvidence) of each of its detections. Written by the detection
    thread, read by fusion / naming, hence the lock."""

    def __init__(self):
        self._lock = threading.Lock()
        self._by_track: dict[int, list] = defaultdict(list)
        self._by_id: dict[int, list] = defaultdict(list)    # the 3D tracker's ids (rekey)
        self.rekeyed = False

    def add(self, track_id: int, evidence) -> None:
        with self._lock:
            self._by_track[int(track_id)].append(evidence)

    def rekey(self, old_ids, new_ids) -> None:
        """tracking3d: this frame's detections get the 3D tracker's ids (object_fusion/tracking3d_ids.py). Each
        detection's evidence (the last one track() added under its BoT-SORT id) is filed under its new id, and
        get() reads the new ids from then on. Call right after track(), on the frame's detections."""
        with self._lock:
            self.rekeyed = True
            for old, new in zip(old_ids, new_ids):
                lst = self._by_track.get(int(old))
                if int(old) >= 0 and int(new) >= 0 and lst:
                    self._by_id[int(new)].append(lst[-1])

    def get(self, track_ids) -> list:
        with self._lock:
            src = self._by_id if self.rekeyed else self._by_track
            return [e for t in set(int(t) for t in track_ids or []) for e in src.get(t, [])]

    def clear(self) -> None:
        with self._lock:
            self._by_track.clear()
            self._by_id.clear()


class CleanYOLOEDetector:
    def __init__(self, weights_path: str, conf_thresh: float = 0.10, iou_thresh: float = 0.5, img_size: int = 1024,
                 device: str = "cuda", tracker: str = "botsort.yaml", nonobject_file: str | None = None,
                 probe: dict | None = None, panoptic: dict | None = None, text_weights: str | None = None,
                 projection_cache: str | None = None, topk: int = 10):
        from object_fusion.yoloe_label_aggregator import LabelEvidence
        from perception.detection.detection_validation import nonobject_labels
        from perception.detection.yoloe_pf_embedder import YOLOEPromptFree, YOLOETracker

        cache = projection_cache or str(REPO_ROOT / "data" / "cache" / (Path(weights_path).stem + ".textproj.npz"))
        self.det = YOLOEPromptFree(weights_path, text_weights, conf_thresh, iou_thresh, img_size, device, topk=topk,
                                   projection_cache=cache)
        self.tracker_cfg = tracker
        self.tracker = YOLOETracker(str(_repo_path(tracker)) if _repo_path(tracker).exists() else tracker)
        self.nonobject = nonobject_labels(str(_repo_path(nonobject_file))) if nonobject_file else frozenset()
        self.probe = None
        p = probe or {}
        if p.get("enabled"):
            d = np.load(_repo_path(p["path"]))
            self.probe = (d["w"].astype(np.float32), float(d["b"]), float(p.get("threshold", d["threshold"])))
        pn = panoptic or {}
        self.panoptic = pn if pn.get("enabled", True) else None
        self.evidence = TrackEvidence()
        self._LabelEvidence = LabelEvidence
        self.names = self.det.names
        self.vocab_text = self.det.vocab_text
        self.stats = TrackStats()
        self._seen: set[int] = set()
        logger.info("YOLOE clean detector: %s, label filter %d words, probe %s, panoptic %s", weights_path,
                    len(self.nonobject), "on" if self.probe else "off", self.panoptic or "off")

    def reset(self) -> None:
        self.tracker = type(self.tracker)(str(_repo_path(self.tracker_cfg)) if _repo_path(self.tracker_cfg).exists()
                                          else self.tracker_cfg)
        self.evidence.clear()
        self._seen.clear()
        self.stats = TrackStats()

    def clean(self, dets: list) -> list:
        """Steps 2-4 on one frame's PFDetections."""
        from object_fusion.yoloe_label_aggregator import drop_labels, panoptic_resolve
        drop = self.stats.dropped_by_validation
        dets, n = drop_labels(dets, self.nonobject)
        drop["label_vocab"] = drop.get("label_vocab", 0) + n
        if self.probe is not None and dets:
            w, b, thr = self.probe
            p = 1 / (1 + np.exp(-(np.stack([d.embedding for d in dets]) @ w + b)))
            drop["stuff_probe"] = drop.get("stuff_probe", 0) + int((p > thr).sum())
            dets = [d for d, pp in zip(dets, p) if pp <= thr]
        if self.panoptic is not None and dets:
            dets, n = panoptic_resolve(dets, self.panoptic.get("order", "small"), self.panoptic.get("keep_frac", 0.5))
            drop["panoptic"] = drop.get("panoptic", 0) + n
        return dets

    def track(self, image_rgb: np.ndarray) -> list[TrackedDetection]:
        dets = self.tracker.update(self.clean(self.det.detect(image_rgb)), image_rgb)
        self.stats.frames += 1
        out = []
        for d in dets:
            tid = d.track_id
            is_new = tid not in self._seen
            if is_new:
                self._seen.add(tid)
                self.stats.new_tracks += 1
            self.stats.track_lengths[tid] = self.stats.track_lengths.get(tid, 0) + 1
            self.stats.detections += 1
            self.evidence.add(tid, self._LabelEvidence.from_detection(d))
            out.append(TrackedDetection(bbox=np.asarray(d.bbox, np.float32), mask=d.mask, conf=d.conf, track_id=tid,
                                        is_new_track=is_new, embedding=d.embedding, label=d.label))
        return out


class YOLOETrackNamer:
    """semantic_decoding.naming "yoloe": an object's name from the YOLOE labels of every detection of the tracks
    that fed it (object_fusion/yoloe_label_aggregator.py, default strategy quality_vote: confidence x view
    quality, the best per-detection strategy on room_0). Returns NOVIC-like TagResults so the rest of naming
    (confidence pooling, support surfaces, near-duplicate merge, unknown) runs unchanged: score = the winner's
    share of the votes, top_k = the labels by vote share."""

    def __init__(self, evidence: TrackEvidence, names, vocab_text, strategy: str = "quality_vote", top_k: int = 5):
        self.evidence, self.names, self.vocab_text = evidence, names, vocab_text
        self.strategy, self.k = strategy, top_k

    def __call__(self, track_ids):
        from object_fusion.yoloe_label_aggregator import aggregate, vote_shares
        from semantic_decoding.novic.novic_decoder import TagResult
        ev = self.evidence.get(track_ids)
        if not ev:
            return TagResult(label="unknown", score=0.0, embedding=np.zeros(0, np.float32), top_k=[])
        label = aggregate(ev, self.strategy, self.names, self.vocab_text)
        shares = vote_shares(ev, self.strategy, self.names)
        top = sorted(shares.items(), key=lambda kv: -kv[1])[: self.k]
        if label not in dict(top):
            top = [(label, shares.get(label, 0.0))] + top[: self.k - 1]
        else:
            top = [(label, shares[label])] + [t for t in top if t[0] != label]
        return TagResult(label=label, score=float(shares.get(label, 0.0)), embedding=np.zeros(0, np.float32),
                         top_k=[(a, float(b)) for a, b in top])

    names_tracks = True        # tells instance_fusion / instance_tagger to pass track ids, not embeddings

    def name_tracks(self, track_id_lists) -> list:
        return [self(t) for t in track_id_lists]

    def name_objects(self, objects) -> list:
        return [self(o.get("track_ids") or []) for o in objects]


def from_config(det_cfg: dict) -> CleanYOLOEDetector:
    c = det_cfg.get("yoloe_clean") or {}
    return CleanYOLOEDetector(det_cfg["weights"], det_cfg["conf_thresh"], det_cfg["iou_thresh"], det_cfg["img_size"],
                              det_cfg["device"], det_cfg.get("tracker", "botsort.yaml"), c.get("nonobject_file"),
                              c.get("probe"), c.get("panoptic"), c.get("text_weights"))
