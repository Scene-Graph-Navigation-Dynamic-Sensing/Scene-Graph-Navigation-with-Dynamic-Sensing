"""Where the masks come from.

  source     the sequence's own masks (data/sources.py): ground-truth instance masks, or a detector's masks saved
             with the sequence (det:<episode>@<masks>, video:<dir>@<masks>)
  panoptic   the repository's Mask2Former front end (perception/detection/panoptic_detector.py), with the settings of
             configs/pipeline.yaml -> detection.panoptic. Its BoT-SORT ids are ignored: identity is this package's job
  yoloe      the repository's prompt-free YOLOE (perception/detection/yoloe_seg_detector.py), detection.yoloe_seg_pf

The repository detectors are imported from the repository root (the parent of this package); nothing in them changes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


class Detector:
    """masks(i, rgb) -> (masks [N, H, W] bool, ground-truth ids [N] or None, class labels [N])."""

    def masks(self, i: int, rgb: np.ndarray):
        raise NotImplementedError


class SourceMasks(Detector):
    def __init__(self, episode, min_px: int):
        self.ep, self.min_px = episode, min_px

    def masks(self, i, rgb):
        ids, masks = self.ep.object_masks(i, min_px=self.min_px)
        nodes = self.ep.nodes(i)
        return masks, ids, [str(nodes.get(int(o), {}).get("class", "object")) for o in ids]


class RepoDetector(Detector):
    def __init__(self, kind: str, min_px: int, config: str = "configs/pipeline.yaml", device: str = "cuda"):
        import sys
        import yaml
        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        det = yaml.safe_load(open(REPO / config))["detection"]
        self.min_px, self.kind = min_px, kind
        if kind == "panoptic":
            from perception.detection.panoptic_detector import TrackedPanopticDetector
            p = det.get("panoptic") or {}
            self.model = TrackedPanopticDetector(model=p.get("model", "facebook/mask2former-swin-large-ade-panoptic"),
                                                 threshold=p.get("threshold", 0.5), device=device,
                                                 yoloe_union=p.get("yoloe_union"), validation=det.get("validation"))
        elif kind == "yoloe":
            from perception.detection.yoloe_seg_detector import YOLOESegDetector
            y = det.get("yoloe_seg_pf") or det
            self.model = YOLOESegDetector(y["weights"], conf_thresh=y.get("conf_thresh", 0.25),
                                          iou_thresh=y.get("iou_thresh", 0.5), img_size=y.get("img_size", 640),
                                          device=device)
        else:
            raise ValueError(kind)

    def masks(self, i, rgb):
        out = self.model.track(rgb) if self.kind == "panoptic" else self.model.detect(rgb)
        ms = [np.asarray(d.mask, bool) for d in out]
        ms = [m for m in ms if m.sum() >= self.min_px]
        H, W = rgb.shape[:2]
        masks = np.stack(ms) if ms else np.zeros((0, H, W), bool)
        return masks, None, ["object"] * len(ms)


def make_detector(kind: str, episode, min_px: int, device: str = "cuda") -> Detector:
    return SourceMasks(episode, min_px) if kind == "source" else RepoDetector(kind, min_px, device=device)
