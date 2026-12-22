"""Object masks -> the region inputs of the relation head: boxes, coverage rasters, fill.

Regions smaller than 0.2 % of the image are dropped and at most 60 are kept, largest first (the setting the
head was trained with).
"""
from __future__ import annotations

import numpy as np

MIN_AREA_FRAC = 0.002
MAX_BOXES = 60


def select(ids: np.ndarray, masks: list[np.ndarray] | np.ndarray):
    """(ids, masks) -> (kept ids, kept masks, xyxy pixel boxes), largest first."""
    if not len(masks):
        return np.zeros(0, np.int64), [], np.zeros((0, 4), np.float32)
    H, W = masks[0].shape
    area = np.array([m.sum() for m in masks])
    order = [k for k in np.argsort(-area, kind="stable") if area[k] >= MIN_AREA_FRAC * H * W][:MAX_BOXES]
    kept = [masks[k] for k in order]
    boxes = []
    for m in kept:
        ys, xs = np.nonzero(m)
        boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    return np.asarray([ids[k] for k in order], np.int64), kept, np.asarray(boxes, np.float32).reshape(-1, 4)


def from_id_image(ids: np.ndarray):
    """An instance-id image (0 = none) -> (ids, masks, boxes) as select()."""
    u = np.unique(ids[ids > 0])
    return select(u, [ids == k for k in u])


def encode(masks: list[np.ndarray], boxes: np.ndarray, device) -> dict:
    """Kept masks and boxes -> head inputs for a batch of one: boxes (cx, cy, w, h normalised), cov, fill."""
    import torch
    from relsgg.api import RelateAnything
    H, W = masks[0].shape
    cov, fill = RelateAnything._rasterize(masks, boxes, W, H)
    xy = boxes / np.array([W, H, W, H], np.float32)
    cxcywh = np.stack([(xy[:, 0] + xy[:, 2]) / 2, (xy[:, 1] + xy[:, 3]) / 2, xy[:, 2] - xy[:, 0], xy[:, 3] - xy[:, 1]], -1)
    return {"boxes": torch.from_numpy(cxcywh.astype(np.float32))[None].to(device),
            "cov": cov.float().to(device), "fill": fill.float().to(device),
            "box_counts": torch.tensor([len(masks)], device=device)}
