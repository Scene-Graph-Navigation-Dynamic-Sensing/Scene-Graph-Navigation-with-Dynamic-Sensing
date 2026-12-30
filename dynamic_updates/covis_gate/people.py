"""Voxels of the memory that are a person: someone who sat or walked there while the memory was recorded is gone at the next
visit, which is no change of the scene (5 of the 19 vanished regions left on the real Go2's explore_7, 2026-12-30)."""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger("covis_gate")
WORDS = {"person", "man", "woman", "boy", "girl", "people", "human", "student", "child"}


def person_share(pts: np.ndarray, frames, tol) -> np.ndarray:
    """Per point: of the frames that show it (|depth - z| <= tol(z)), the share where it lies on a person.
    frames: iterable of (depth, valid, pose, K, person mask)."""
    from change_detection import project

    seen, on = np.zeros(len(pts), np.int32), np.zeros(len(pts), np.int32)
    for depth, valid, pose, K, mask in frames:
        ii, r, c, z = project(pts, pose, K, *valid.shape)
        ok = valid[r, c] & (np.abs(depth[r, c] - z) <= tol(z))
        ii, r, c = ii[ok], r[ok], c[ok]
        seen[ii] += 1
        on[ii[mask[r, c]]] += 1
    return on / np.maximum(seen, 1)


def person_mask(model, rgb: np.ndarray, conf: float = 0.25, grow_px: int = 5) -> np.ndarray:
    q = model.predict(rgb[..., ::-1], conf=conf, verbose=False, imgsz=640)[0]
    m = np.zeros(rgb.shape[:2], np.uint8)
    if q.masks is not None:
        for cl, mk in zip(q.boxes.cls.tolist(), q.masks.data.cpu().numpy()):
            if q.names[int(cl)].lower() in WORDS:
                m |= cv2.resize(mk.astype(np.uint8), rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    return cv2.dilate(m, np.ones((2 * grow_px + 1,) * 2, np.uint8)) > 0


def memory_person_share(memory, K: np.ndarray, pts: np.ndarray, weights: str, tol) -> np.ndarray:
    """person_share() of the memory's own frames (run_projection_update.MemoryFrames)."""
    from ultralytics import YOLOE

    model = YOLOE(str(Path(weights)))
    found = 0

    def frames():
        nonlocal found
        for j in range(len(memory.names)):
            mask = person_mask(model, memory.rgb(j))
            found += bool(mask.any())
            point, valid = memory.geometry(j)
            yield point[..., 2], valid, memory.poses[j], K, mask
    share = person_share(pts, frames(), tol)
    logger.info(f"[4b hypotheses] people in {found} of {len(memory.names)} memory frames, {int((share >= 0.5).sum())} voxels are theirs")
    return share
