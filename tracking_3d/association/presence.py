"""Presence check: is a node that should be visible, but was not detected, still there?

Detectors miss objects for a frame or two. Before such a miss counts against the node, two cheap tests look at the
place it should be:
  appearance  pooled image features inside the convex outline of its projected shape, vs its reference (features
              under its own masks, averaged over its matches): cosine >= PresenceConfig.cos
  depth       share of its visible shape points lying on the observed surface (not in front of a farther one)
              >= PresenceConfig.on_surface
Both passing: the object is still there and the miss is not counted.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..geometry import shape
from ..memory import Node
from ..structures import Frame
from .cues import OCC_TOL_M, OCC_TOL_REL

SURFACE_TOL_M, SURFACE_TOL_REL = 0.10, 0.05


def region_feature(fmap: np.ndarray, weight: np.ndarray) -> np.ndarray | None:
    """fmap [G, G, d], weight [G, G] -> unit weighted mean feature (None if the weight is empty)."""
    w = weight.astype(np.float32)
    if w.sum() < 1e-3:
        return None
    f = np.tensordot(w, fmap.astype(np.float32), axes=([0, 1], [0, 1])) / w.sum()
    return f / max(float(np.linalg.norm(f)), 1e-8)


def mask_weight(mask: np.ndarray, G: int) -> np.ndarray:
    """Boolean mask (any resolution) -> share of each of the G x G cells it covers."""
    return cv2.resize(mask.astype(np.float32), (G, G), interpolation=cv2.INTER_AREA)


def presence(node: Node, frame: Frame) -> tuple[float, float]:
    """-> (appearance cosine, share of visible points on the observed surface); (0, 0) if it cannot be judged."""
    ui, vi, _, vis = shape.project_points(node.V, frame.c2w, frame.K, frame.depth_q, frame.q, OCC_TOL_M, OCC_TOL_REL)
    if vis.sum() < 3 or node.pref is None or frame.fmap is None:
        return 0.0, 0.0
    w2c = np.linalg.inv(frame.c2w)
    z = (node.V[vis] @ w2c[:3, :3].T + w2c[:3, 3])[:, 2]
    d = frame.depth_q[vi[vis], ui[vis]].astype(np.float32)
    on = (d > 0) & (np.abs(d - z) < np.maximum(SURFACE_TOL_M, SURFACE_TOL_REL * z))
    hull = np.zeros(frame.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.stack([ui[vis], vi[vis]], 1).astype(np.int32)), 1)
    f = region_feature(frame.fmap, mask_weight(hull, frame.fmap.shape[0]))
    return (float(f @ node.pref) if f is not None else 0.0), float(on.mean())


def should_be_visible(inview: float, visible: float) -> bool:
    """At least 30 % of the shape in view, and at least half of that (and 25 % of all) not hidden."""
    return inview >= 0.3 and visible >= max(0.5 * inview, 0.25)
