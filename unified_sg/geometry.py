"""3D geometry per object mask: lifting, location, extent, the 32-point shape, neighbours.

World frame: the episode's (Infinigen: z up). Camera poses are camera-to-world in OpenCV axes.
"""
from __future__ import annotations

import cv2
import numpy as np

N_SHAPE = 32
MAX_POINTS = 2048


def backproject(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """World points [n, 3] of the mask's pixels with valid depth."""
    v, u = np.nonzero(mask & (depth > 0))
    z = depth[v, u]
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * z
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * z
    return np.stack([x, y, z], 1) @ c2w[:3, :3].T + c2w[:3, 3]


def fps(p: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Farthest-point sampling; the order is the sampling order (prefixes are FPS sets too)."""
    if len(p) <= k:
        return p[rng.choice(len(p), k, replace=True)]
    sel = [int(rng.integers(len(p)))]
    d = np.linalg.norm(p - p[sel[0]], axis=1)
    for _ in range(k - 1):
        j = int(d.argmax())
        sel.append(j)
        d = np.minimum(d, np.linalg.norm(p - p[j], axis=1))
    return p[sel]


def object_geometry(depth, K, c2w, mask, rng, erode: bool = True, shape: bool = True) -> dict | None:
    """centroid [3], extent [3] (5-95 % percentiles, world axes), shape [32, 3] (world), n_points."""
    m = mask
    if erode:                                     # drop boundary pixels: depth there often belongs to the background
        e = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if e.sum() >= 30:
            m = e
    p = backproject(depth, K, c2w, m)
    if len(p) < 10:
        return None
    if len(p) > MAX_POINTS:
        p = p[rng.choice(len(p), MAX_POINTS, replace=False)]
    lo, hi = np.percentile(p, 5, 0), np.percentile(p, 95, 0)
    return dict(centroid=p.mean(0).astype(np.float32), extent=(hi - lo).astype(np.float32),
                shape=fps(p, N_SHAPE, rng).astype(np.float32) if shape else None, n_points=len(p))


def neighbours(centroids: np.ndarray, k: int = 4):
    """For each object, the k nearest other objects of the same frame: indices [N, k] (-1 = none), offsets [N, k, 3]."""
    N = len(centroids)
    idx = np.full((N, k), -1, np.int64)
    off = np.zeros((N, k, 3), np.float32)
    if N < 2:
        return idx, off
    d = np.linalg.norm(centroids[:, None] - centroids[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    order = np.argsort(d, 1)[:, :k]
    for i in range(N):
        js = [j for j in order[i] if np.isfinite(d[i, j])]
        idx[i, :len(js)] = js
        off[i, :len(js)] = centroids[js] - centroids[i]
    return idx, off
