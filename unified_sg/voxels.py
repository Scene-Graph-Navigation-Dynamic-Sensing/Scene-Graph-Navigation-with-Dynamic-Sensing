"""Adaptive voxels: at most M occupied voxels per object, whatever its size. The voxel size starts from the first view
(surfaces fill about (size / s)^2 cells, so s0 = diagonal / sqrt(M), but never below MIN_S = 1 cm) and grows by GROW whenever more than M cells are
occupied (cells re-binned by their mean points). Each cell keeps its point count and mean position (usable as a
vertex). Memory: M x (count + 3 floats), fixed.
"""
from __future__ import annotations

import numpy as np

GROW = 1.25
MIN_S = 0.01              # smallest voxel (m): a small object gets fewer than M cells instead of ever finer ones (depth
                          # noise is ~1 cm, so finer cells would only track noise and make the model jitter)
LINK = 3.0                # main_cluster: points closer than LINK x the median nearest-neighbour distance are linked
KEEP_SHARE = 0.15         # ... clusters with at least this share of the view's points are kept (the largest always)


def main_cluster(P: np.ndarray) -> np.ndarray:
    """bool [n]: the view's points on the object itself. A mask's edge pixels can take depth from the surface behind
    the object; those points form strips away from the object (connected among themselves, so the isolated-point
    filter keeps them) and would stay in the voxel model for good as far, low-count cells."""
    n = len(P)
    if n < 8:
        return np.ones(n, bool)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    tree = cKDTree(P)
    d1 = tree.query(P, 2)[0][:, 1]
    pairs = tree.query_pairs(LINK * max(float(np.median(d1)), 1e-4), output_type="ndarray")
    if len(pairs) == 0:
        return np.ones(n, bool)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    cnt = np.bincount(lab)
    keep = (cnt >= KEEP_SHARE * n)
    keep[cnt.argmax()] = True
    return keep[lab]


class AdaptiveVoxels:
    def __init__(self, M: int):
        self.M = M
        self.s = None
        self.keys = np.zeros((0, 3), np.int64)
        self.cnt = np.zeros(0, np.float64)
        self.sum = np.zeros((0, 3), np.float64)

    def _bin(self, P, w, S):
        k = np.floor(P / self.s).astype(np.int64)
        u, inv = np.unique(k, axis=0, return_inverse=True)
        inv = inv.ravel()
        cnt = np.bincount(inv, weights=w)
        sm = np.stack([np.bincount(inv, weights=S[:, d]) for d in range(3)], 1)
        return u, cnt, sm

    def add(self, P):
        if len(P) == 0:
            return
        if self.s is None:
            d = float(np.linalg.norm(np.percentile(P, 97, 0) - np.percentile(P, 3, 0)))
            self.s = max(d / np.sqrt(self.M), MIN_S)
        pts = np.concatenate([self.sum / np.maximum(self.cnt[:, None], 1e-9), P]) if len(self.cnt) else P
        w = np.concatenate([self.cnt, np.ones(len(P))]) if len(self.cnt) else np.ones(len(P))
        S = np.concatenate([self.sum, P]) if len(self.cnt) else P.astype(np.float64)
        self.keys, self.cnt, self.sum = self._bin(pts, w, S)
        while len(self.keys) > self.M:                      # too many cells: coarser voxels, re-bin cell means
            self.s *= GROW
            m = self.sum / self.cnt[:, None]
            self.keys, self.cnt, self.sum = self._bin(m, self.cnt, self.sum)

    @property
    def means(self):
        return (self.sum / self.cnt[:, None]).astype(np.float32)

    @property
    def centres(self):
        return ((self.keys + 0.5) * self.s).astype(np.float32)


_FACES = [((-1, 0, 0), [[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]]), ((1, 0, 0), [[1, 0, 0], [1, 0, 1], [1, 1, 1], [1, 1, 0]]),
          ((0, -1, 0), [[0, 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0]]), ((0, 1, 0), [[0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]]),
          ((0, 0, -1), [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]), ((0, 0, 1), [[0, 0, 1], [0, 1, 1], [1, 1, 1], [1, 0, 1]])]


def cube_mesh(keys, s):
    """Outer faces of the occupied voxels (faces between two occupied voxels dropped) -> V, triangles."""
    occ = {tuple(k) for k in keys}
    V, F = [], []
    for k in keys:
        for n, quad in _FACES:
            if (k[0] + n[0], k[1] + n[1], k[2] + n[2]) in occ:
                continue
            base = len(V)
            V += [((np.array(k) + np.array(q)) * s) for q in quad]
            F += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
    return np.array(V, np.float32).reshape(-1, 3), np.array(F, int).reshape(-1, 3)
