"""Adaptive voxel model of one object: at most M occupied cells, whatever the object's size.

The cell size starts from the first view (a surface fills about (size / s)^2 cells, so s0 = diagonal / sqrt(M), never
below min_cell) and grows by GROW whenever more than M cells are occupied (cells are re-binned by their mean points).
Each cell keeps its point count and the sum of its points; the cells' mean points are the object's shape points.
Memory per object is fixed: M x (count + 3 floats).
"""
from __future__ import annotations

import numpy as np

GROW = 1.25
LINK = 3.0                  # main_cluster: points closer than LINK x the median nearest-neighbour distance are linked
KEEP_SHARE = 0.15           # ... clusters holding at least this share of the view's points are kept (the largest always)


def main_cluster(P: np.ndarray) -> np.ndarray:
    """bool [n]: the view's points on the object itself. Pixels at a mask's edge can take depth from the surface
    behind the object; those points form strips away from it, and would otherwise stay in the model for good."""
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
    keep = cnt >= KEEP_SHARE * n
    keep[cnt.argmax()] = True
    return keep[lab]


class AdaptiveVoxels:
    def __init__(self, max_cells: int, min_cell: float):
        self.M = max_cells
        self.min_cell = min_cell
        self.s: float | None = None                     # cell size (m)
        self.keys = np.zeros((0, 3), np.int64)          # integer cell coordinates
        self.cnt = np.zeros(0, np.float64)              # points per cell
        self.sum = np.zeros((0, 3), np.float64)         # sum of the points per cell

    def _bin(self, P, w, S):
        k = np.floor(P / self.s).astype(np.int64)
        u, inv = np.unique(k, axis=0, return_inverse=True)
        inv = inv.ravel()
        cnt = np.bincount(inv, weights=w)
        sm = np.stack([np.bincount(inv, weights=S[:, d]) for d in range(3)], 1)
        return u, cnt, sm

    def add(self, P: np.ndarray) -> None:
        """Add a view's points; existing cells take part as their mean points weighted by their counts."""
        if len(P) == 0:
            return
        if self.s is None:
            d = float(np.linalg.norm(np.percentile(P, 97, 0) - np.percentile(P, 3, 0)))
            self.s = max(d / np.sqrt(self.M), self.min_cell)
        pts = np.concatenate([self.sum / np.maximum(self.cnt[:, None], 1e-9), P]) if len(self.cnt) else P
        w = np.concatenate([self.cnt, np.ones(len(P))]) if len(self.cnt) else np.ones(len(P))
        S = np.concatenate([self.sum, P]) if len(self.cnt) else P.astype(np.float64)
        self.keys, self.cnt, self.sum = self._bin(pts, w, S)
        while len(self.keys) > self.M:                  # too many cells: coarser cells, re-bin the cell means
            self.s *= GROW
            m = self.sum / self.cnt[:, None]
            self.keys, self.cnt, self.sum = self._bin(m, self.cnt, self.sum)

    @property
    def means(self) -> np.ndarray:
        """[n_cells, 3] mean point of each cell: the object's shape points."""
        return (self.sum / self.cnt[:, None]).astype(np.float32)
