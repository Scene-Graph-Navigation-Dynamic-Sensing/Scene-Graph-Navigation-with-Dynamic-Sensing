"""Floor, ceiling and wall regions from depth, and the voxel point sets used for 3D cues.

The head was trained on 3RScan, where floor, walls and ceiling are labelled objects ("lamp standing on floor",
"picture attached to wall"). Object detectors usually drop them, so they are made from depth: floor and ceiling are
the up / down facing points at the floor / ceiling height, walls the remaining vertical points no object mask
covers, split into planes by their axis direction and offset (indoor scenes are mostly Manhattan). The world frame
must be gravity-aligned (z up).
"""
from __future__ import annotations

import numpy as np

FLOOR, CEILING, WALL0 = 1_000_000, 1_000_001, 1_000_002      # structure ids (object ids must stay below)
CELL = 0.05
DS = 4                     # structure masks at 1/4 resolution
WALL_MERGE_M = 0.10        # wall points within this offset of a known plane (same axis) join it
MIN_WALL_PX = 100          # pixels (1/4 resolution) a wall plane needs in a frame


def structure_name(i: int) -> str | None:
    return None if i < FLOOR else "floor" if i == FLOOR else "ceiling" if i == CEILING else "wall"


def world_grid(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, ds: int):
    """World points [h, w, 3] and validity of a metric depth image subsampled by ds (pixel centres)."""
    d = depth[ds // 2::ds, ds // 2::ds]
    h, w = d.shape
    u = (np.arange(w) * ds + ds // 2)[None].repeat(h, 0)
    v = (np.arange(h) * ds + ds // 2)[:, None].repeat(w, 1)
    pc = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1)
    return pc @ c2w[:3, :3].T + c2w[:3, 3], d > 0


def normals(P: np.ndarray, valid: np.ndarray, cam: np.ndarray):
    """Unit normals (towards the camera) of a point grid, and where they are defined."""
    n = np.zeros_like(P)
    c = np.cross(P[1:-1, 2:] - P[1:-1, :-2], P[2:, 1:-1] - P[:-2, 1:-1])
    n[1:-1, 1:-1] = c / (np.linalg.norm(c, axis=-1, keepdims=True) + 1e-9)
    n[((cam - P) * n).sum(-1) < 0] *= -1
    ok = valid.copy()
    ok[1:-1, 1:-1] &= valid[2:, 1:-1] & valid[:-2, 1:-1] & valid[1:-1, 2:] & valid[1:-1, :-2]
    ok[[0, -1]] = False
    ok[:, [0, -1]] = False
    return n, ok


class VoxelPoints:
    """Points per id, one per CELL-sized cell (first point kept), at most max_pts per id."""

    def __init__(self, cell: float = CELL, max_pts: int = 20000):
        self.cell, self.max_pts = cell, max_pts
        self.pts, self.keys = {}, {}

    def add(self, i: int, p: np.ndarray) -> None:
        if not len(p) or len(self.pts.get(i, ())) >= self.max_pts:
            return
        c = np.floor(p / self.cell).astype(np.int64) + (1 << 20)
        k = (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]
        k, first = np.unique(k, return_index=True)
        old = self.keys.get(i, np.zeros(0, np.int64))
        new = ~np.isin(k, old, assume_unique=True)
        if new.any():
            self.keys[i] = np.union1d(old, k[new])
            self.pts[i] = np.concatenate([self.pts.get(i, np.zeros((0, 3))), p[first[new]]])

    def __getitem__(self, i):
        return self.pts[i]

    def get(self, i, default=None):
        return self.pts.get(i, default)


class Structure:
    """Per-frame floor / ceiling / wall masks (1/DS resolution) and their accumulated points.

    floor_z / ceil_z: heights in the world frame; when not given, estimated from the up / down facing points seen
    so far (2nd / 98th percentile)."""

    def __init__(self, floor_z: float | None = None, ceil_z: float | None = None):
        self.floor_z, self.ceil_z = floor_z, ceil_z
        self._fixed = (floor_z is not None, ceil_z is not None)
        self._up, self._down = [], []
        self.planes = []
        self.points = VoxelPoints()

    def _plane(self, axis: int, off: float) -> int:
        for k, (a, o) in enumerate(self.planes):
            if a == axis and abs(o - off) < WALL_MERGE_M:
                return WALL0 + k
        self.planes.append((axis, off))
        return WALL0 + len(self.planes) - 1

    def _heights(self, P, n, ok):
        rng = np.random.default_rng(len(self._up))
        for lst, m in ((self._up, ok & (n[..., 2] > 0.9)), (self._down, ok & (n[..., 2] < -0.9))):
            z = P[m, 2]
            lst.append(z[rng.choice(len(z), min(len(z), 500), replace=False)] if len(z) else z)
        up, down = np.concatenate(self._up), np.concatenate(self._down)
        if not self._fixed[0] and len(up) > 50:
            self.floor_z = float(np.percentile(up, 2))
        if not self._fixed[1] and len(down) > 50:
            self.ceil_z = float(np.percentile(down, 98))

    def frame(self, depth, K, c2w, covered: np.ndarray | None = None) -> dict:
        """-> {structure id: bool mask at 1/DS resolution}. covered: pixels object masks own (any resolution)."""
        P, valid = world_grid(depth, K, c2w, DS)
        n, ok = normals(P, valid, c2w[:3, 3])
        self._heights(P, n, ok)
        if covered is not None:
            ok &= ~covered[DS // 2::DS, DS // 2::DS][:ok.shape[0], :ok.shape[1]]
        z = P[..., 2]
        out = {}
        fz = self.floor_z if self.floor_z is not None else np.inf
        cz = self.ceil_z if self.ceil_z is not None else np.inf
        for sid, m in ((FLOOR, ok & (n[..., 2] > 0.9) & (np.abs(z - fz) < 0.05)),
                       (CEILING, ok & (n[..., 2] < -0.9) & (np.abs(z - cz) < 0.08))):
            if m.any():
                out[sid] = m
                self.points.add(sid, P[m])
        vert = ok & (np.abs(n[..., 2]) < 0.15)
        if self.floor_z is not None:
            vert &= z > self.floor_z + 0.05
        if self.ceil_z is not None:
            vert &= z < self.ceil_z - 0.05
        ang = np.degrees(np.arctan2(n[..., 1], n[..., 0]))
        vert &= np.abs(ang - np.round(ang / 90.0) * 90.0) < 12
        if vert.any():
            ys, xs = np.nonzero(vert)
            ax = np.round(ang[ys, xs] / 90.0).astype(int) % 4                 # +x, +y, -x, -y
            p = P[ys, xs]
            off = np.where(ax % 2 == 0, p[:, 0], p[:, 1])                       # plane x = c or y = c
            wid = np.full(len(ax), -1)
            for a in range(4):
                sel = np.nonzero(ax == a)[0]
                bins = np.round(off[sel] / WALL_MERGE_M).astype(int)
                for b in np.unique(bins):
                    s = sel[bins == b]
                    if len(s) >= MIN_WALL_PX:
                        wid[s] = self._plane(a, float(np.median(off[s])))
            for sid in np.unique(wid[wid >= 0]):
                s = wid == sid
                m = np.zeros_like(vert)
                m[ys[s], xs[s]] = True
                out[int(sid)] = m
                self.points.add(int(sid), p[s])
        return out
