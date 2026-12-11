"""Low-poly object shapes from posed depth: a solid model by space carving, then a vertex budget (64) spent two ways.

1. carve        solid occupancy grid in the object's upright frame. Start full (the object's box, from its fused points);
                every depth frame that sees the object clears the voxels lying in front of the observed surface
                (free space). What stays is the object's volume plus space no camera saw (the back against a wall,
                the underside) - the "visual hull" of space carving (Kutulakos & Seitz 2000), with depth instead of
                silhouettes. Quarter-resolution depth holds the nearest surface of each block, so carving is
                conservative (never cuts into the object).
2. box_cover    cuboid abstraction: at most `kmax` axis-aligned boxes (in the object frame) greedily covering the solid
                (each box grown from the deepest uncovered voxel while the added slab stays mostly solid); 8 corners per
                box -> 8 boxes = 64 vertices. Same family as cuboid scene abstraction (Tulsiani et al. 2017,
                MonteBoxFinder 2022, Kluger et al. 2024), here by greedy growing on the carved grid instead of learning.
3. qem_mesh     marching cubes on the solid, then quadric-error edge collapse (Garland & Heckbert 1997) down to at most
                `max_v` vertices: the standard reconstruct-then-decimate low-poly pipeline.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import ndimage

from unified_sg import primitives as pr

CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
BOX_FACES = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


class Solid:
    """Occupancy grid: occ[i, j, k] for the voxel centred at c + R @ (lo + (ijk + 0.5) s)."""

    def __init__(self, occ, lo, s, c, R):
        self.occ, self.lo, self.s, self.c, self.R = occ, lo, s, c, R

    def to_world(self, L):
        return self.c + L @ self.R.T


class SolidMap:
    """Incremental space carving with evidence (log-odds) per voxel, as in OctoMap: a view adds FREE to the voxels it
    sees in front of the observed surface and HIT to the voxels holding its points; a voxel is solid while its value
    stays above THR. Unseen voxels start at 0 (solid: the carving prior), so a voxel needs >= 3 free views to be
    cleared and one bad view (pose / depth error) cannot cut a permanent hole; its own points restore it.
    The grid lives in the object's upright frame with `res` voxels along the longest side; it is rebuilt (values
    resampled) when the object's points leave it, i.e. the object turns out bigger than seen so far."""
    HIT, FREE, THR, LO, HI = 0.85, -0.4, -1.0, -2.0, 3.5

    def __init__(self, res: int = 48, pad: float = 0.03, margin: float = 0.01):
        self.res, self.pad, self.margin = res, pad, margin
        self.L = None
        self.pts = np.zeros((0, 3))
        self.views = 0
        self.rng = np.random.default_rng(0)

    # grid
    def _frame(self):
        P = self.pts
        c, R = pr.pca_frame(P, upright=True)
        Lp = (P - c) @ R
        lo = np.percentile(Lp, 0.5, 0) - self.pad
        lo[2] += self.pad                                      # no pad below: under the floor is never seen
        hi = np.percentile(Lp, 99.5, 0) + self.pad
        s = max(float((hi - lo).max()) / self.res, 0.004)
        n = np.maximum(np.ceil((hi - lo) / s).astype(int), 1)
        return c, R, lo, s, n

    def centres(self):
        ijk = np.stack(np.meshgrid(*[np.arange(k) for k in self.n], indexing="ij"), -1).reshape(-1, 3)
        return self.c + (self.lo + (ijk + 0.5) * self.s) @ self.R.T

    def _index(self, W):
        """world points -> (flat voxel index, inside grid)"""
        Lp = (W - self.c) @ self.R
        ijk = np.floor((Lp - self.lo) / self.s).astype(int)
        ok = ((ijk >= 0) & (ijk < self.n)).all(1)
        ijk = np.clip(ijk, 0, self.n - 1)
        return np.ravel_multi_index(ijk.T, self.n), ok

    def _rebuild(self):
        c, R, lo, s, n = self._frame()
        old = None if self.L is None else (self.c, self.R, self.lo, self.s, self.n, self.L)
        self.c, self.R, self.lo, self.s, self.n = c, R, lo, s, n
        if old is None:
            self.L = np.zeros(int(np.prod(n)), np.float32)
            return
        W = self.centres()
        oc, oR, olo, os_, on, oL = old
        ijk = np.floor((((W - oc) @ oR) - olo) / os_).astype(int)
        ok = ((ijk >= 0) & (ijk < on)).all(1)
        self.L = np.zeros(len(W), np.float32)
        self.L[ok] = oL[np.ravel_multi_index(np.clip(ijk[ok], 0, on - 1).T, on)]

    def _needs_rebuild(self, P):
        if self.L is None:
            return True
        Lp = (P - self.c) @ self.R
        out = ((Lp < self.lo - self.s) | (Lp > self.lo + self.n * self.s + self.s)).any(1)
        return out.mean() > 0.02

    # evidence
    def add(self, P, cam=None):
        """P: this view's surface points of the object (world); cam: (c2w, K, depth_q, Q) of the view, or None (points
        only, e.g. absorbing a merged node)."""
        if len(P) == 0:
            return
        self.pts = pr.thin(np.concatenate([self.pts, P]), rng=self.rng)
        if len(self.pts) < 20:
            return
        if self._needs_rebuild(P):
            self._rebuild()
        fi, ok = self._index(P)
        hit = np.unique(fi[ok])
        if cam is not None:
            self._carve_only(cam, keep=hit)
        self.L[hit] += self.HIT
        np.clip(self.L, self.LO, self.HI, out=self.L)

    def _carve_only(self, cam, keep=None):
        self.views += 1
        c2w, K, depth_q, Q = cam[:4]
        W = self.centres()
        w2c = np.linalg.inv(c2w)
        p = W @ w2c[:3, :3].T + w2c[:3, 3]
        z = p[:, 2]
        ok = z > 0.05
        zs = np.where(ok, z, 1.0)
        u = np.floor((K[0, 0] * p[:, 0] / zs + K[0, 2]) / Q).astype(int)
        v = np.floor((K[1, 1] * p[:, 1] / zs + K[1, 2]) / Q).astype(int)
        h, w = depth_q.shape
        ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
        idx = np.nonzero(ok)[0]
        d = depth_q[v[idx], u[idx]].astype(np.float32)
        free = idx[(d > 0) & (z[idx] < d - (self.margin + 0.5 * self.s))]
        if keep is not None and len(keep):
            free = np.setdiff1d(free, keep, assume_unique=False)
        self.L[free] += self.FREE
        np.clip(self.L, self.LO, self.HI, out=self.L)

    def absorb(self, other: "SolidMap"):
        """Points of another map (a merged duplicate node) as evidence, without its carving."""
        self.add(other.pts)

    def free_share(self, P):
        """Share of P (a detection's points) lying in voxels this map has confidently seen empty: a different object,
        or this object moved. Points outside the grid count as not free."""
        if self.L is None or len(P) == 0:
            return 0.0
        fi, ok = self._index(P)
        return float(((self.L[fi] < self.THR) & ok).mean())

    def solid(self) -> "Solid | None":
        if self.L is None:
            return None
        occ = (self.L > self.THR).reshape(self.n)
        tol = self.margin + 0.5 * self.s
        pts = np.zeros_like(occ)
        fi, ok = self._index(self.pts)
        pts.ravel()[fi[ok]] = True
        nb = min(int(np.ceil(tol / self.s)) + 1, self.n[2])     # support-surface slab under the object
        near = ndimage.binary_dilation(pts, iterations=1)
        occ[:, :, :nb] &= near[:, :, :nb]
        lab, k = ndimage.label(occ)
        if k > 1:
            occ = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
        return Solid(occ, self.lo.copy(), self.s, self.c.copy(), self.R.copy())


def carve(P, cams, res: int = 48, pad: float = 0.03, margin: float = 0.01, views=None):
    """Batch carving. views: list of (points, cam) per view (as the tracker feeds them); else all points, then every
    view. -> Solid, seconds."""
    t0 = time.perf_counter()
    m = SolidMap(res, pad, margin)
    if views is not None:
        for Pv, cam in views:
            m.add(Pv, cam)
        return m.solid(), time.perf_counter() - t0
    m.add(P)
    for cam in cams:
        m._carve_only(cam)
    return m.solid(), time.perf_counter() - t0


# ------------------------------------------------------------------------------------------------ boxes

def _box_sum(S, a, b):
    """Sum of occ over [a, b) with S the zero-padded 3D cumulative sum."""
    x0, y0, z0 = a; x1, y1, z1 = b
    return (S[x1, y1, z1] - S[x0, y1, z1] - S[x1, y0, z1] - S[x1, y1, z0]
            + S[x0, y0, z1] + S[x0, y1, z0] + S[x1, y0, z0] - S[x0, y0, z0])


def _cumsum(occ):
    S = np.zeros(tuple(np.array(occ.shape) + 1), np.int64)
    S[1:, 1:, 1:] = occ.astype(np.int64).cumsum(0).cumsum(1).cumsum(2)
    return S


def _grow(S, n, seed, min_fill):
    a = np.array(seed); b = a + 1
    while True:
        best, bf = None, min_fill
        for ax in range(3):
            for side in (0, 1):
                a2, b2 = a.copy(), b.copy()
                if side == 0:
                    if a[ax] == 0:
                        continue
                    a2[ax] -= 1; sa, sb = a2.copy(), b2.copy(); sb[ax] = a[ax]
                else:
                    if b[ax] == n[ax]:
                        continue
                    b2[ax] += 1; sa, sb = a2.copy(), b2.copy(); sa[ax] = b[ax]
                f = _box_sum(S, sa, sb) / np.prod(sb - sa)
                if f >= bf:
                    best, bf = (a2, b2), f
        if best is None:
            return a, b
        a, b = best


def box_cover(solid: Solid, kmax: int = 8, min_fill: float = 0.8, min_gain: float = 0.004, n_seeds: int = 16,
              empty_w: float = 2.0):
    """-> list of (centre, R, half) world boxes, seconds."""
    t0 = time.perf_counter()
    occ = ndimage.binary_closing(solid.occ, iterations=1) | solid.occ    # bumpy thin tops -> flat slabs
    n = np.array(occ.shape)
    S = _cumsum(occ)
    total = occ.sum()
    covered = np.zeros_like(occ)
    boxes = []
    for _ in range(kmax):
        unc = occ & ~covered
        if unc.sum() < min_gain * total:
            break
        dt = ndimage.distance_transform_edt(np.pad(unc, 1))[1:-1, 1:-1, 1:-1]
        flat = np.argsort(-dt.ravel())
        seeds, taken = [], np.zeros_like(occ)
        for f in flat:                                     # deepest uncovered voxels, spread apart
            if dt.ravel()[f] <= 0 or len(seeds) >= n_seeds:
                break
            ijk = np.unravel_index(f, occ.shape)
            if taken[ijk]:
                continue
            seeds.append(ijk)
            r = max(int(dt[ijk]), 1)
            sl = tuple(slice(max(0, i - r), i + r + 1) for i in ijk)
            taken[sl] = True
        Su = _cumsum(unc)
        best, bg = None, min_gain * total
        for sd in seeds:
            a, b = _grow(S, n, sd, min_fill)
            vol = np.prod(b - a)
            filled = _box_sum(S, a, b)
            gain = _box_sum(Su, a, b) - empty_w * (vol - filled)
            if gain > bg:
                best, bg = (a, b), gain
        if best is None:
            break
        a, b = best
        covered[a[0]:b[0], a[1]:b[1], a[2]:b[2]] = True
        lo = solid.lo + a * solid.s; hi = solid.lo + b * solid.s
        boxes.append((solid.to_world((lo + hi) / 2), solid.R, (hi - lo) / 2))
    return boxes, time.perf_counter() - t0


def boxes_mesh(boxes):
    if not boxes:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), int)
    V = np.concatenate([c + (CORNERS * h) @ R.T for c, R, h in boxes]).astype(np.float32)
    F = np.concatenate([BOX_FACES + 8 * i for i in range(len(boxes))])
    return V, F


def box_coverage(solid: Solid, boxes):
    """Share of solid voxels inside some box (recall) and of box volume that is solid (precision)."""
    ijk = np.stack(np.nonzero(solid.occ), -1)
    W = solid.to_world(solid.lo + (ijk + 0.5) * solid.s)
    inside = np.zeros(len(W), bool)
    vol = 0.0
    for c, R, h in boxes:
        inside |= (np.abs((W - c) @ R) <= h + 1e-6).all(1)
        vol += np.prod(2 * h)
    return float(inside.mean()), float(min(1.0, len(W) * solid.s ** 3 / max(vol, 1e-9)))


# ------------------------------------------------------------------------------------------------ mesh + QEM

def qem_mesh(solid: Solid, max_v: int = 64, sigma: float = 0.6):
    """Marching cubes on the (lightly smoothed) solid, then quadric decimation until <= max_v vertices.
    -> V (world), F, seconds."""
    import open3d as o3d
    from skimage.measure import marching_cubes
    t0 = time.perf_counter()
    g = np.pad(solid.occ.astype(np.float32), 2)
    g = ndimage.gaussian_filter(g, sigma)
    v, f, _, _ = marching_cubes(g, 0.5)
    L = solid.lo + (v - 2 + 0.5) * solid.s
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(solid.to_world(L)), o3d.utility.Vector3iVector(f))
    target = 2 * max_v
    for _ in range(12):
        d = m.simplify_quadric_decimation(target_number_of_triangles=int(target))
        d.remove_unreferenced_vertices(); d.remove_degenerate_triangles()
        if len(d.vertices) <= max_v:
            break
        target *= 0.85
    return np.asarray(d.vertices, np.float32), np.asarray(d.triangles), time.perf_counter() - t0


# ------------------------------------------------------------------------------------------------ hybrid: parts

HULL_SIZES = (8, 12, 16)


def _obox(Pv, s):
    """Oriented box of voxel centres (full PCA frame) -> 8 corners."""
    c = Pv.mean(0)
    if len(Pv) < 4:
        R = np.eye(3)
    else:
        w, v = np.linalg.eigh(np.cov((Pv - c).T))
        R = v[:, ::-1]
    L = (Pv - c) @ R
    lo, hi = L.min(0) - s / 2, L.max(0) + s / 2
    return c + ((lo + hi) / 2 + CORNERS * (hi - lo) / 2) @ R.T


def _hull(Pv, s, m, rng):
    """Convex shell of voxels with at most m vertices: hull of the voxel corners, then m of its vertices by farthest
    point sampling, hull again (inscribed)."""
    from scipy.spatial import ConvexHull
    try:
        if len(Pv) > 64:                                     # corners of the centres' hull vertices = hull of corners
            Pv = Pv[ConvexHull(Pv, qhull_options="QJ").vertices]
        C = (Pv[:, None] + CORNERS[None] * s / 2).reshape(-1, 3)
        H = C[ConvexHull(C, qhull_options="QJ").vertices]
    except Exception:
        return None
    if len(H) > m:
        idx = [int(np.argmax(np.linalg.norm(H - H.mean(0), axis=1)))]
        d = np.linalg.norm(H - H[idx[0]], axis=1)
        for _ in range(m - 1):
            idx.append(int(np.argmax(d))); d = np.minimum(d, np.linalg.norm(H - H[idx[-1]], axis=1))
        H = H[idx]
    return H


def _inside(V, W):
    from scipy.spatial import ConvexHull
    try:
        eq = ConvexHull(V, qhull_options="QJ").equations
    except Exception:
        return np.zeros(len(W), bool)
    return (W @ eq[:, :3].T + eq[:, 3] <= 1e-6).all(1)


def _score(V, part, solid_flat, W, s):
    """How well a convex shape stands for a part: |inside & part| / (|part| + |inside & empty|) on voxel centres
    (covering other solid parts is not penalised; covering empty space is). Only voxels in the shape's box are tested."""
    lo, hi = V.min(0) - 1e-6, V.max(0) + 1e-6
    box = np.nonzero((W >= lo).all(1) & (W <= hi).all(1))[0]
    ins = _inside(V, W[box])
    hit = box[ins]
    return float(part[hit].sum() / max(part.sum() + (~solid_flat[hit]).sum(), 1))


def _ubox(Pv, s, R):
    """Box in the object's upright frame R."""
    L = Pv @ R
    lo, hi = L.min(0) - s / 2, L.max(0) + s / 2
    return ((lo + hi) / 2 + CORNERS * (hi - lo) / 2) @ R.T


def _best_shape(Pv, part, solid_flat, W, s, rng, sizes=(8,), R=None):
    """-> (score, vertices, kind) best of upright box, tilted (PCA) box and convex shells with the given sizes."""
    out = [(_score(V := _obox(Pv, s), part, solid_flat, W, s), V, "tilted box")]
    if R is not None:
        out.append((_score(V := _ubox(Pv, s, R), part, solid_flat, W, s), V, "box"))
    for m in sizes:
        H = _hull(Pv, s, m, rng)
        if H is not None and len(H) >= 4:
            out.append((_score(H, part, solid_flat, W, s), H, f"hull{len(H)}"))
    return max(out, key=lambda x: x[0])


def fit_hybrid(solid: Solid, budget: int = 64, min_part: float = 0.004, merge_tol: float = 0.03,
               merge_min: float = 0.6, split_below: float = 0.55, max_parts: int = 32):
    """Parts -> one convex piece each (oriented box or convex shell), at most `budget` vertices in all.
    1. parts: upright boxes greedily covering the solid (box_cover) + connected pieces the boxes left out (thin poles,
       arms); every solid voxel goes to the nearest part.
    2. merge neighbouring parts while one shape for both is about as good (a staircase of upright boxes on a tilted
       laptop screen becomes one tilted box).
    3. budget: every part gets its best 8-vertex shape (largest parts first, at most budget / 8 parts); leftover
       vertices upgrade parts to 12 / 16-vertex shells where that gains most.
    -> list of (V, kind), stats dict, seconds."""
    from scipy.spatial import ConvexHull
    t0 = time.perf_counter()
    rng = np.random.default_rng(0)
    occ = solid.occ
    n = np.array(occ.shape)
    ijk_all = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    W = solid.to_world(solid.lo + (ijk_all + 0.5) * solid.s)
    flat = occ.ravel()
    total = flat.sum()
    if total < 8:
        return [], {}, time.perf_counter() - t0
    boxes, _ = box_cover(solid, kmax=max(1, budget // 8))
    lab = np.full(occ.shape, -1, int)
    for k, (c, R, h) in enumerate(boxes):
        L = (W - c) @ R
        m = ((np.abs(L) <= h + 1e-6).all(1) & flat).reshape(occ.shape) & (lab < 0)
        lab[m] = k
    rest = occ & (lab < 0)
    cl, kc = ndimage.label(rest, structure=np.ones((3, 3, 3)))
    nxt = len(boxes)
    for j in range(1, kc + 1):
        mj = cl == j
        if mj.sum() >= max(8, min_part * total):
            lab[mj] = nxt; nxt += 1
    parts = {k: (lab.ravel() == k) for k in range(nxt) if (lab.ravel() == k).any()}
    R = solid.R
    best = {k: _best_shape(W[p], p, flat, W, solid.s, rng, R=R) for k, p in parts.items()}
    # split parts no single convex shape fits (an L of arm + back rail) along their main axis, recursively
    min_vox = max(8, int(min_part * total))
    queue = [k for k in parts if best[k][0] < split_below]
    while queue and len(parts) < max_parts:
        k = queue.pop()
        idx = np.nonzero(parts[k])[0]
        if len(idx) < 2 * min_vox:
            continue
        X = W[idx] - W[idx].mean(0)
        ax = np.linalg.eigh(np.cov(X.T))[1][:, -1]
        t = X @ ax
        lab2 = t > np.median(t)
        for _ in range(5):                                   # 2-means
            c0, c1 = X[~lab2].mean(0), X[lab2].mean(0)
            new = np.linalg.norm(X - c1, axis=1) < np.linalg.norm(X - c0, axis=1)
            if (new == lab2).all() or new.all() or (~new).all():
                break
            lab2 = new
        pieces2 = []
        for side in (False, True):
            m = np.zeros_like(flat); m[idx[lab2 == side]] = True
            if m.sum() >= min_vox:
                pieces2.append(m)
        if len(pieces2) < 2:
            continue
        sc2 = [_best_shape(W[m], m, flat, W, solid.s, rng, R=R) for m in pieces2]
        n2 = [m.sum() for m in pieces2]
        if sum(sc[0] * n for sc, n in zip(sc2, n2)) / sum(n2) <= best[k][0]:
            continue
        del parts[k], best[k]
        for m, sc in zip(pieces2, sc2):
            kk = nxt; nxt += 1
            parts[kk], best[kk] = m, sc
            if sc[0] < split_below:
                queue.append(kk)
    # 2. merge neighbours
    pair = {}                                                  # (a, b) -> (gain, union, shape); dropped when a or b changes
    dil = {k: ndimage.binary_dilation(p.reshape(occ.shape)).ravel() for k, p in parts.items()}
    while len(parts) > 1:
        ks = list(parts)
        for i, a in enumerate(ks):
            for b in ks[i + 1:]:
                if (a, b) in pair or not (dil[a] & parts[b]).any():
                    continue
                u = parts[a] | parts[b]
                sc = _best_shape(W[u], u, flat, W, solid.s, rng, R=R)
                na, nb = parts[a].sum(), parts[b].sum()
                before = (best[a][0] * na + best[b][0] * nb) / (na + nb)
                pair[(a, b)] = (sc[0] - before, u, sc)
        cand = [(g, a, b) for (a, b), (g, _, sc) in pair.items() if g >= -merge_tol and sc[0] >= merge_min]
        if not cand:
            break
        _, a, b = max(cand)
        _, u, sc = pair[(a, b)]
        parts[a] = u; best[a] = sc; dil[a] = dil[a] | dil[b]
        del parts[b], best[b], dil[b]
        pair = {k: v for k, v in pair.items() if a not in k and b not in k}
    # 3. budget
    order = sorted(parts, key=lambda k: -best[k][0] * parts[k].sum())[: max(1, budget // 8)]   # most volume explained
    chosen = {k: best[k] for k in order}
    used = sum(len(chosen[k][1]) for k in order)
    while True:
        ups = []
        for k in order:
            cur = chosen[k]
            for m in HULL_SIZES:
                if m <= len(cur[1]) or used - len(cur[1]) + m > budget:
                    continue
                H = _hull(W[parts[k]], solid.s, m, rng)
                if H is None or len(H) <= len(cur[1]):
                    continue
                sc = _score(H, parts[k], flat, W, solid.s)
                gain = (sc - cur[0]) * parts[k].sum() / (len(H) - len(cur[1]))
                if gain > 0:
                    ups.append((gain, k, (sc, H, f"hull{len(H)}")))
        if not ups:
            break
        g, k, new = max(ups, key=lambda x: x[0])
        used += len(new[1]) - len(chosen[k][1]); chosen[k] = new
    pieces = [(chosen[k][1].astype(np.float32), chosen[k][2]) for k in order]
    covered = np.zeros(len(W), bool); inside = np.zeros(len(W), bool)
    for V, _ in pieces:
        ins = _inside(V, W); inside |= ins
    stats = dict(parts=len(pieces), vertices=int(sum(len(V) for V, _ in pieces)),
                 kinds=[kd for _, kd in pieces],
                 recall=round(float((inside & flat).sum() / total), 3),
                 precision=round(float((inside & flat).sum() / max(inside.sum(), 1)), 3))
    return pieces, stats, time.perf_counter() - t0


def pieces_mesh(pieces):
    from scipy.spatial import ConvexHull
    Vs, Fs, off = [], [], 0
    for V, _ in pieces:
        try:
            F = ConvexHull(V, qhull_options="QJ").simplices
        except Exception:
            continue
        Vs.append(V); Fs.append(F + off); off += len(V)
    if not Vs:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), int)
    return np.concatenate(Vs), np.concatenate(Fs)


# ------------------------------------------------------------------------------------------------ accuracy

def chamfer_cm(V, F, P, n=4000, rng=None):
    """Surface accuracy against the fused points: mean distance points -> mesh surface and mesh surface -> points
    (sampled), in cm."""
    from scipy.spatial import cKDTree
    rng = rng or np.random.default_rng(0)
    if len(F) == 0:
        return float("nan"), float("nan")
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
    t = rng.choice(len(F), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    sq = np.sqrt(r1)
    S = (1 - sq)[:, None] * A[t] + (sq * (1 - r2))[:, None] * B[t] + (sq * r2)[:, None] * C[t]
    d_pm = cKDTree(S).query(P)[0]
    d_mp = cKDTree(P).query(S)[0]
    return 100 * float(np.mean(d_pm)), 100 * float(np.mean(d_mp))
