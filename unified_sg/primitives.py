"""Compact closed shapes for an object's points, each a 32-vertex mesh with fixed faces.

superquadric (tapered): inside-outside F(x) = ((x/a1)^(2/e2) + (y/a2)^(2/e2))^(e2/e1) + (z/a3)^(2/e1), after the inverse
   taper x = X / (kx z / a3 + 1), y = Y / (ky z / a3 + 1). e1, e2 -> 0.1: box, 1: ellipsoid / cylinder, kx, ky: a frustum
   (a bag: wide bottom, narrower flat top). Fitted by least squares on sqrt(a1 a2 a3) (F^e1 - 1) (Solina & Bajcsy),
   warm-started from the previous fit; pose = rotation vector + centre. Mesh: 6 rings x 5 + 2 poles = 32 vertices.
boxes: the points split into k <= 4 parts (k-means, then points reassigned to the nearest box surface), each part an
   oriented box (PCA axes, 3-97 % extents): 8 corners each, k chosen as the smallest whose surface error is within 15 % of
   the best. 4 boxes = 32 vertices.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# ------------------------------------------------------------------------------------------------ point buffer


def thin(P, voxel=0.01, cap=3000, rng=None):
    """One point per voxel (the first), at most cap points: a bounded buffer of the object's surface."""
    if len(P) == 0:
        return P
    k = np.floor(P / voxel).astype(np.int64)
    _, idx = np.unique(k, axis=0, return_index=True)
    P = P[np.sort(idx)]
    if len(P) > cap:
        P = P[(rng or np.random.default_rng(0)).choice(len(P), cap, replace=False)]
    return P


def pca_frame(P, upright=True):
    """Centre, rotation (columns = axes) of P. upright: z stays world-up, x/y from PCA in the ground plane."""
    c = np.median(P, 0)
    X = P - c
    if upright:
        w, v = np.linalg.eigh(np.cov(X[:, :2].T))
        a = v[:, np.argmax(w)]
        R = np.array([[a[0], -a[1], 0], [a[1], a[0], 0], [0, 0, 1.0]])
    else:
        w, v = np.linalg.eigh(np.cov(X.T))
        R = v[:, ::-1]
        if np.linalg.det(R) < 0:
            R[:, 2] *= -1
    return c, R


# ------------------------------------------------------------------------------------------------ superquadric

SQ_LO = np.array([0.01, 0.01, 0.01, 0.1, 0.1, -0.9, -0.9, -np.pi, -np.pi, -np.pi, -np.inf, -np.inf, -np.inf])
SQ_HI = np.array([3.0, 3.0, 3.0, 1.9, 1.9, 0.9, 0.9, np.pi, np.pi, np.pi, np.inf, np.inf, np.inf])


def _sq_local(p, P):
    a1, a2, a3, e1, e2, kx, ky = p[:7]
    R = Rotation.from_rotvec(p[7:10]).as_matrix()
    X = (P - p[10:13]) @ R                                      # world -> local
    fz = X[:, 2] / a3
    x = X[:, 0] / (kx * fz + 1)
    y = X[:, 1] / (ky * fz + 1)
    return x, y, X[:, 2], (a1, a2, a3, e1, e2)


def sq_residual(p, P):
    x, y, z, (a1, a2, a3, e1, e2) = _sq_local(p, P)
    f = ((np.abs(x / a1) + 1e-9) ** (2 / e2) + (np.abs(y / a2) + 1e-9) ** (2 / e2)) ** (e2 / e1) \
        + (np.abs(z / a3) + 1e-9) ** (2 / e1)
    return np.sqrt(a1 * a2 * a3) * (f ** e1 - 1)


def fit_superquadric(P, init=None, max_nfev=40, n_fit=500, rng=None):
    """-> params [13], seconds. Constrained: half-sizes within [0.5, 1.15] x the points' half-extent along their own
    axes (one-sided views cannot inflate the shape), taper |k| <= 0.5, roundness e in [0.2, 1]; fitted on <= n_fit
    points, warm-started from init when given."""
    t0 = time.perf_counter()
    rng = rng or np.random.default_rng(0)
    if len(P) > n_fit:
        P = P[rng.choice(len(P), n_fit, replace=False)]
    c, R = pca_frame(P)
    L = (P - c) @ R
    ext = np.maximum((np.percentile(L, 97, 0) - np.percentile(L, 3, 0)) / 2, 0.01)
    lo = SQ_LO.copy(); hi = SQ_HI.copy()
    lo[:3], hi[:3] = 0.5 * ext, 1.15 * ext
    lo[3:5], hi[3:5] = 0.2, 1.0
    lo[5:7], hi[5:7] = -0.5, 0.5
    if init is None or not np.all((init[:3] > lo[:3]) & (init[:3] < hi[:3])):
        init = np.concatenate([ext, [0.4, 0.4, 0.0, 0.0], Rotation.from_matrix(R).as_rotvec(), c])
    init = np.clip(init, lo + 1e-6, hi - 1e-6)
    r = least_squares(sq_residual, init, args=(P,), bounds=(lo, hi), method="trf", max_nfev=max_nfev,
                      loss="soft_l1", f_scale=0.05, x_scale="jac")
    return r.x, time.perf_counter() - t0


def _sgnpow(v, e):
    return np.sign(v) * np.abs(v) ** e


RINGS, PER_RING = 6, 5


def sq_mesh(p):
    """32 vertices (2 poles + 6 rings x 5) on the fitted surface, triangles fixed by the ring layout."""
    a1, a2, a3, e1, e2, kx, ky = p[:7]
    R = Rotation.from_rotvec(p[7:10]).as_matrix()
    etas = np.linspace(-np.pi / 2, np.pi / 2, RINGS + 2)[1:-1]
    oms = np.linspace(-np.pi, np.pi, PER_RING, endpoint=False) + np.pi / PER_RING
    V = [[0, 0, -a3]]
    for eta in etas:
        for om in oms:
            x = a1 * _sgnpow(np.cos(eta), e1) * _sgnpow(np.cos(om), e2)
            y = a2 * _sgnpow(np.cos(eta), e1) * _sgnpow(np.sin(om), e2)
            z = a3 * _sgnpow(np.sin(eta), e1)
            V.append([x, y, z])
    V.append([0, 0, a3])
    V = np.array(V)
    fz = V[:, 2] / a3
    V[:, 0] *= kx * fz + 1
    V[:, 1] *= ky * fz + 1
    V = V @ R.T + p[10:13]
    F = []
    ring = lambda i, j: 1 + i * PER_RING + (j % PER_RING)
    for j in range(PER_RING):
        F.append([0, ring(0, j + 1), ring(0, j)])
        F.append([len(V) - 1, ring(RINGS - 1, j), ring(RINGS - 1, j + 1)])
    for i in range(RINGS - 1):
        for j in range(PER_RING):
            F += [[ring(i, j), ring(i, j + 1), ring(i + 1, j + 1)], [ring(i, j), ring(i + 1, j + 1), ring(i + 1, j)]]
    return V.astype(np.float32), np.array(F)


# ------------------------------------------------------------------------------------------------ boxes

BOX_FACES = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
CORNERS = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], np.float64)


def obb(P):
    """Oriented box: upright (yaw from PCA in the ground plane), unless the part is a tilted slab (smallest PCA axis
    far from vertical and horizontal, e.g. a laptop screen), which gets its full PCA frame."""
    c, R = pca_frame(P, upright=True)
    c3, R3 = pca_frame(P, upright=False)
    thin_axis = R3[:, 2]
    tilt = np.degrees(np.arccos(min(1.0, abs(thin_axis[2]))))
    L3 = (P - c3) @ R3
    e3 = np.percentile(L3, 97, 0) - np.percentile(L3, 3, 0)
    if 20 < tilt < 70 and e3[2] < 0.35 * e3[1]:
        c, R = c3, R3
    L = (P - c) @ R
    lo, hi = np.percentile(L, 3, 0), np.percentile(L, 97, 0)
    half = np.maximum((hi - lo) / 2, 0.004)
    centre = c + R @ ((hi + lo) / 2)
    return centre, R, half


def box_surface_dist(P, box):
    c, R, h = box
    L = np.abs((P - c) @ R)
    out = np.maximum(L - h, 0)
    outside = np.linalg.norm(out, axis=1)
    inside = np.min(h - L, axis=1)
    return np.where((L <= h).all(1), inside, outside)


def fit_boxes(P, kmax=4, iters=6, rng=None, n_fit=800, penalty=0.35):
    """-> list of (centre, R, half), seconds. k chosen by surface error x (1 + penalty x (k - 1)): an extra box must
    cut the error by more than the penalty."""
    t0 = time.perf_counter()
    rng = rng or np.random.default_rng(0)
    if len(P) > n_fit:
        P = P[rng.choice(len(P), n_fit, replace=False)]
    best = {}
    for k in range(1, kmax + 1):
        if len(P) < 30 * k:
            break
        cen = P[rng.choice(len(P), k, replace=False)]
        for _ in range(10):                                         # k-means on positions
            lab = np.linalg.norm(P[:, None] - cen[None], axis=-1).argmin(1)
            cen = np.array([P[lab == j].mean(0) if (lab == j).any() else cen[j] for j in range(k)])
        for _ in range(iters):                                      # boxes <-> nearest box surface
            boxes = [obb(P[lab == j]) for j in range(k) if (lab == j).sum() >= 8]
            if not boxes:
                break
            D = np.stack([box_surface_dist(P, b) for b in boxes], 1)
            lab = D.argmin(1)
        err = float(np.mean(np.min(D, 1)))
        best[k] = (err, boxes)
    k = min(best, key=lambda k: best[k][0] * (1 + penalty * (k - 1)))
    return best[k][1], time.perf_counter() - t0


def boxes_mesh(boxes):
    """8 corners per box (k boxes -> 8k vertices, 32 for 4), 12 triangles each."""
    if not boxes:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), int)
    V = np.concatenate([c + (CORNERS * h) @ R.T for c, R, h in boxes]).astype(np.float32)
    F = np.concatenate([BOX_FACES + 8 * i for i in range(len(boxes))])
    return V, F


# ------------------------------------------------------------------------------------------------ parts by surface
from scipy.spatial import cKDTree


def normals(P, k=12):
    """Per-point normal (smallest PCA axis of its k neighbours) and curvature (smallest / sum of eigenvalues)."""
    tree = cKDTree(P)
    _, nb = tree.query(P, k=min(k, len(P)))
    X = P[nb] - P[nb].mean(1, keepdims=True)
    C = np.einsum("nki,nkj->nij", X, X)
    w, v = np.linalg.eigh(C)
    return v[:, :, 0], w[:, 0] / np.maximum(w.sum(1), 1e-12), tree


def segment_parts(P, max_parts=4, angle=20.0, radius=0.025, min_share=0.02, edge_pct=80, min_points=20):
    """Region growing on normals: neighbouring points (within radius) join one part while their normals agree within
    angle (unoriented). Edge points (curvature above the edge_pct percentile: hinges, creases, where normals mix two
    surfaces) may join a part but do not grow it, so two planes meeting at an edge stay separate. Parts under
    min_share of the points are merged into the nearest kept part; the largest max_parts are kept. -> labels [N]."""
    n, curv, tree = normals(P)
    edge = curv > np.percentile(curv, edge_pct)
    cos_t = np.cos(np.radians(angle))
    nbrs = tree.query_ball_point(P, r=radius)
    lab = np.full(len(P), -1)
    cur = 0
    for s in np.argsort(curv):
        if lab[s] >= 0 or edge[s]:
            continue
        lab[s] = cur
        stack = [s]
        while stack:
            i = stack.pop()
            for j in nbrs[i]:
                if lab[j] < 0 and abs(float(n[i] @ n[j])) >= cos_t:
                    lab[j] = cur
                    if not edge[j]:
                        stack.append(j)
        cur += 1
    if (lab < 0).any():                       # edge points never reached: nearest labelled point
        un = lab < 0
        if (~un).any():
            _, j = cKDTree(P[~un]).query(P[un]); lab[un] = lab[~un][j]
        else:
            lab[:] = 0
    sizes = np.bincount(lab)
    keep = [p for p in np.argsort(-sizes) if sizes[p] >= max(min_share * len(P), min_points)][:max_parts]
    if not keep:
        return np.zeros(len(P), int)
    kept = np.isin(lab, keep)
    t2 = cKDTree(P[kept])
    _, j = t2.query(P[~kept])
    lab[~kept] = lab[kept][j]
    remap = {p: i for i, p in enumerate(keep)}
    return np.array([remap[l] for l in lab])


def fit_parts(P, rng=None):
    """-> (boxes per part, superquadric params per part), seconds."""
    t0 = time.perf_counter()
    lab = segment_parts(P)
    boxes, sqs = [], []
    for k in range(lab.max() + 1):
        Q = P[lab == k]
        if len(Q) < 15:
            continue
        boxes.append(obb(Q))
        sqs.append(fit_superquadric(Q, rng=rng, max_nfev=25, n_fit=300)[0])
    return boxes, sqs, lab, time.perf_counter() - t0


def sq_mesh8(p):
    """A part's superquadric as 8 vertices (2 rings of 4, at +-45 degrees latitude) and 12 triangles (a deformed box)."""
    a1, a2, a3, e1, e2, kx, ky = p[:7]
    R = Rotation.from_rotvec(p[7:10]).as_matrix()
    V = []
    for eta in (-np.pi / 4, np.pi / 4):
        for om in (-3 * np.pi / 4, -np.pi / 4, np.pi / 4, 3 * np.pi / 4):
            V.append([a1 * _sgnpow(np.cos(eta), e1) * _sgnpow(np.cos(om), e2),
                      a2 * _sgnpow(np.cos(eta), e1) * _sgnpow(np.sin(om), e2), a3 * _sgnpow(np.sin(eta), e1)])
    V = np.array(V)
    # push the rings out to the full height so the part is closed like a box
    V[:, 2] = np.sign(V[:, 2]) * a3
    fz = V[:, 2] / a3
    V[:, 0] *= kx * fz + 1
    V[:, 1] *= ky * fz + 1
    V = V @ R.T + p[10:13]
    F = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
                  [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]])
    return V.astype(np.float32), F


def parts_mesh(sqs):
    if not sqs:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), int)
    ms = [sq_mesh8(p) for p in sqs]
    V = np.concatenate([m[0] for m in ms])
    F = np.concatenate([m[1] + 8 * i for i, m in enumerate(ms)])
    return V, F
