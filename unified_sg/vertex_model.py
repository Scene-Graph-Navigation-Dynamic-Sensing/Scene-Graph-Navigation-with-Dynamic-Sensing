"""Fixed-size vertex model of an object: K vertices in world coordinates, refined over frames.

Memory per object is always K x 3 positions + K confidence counts; nothing grows. Every matched view brings a temporary
point cloud P (the detection's mask pixels lifted with depth, 256 farthest-point samples); it is used for the update
and dropped.

  init     first sighting: K well-spread points of P
  refine   vertices this view can judge (inside the detection's mask, not hidden behind a nearer surface) move toward
           the nearest observed point by a running average (weight 1 / (count + 1), count capped so slow change is
           still followed)
  cover    if part of P lies far from every vertex (a side seen for the first time), merge the two closest vertices
           and put the freed one there; at most a few swaps per view, only when it spreads the vertices out
  align    best turn about the vertical axis + shift that puts the model on a (partial) view: used when an object has
           moved, and for re-identifying dormant objects
  fit      one-direction distance: mean over the view's points of the distance to the nearest vertex, divided by the
           model's vertex spacing (so it means the same for a cup and a sofa). A partial view of the right object fits;
           points of the model's unseen sides are not penalised.
"""
from __future__ import annotations

import numpy as np

CAP = 20                 # confidence count cap
YAWS = 12                # turns tried by align (30 degrees apart)
SWAPS = 4                # cover: vertex moves per view
SWAP_MARGIN = 1.5        # cover: new surface must be this much farther than the closest vertex pair


def init(P: np.ndarray, k: int):
    """P is farthest-point ordered (cache), so its first k points are a well-spread set."""
    if len(P) >= k:
        V = P[:k].copy()
    else:
        V = P[np.arange(k) % len(P)].copy()
    return V.astype(np.float32), np.ones(k, np.float32)


def spacing(V: np.ndarray) -> float:
    d = np.linalg.norm(V[:, None] - V[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    m = d.min(1)
    m = m[np.isfinite(m) & (m > 1e-6)]
    return float(max(m.mean(), 0.005)) if len(m) else 0.005


def project_points(P, c2w, K, depth_q, Q, shape, tol_m=0.10, tol_rel=0.05):
    """-> ui, vi (1/Q pixel ints), inimg, vis (in image and not behind the observed surface)."""
    h, w = shape
    w2c = np.linalg.inv(c2w)
    p = P @ w2c[:3, :3].T + w2c[:3, 3]
    z = p[:, 2]
    front = z > 0.05
    zs = np.where(front, z, 1.0)
    ui = np.floor((K[0, 0] * p[:, 0] / zs + K[0, 2]) / Q).astype(int)
    vi = np.floor((K[1, 1] * p[:, 1] / zs + K[1, 2]) / Q).astype(int)
    inimg = front & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    vis = inimg.copy()
    if inimg.any():
        d = depth_q[vi[inimg], ui[inimg]].astype(np.float32)
        zz = z[inimg]
        occ = (d > 0) & (zz > d + np.maximum(tol_m, tol_rel * zz))
        vis[np.nonzero(inimg)[0][occ]] = False
    return ui, vi, inimg, vis


def refine(V, c, P, idx, r):
    if len(idx) == 0:
        return 0
    d = np.linalg.norm(V[idx][:, None] - P[None], axis=-1)
    j, dm = d.argmin(1), d.min(1)
    ok = dm < r
    i = idx[ok]
    w = (1.0 / (c[i] + 1))[:, None]
    V[i] += w * (P[j[ok]] - V[i])
    c[i] = np.minimum(c[i] + 1, CAP)
    return int(ok.sum())


def dense_points(P):
    """Points of P that are not isolated (4th-nearest-neighbour distance < 2 x the median): candidates for cover."""
    dP = np.linalg.norm(P[:, None] - P[None], axis=-1)
    np.fill_diagonal(dP, np.inf)
    kk = min(3, len(P) - 2)
    k4 = np.partition(dP, kk, 1)[:, kk]
    return k4 < 2 * np.median(k4)


def cover(V, c, P, swaps=SWAPS, ok=None):
    """Move vertices onto surface far from all of them; ignores isolated points (depth noise at mask edges).
    ok: precomputed dense_points(P) (gpu_ops.dense_points_batch does a whole frame at once)."""
    cand = P[dense_points(P) if ok is None else ok]
    n = 0
    if len(cand) == 0:
        return 0
    for _ in range(swaps):
        dc = np.linalg.norm(cand[:, None] - V[None], axis=-1).min(1)
        j = int(dc.argmax())
        DV = np.linalg.norm(V[:, None] - V[None], axis=-1)
        np.fill_diagonal(DV, np.inf)
        a, b = np.unravel_index(int(DV.argmin()), DV.shape)
        if dc[j] <= SWAP_MARGIN * DV[a, b]:
            break
        wa, wb = c[a], c[b]
        V[a] = (wa * V[a] + wb * V[b]) / (wa + wb)
        c[a] = min(wa + wb, CAP)
        V[b], c[b] = cand[j], 1.0
        n += 1
    return n


def fit(P: np.ndarray, V: np.ndarray, sp: float) -> float:
    return float(np.linalg.norm(P[:, None] - V[None], axis=-1).min(1).mean() / sp)


def _rotz(a):
    ca, sa = np.cos(a), np.sin(a)
    return np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]], np.float32)


ROTS = np.stack([_rotz(a) for a in np.linspace(0, 2 * np.pi, YAWS, endpoint=False)])   # [Y, 3, 3]


def align(P: np.ndarray, V: np.ndarray, sp: float, iters: int = 3):
    """Best yaw + shift putting model V onto points P (all yaws at once). -> relative fit, transform(fn)."""
    cV, cP = V.mean(0), P.mean(0)
    W = np.einsum("yab,kb->yka", ROTS, V - cV) + cP                  # [Y, K, 3]
    t = np.zeros((len(ROTS), 1, 3), np.float32)
    ar = np.arange(len(P))
    for _ in range(iters):
        d = P[None, :, None] - (W + t)[:, None]                        # [Y, n, K, 3]
        j = np.linalg.norm(d, axis=-1).argmin(2)                       # [Y, n]
        t = t + d[np.arange(len(ROTS))[:, None], ar[None], j].mean(1, keepdims=True)
    cost = np.linalg.norm(P[None, :, None] - (W + t)[:, None], axis=-1).min(2).mean(1) / sp
    y = int(cost.argmin())
    R, shift = ROTS[y], cP + t[y, 0]
    return float(cost[y]), (lambda X: (X - cV) @ R.T + shift)


ADAPTIVE = ((0.25, 16), (1.0, 32), (np.inf, 64))     # (max extent diagonal in m, K): adaptive vertex count by size


def k_for(extent) -> int:
    d = float(np.linalg.norm(extent))
    return next(k for lim, k in ADAPTIVE if d < lim)


def grow(V, c, P, k):
    """Add vertices up to k: each new one is the view point farthest from all current vertices (FPS continued)."""
    if len(V) >= k or len(P) == 0:
        return V, c
    V = list(V); c = list(c)
    d = np.linalg.norm(P[:, None] - np.array(V)[None], axis=-1).min(1)
    while len(V) < k:
        j = int(d.argmax())
        V.append(P[j].copy()); c.append(1.0)
        d = np.minimum(d, np.linalg.norm(P - P[j], axis=1))
    return np.array(V, np.float32), np.array(c, np.float32)


def pad_stack(Vs):
    """Stack vertex models of different K (16/32/64) by repeating each one's vertices cyclically up to the largest K:
    nearest-vertex distances are unchanged, and so is the mean when K divides the largest (true for these sizes)."""
    k = max(len(V) for V in Vs)
    return np.stack([V if len(V) == k else V[np.arange(k) % len(V)] for V in Vs])



# ---------------------------------------------------------------------------- v2: shape-preserving update
REG_MAX = 0.10            # m: largest shift a view may be registered by
REG_RADIUS = 2.0          # x spacing: correspondences used for registration


def register(P, V, sp):
    """Shift that puts view points P on the model V (robust median of nearest-vertex offsets within REG_RADIUS x sp,
    capped at REG_MAX): removes per-frame depth / pose jitter before the view updates the model."""
    d = np.linalg.norm(P[:, None] - V[None], axis=-1)
    j, dm = d.argmin(1), d.min(1)
    ok = dm < REG_RADIUS * sp
    if ok.sum() < 10:
        return np.zeros(3, np.float32)
    t = np.median(V[j[ok]] - P[ok], 0)
    n = np.linalg.norm(t)
    return (t * min(1.0, REG_MAX / n) if n > 0 else t).astype(np.float32)


def refine_v2(V, c, P, idx, r):
    """Each judged vertex moves toward the MEAN of the view points within r of it (a local surface estimate, never a
    single far point), by a running average."""
    if len(idx) == 0:
        return 0
    d = np.linalg.norm(V[idx][:, None] - P[None], axis=-1)            # [n, |P|]
    near = d < r
    cnt = near.sum(1)
    ok = cnt >= 2
    i = idx[ok]
    tgt = (near[ok][..., None] * P[None]).sum(1) / cnt[ok][:, None]
    w = (1.0 / (c[i] + 1))[:, None]
    V[i] += w * (tgt - V[i])
    c[i] = np.minimum(c[i] + 1, CAP)
    return int(ok.sum())


def cover_v2(V, c, P, swaps=SWAPS, ok=None):
    """Put vertices on newly seen surface without averaging: of the closest vertex pair, the less confident one is
    moved onto the view point farthest from all vertices (both stay on the surface)."""
    cand = P[dense_points(P) if ok is None else ok]
    n = 0
    if len(cand) == 0:
        return 0
    for _ in range(swaps):
        dc = np.linalg.norm(cand[:, None] - V[None], axis=-1).min(1)
        j = int(dc.argmax())
        DV = np.linalg.norm(V[:, None] - V[None], axis=-1)
        np.fill_diagonal(DV, np.inf)
        a, b = np.unravel_index(int(DV.argmin()), DV.shape)
        if dc[j] <= SWAP_MARGIN * DV[a, b]:
            break
        drop = a if c[a] < c[b] else b
        V[drop], c[drop] = cand[j], 1.0
        n += 1
    return n


def clean_points(P, ok=None):
    """View points without isolated ones (depth noise at mask edges): dense_points."""
    m = dense_points(P) if ok is None else ok
    return P[m] if m.sum() >= 10 else P
