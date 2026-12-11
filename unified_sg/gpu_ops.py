"""Batched versions of the per-pair / per-object geometry that dominated the tracker's time (profile: vertex-model
alignment ~60 %, shape fit, farthest-point sampling in the cache/live front end). Same maths as vertex_model.py /
geometry.py, done for all pairs or objects of a frame in one call with torch.

Device: UNIFIED_SG_DEVICE (default "cpu"; set "cuda" for live runs). On "cpu" the original NumPy code runs (torch on
the CPU was slower); CPU is the default because training and sweeps run many tracker processes at once, and each CUDA
context costs ~300 MB of GPU memory. GPU results match NumPy to ~1e-6 (float32).
"""
from __future__ import annotations

import os

import numpy as np
import torch

from unified_sg import vertex_model as vm

DEVICE = torch.device(os.environ.get("UNIFIED_SG_DEVICE", "cpu"))
_ROTS = {}


def _rots():
    if DEVICE not in _ROTS:
        _ROTS[DEVICE] = torch.from_numpy(vm.ROTS).to(DEVICE)
    return _ROTS[DEVICE]


def _t(a):
    return torch.as_tensor(np.asarray(a, np.float32), device=DEVICE)


@torch.no_grad()
def fit_matrix(P: np.ndarray, V: np.ndarray, sp: np.ndarray) -> np.ndarray:
    """P [Nd, n, 3] view points, V [Nm, K, 3] node vertices, sp [Nm] -> relative fit [Nd, Nm] (vertex_model.fit)."""
    if DEVICE.type == "cpu":
        return np.stack([np.linalg.norm(P[:, :, None] - v[None, None], axis=-1).min(2).mean(1) / s
                         for v, s in zip(V, sp)], 1)
    Nd, n, _ = P.shape
    Nm, K, _ = V.shape
    Pt, out = _t(P).reshape(Nd * n, 3), []
    step = max(1, int(CHUNK_FLOATS // max(Nd * n * K, 1)))           # node chunks: bounded GPU memory (vox512)
    for a in range(0, Nm, step):
        Vc = _t(V[a:a + step]); m = len(Vc)
        d = torch.cdist(Pt, Vc.reshape(m * K, 3)).reshape(Nd, n, m, K)
        out.append((d.min(-1).values.mean(1) / _t(sp[a:a + step])[None]).cpu().numpy())
    return np.concatenate(out, 1)


@torch.no_grad()
def dense_points_batch(P: np.ndarray) -> np.ndarray:
    """vertex_model.dense_points for all detections of a frame: P [Nd, n, 3] -> bool [Nd, n]."""
    if DEVICE.type == "cpu":
        return np.stack([vm.dense_points(p) for p in P])
    X = _t(P)
    d = torch.cdist(X, X)
    d.diagonal(dim1=1, dim2=2).fill_(float("inf"))
    kk = min(3, X.shape[1] - 2)
    k4 = d.kthvalue(kk + 1, dim=2).values                                  # [Nd, n]
    return (k4 < 2 * k4.quantile(0.5, dim=1, keepdim=True)).cpu().numpy()          # = np.median


CHUNK_FLOATS = 2.5e7      # largest intermediate per GPU call (floats, ~100 MB): voxel models of 512 cells are big


def align_batch(P: np.ndarray, V: np.ndarray, sp: np.ndarray, iters: int = 3):
    """Chunked over pairs (see _align_batch)."""
    if DEVICE.type == "cpu" or len(P) == 0:
        return _align_batch(P, V, sp, iters)
    step = max(1, int(CHUNK_FLOATS // (len(_rots()) * P.shape[1] * V.shape[1] * 3)))
    if len(P) <= step:
        return _align_batch(P, V, sp, iters)
    parts = [_align_batch(P[a:a + step], V[a:a + step], sp[a:a + step], iters) for a in range(0, len(P), step)]
    tf = None if parts[0][1] is None else tuple(np.concatenate([p[1][k] for p in parts]) for k in range(3))
    return np.concatenate([p[0] for p in parts]), tf


@torch.no_grad()
def _align_batch(P: np.ndarray, V: np.ndarray, sp: np.ndarray, iters: int = 3):
    """vertex_model.align for B pairs at once: P [B, n, 3], V [B, K, 3], sp [B] -> cost [B] (relative fit after the
    best turn about the vertical + shift), and the transforms as (R [B, 3, 3], cV [B, 3], shift [B, 3])."""
    if DEVICE.type == "cpu":
        return np.array([vm.align(p, v, s, iters)[0] for p, v, s in zip(P, V, sp)], np.float32), None
    P, V, sp = _t(P), _t(V), _t(sp)
    R = _rots()                                                           # [Y, 3, 3]
    cV, cP = V.mean(1, keepdim=True), P.mean(1, keepdim=True)             # [B, 1, 3]
    W = torch.einsum("yac,bkc->byka", R, V - cV) + cP[:, None]           # [B, Y, K, 3]
    B, Y = W.shape[:2]
    t = torch.zeros(B, Y, 1, 3, device=DEVICE)
    for _ in range(iters):
        D = P[:, None, :, None] - (W + t)[:, :, None]                     # [B, Y, n, K, 3]
        j = D.norm(dim=-1).argmin(-1)                                     # [B, Y, n]
        sel = torch.gather(D, 3, j[..., None, None].expand(-1, -1, -1, 1, 3))[:, :, :, 0]   # [B, Y, n, 3]
        t = t + sel.mean(2, keepdim=True)
    cost = (P[:, None, :, None] - (W + t)[:, :, None]).norm(dim=-1).min(-1).values.mean(-1) / sp[:, None]   # [B, Y]
    c, y = cost.min(1)
    ar = torch.arange(B, device=DEVICE)
    return c.cpu().numpy(), (R[y].cpu().numpy(), cV[:, 0].cpu().numpy(), (cP[:, 0] + t[ar, y, 0]).cpu().numpy())


@torch.no_grad()
def fps_batch(clouds: list, k: int, rng: np.random.Generator) -> list:
    """Farthest-point sampling of k points from each cloud (list of [n_i, 3]), all clouds at once.
    Order is the sampling order (prefixes are FPS sets), as geometry.fps. Clouds with <= k points are resampled."""
    if DEVICE.type == "cpu":
        from unified_sg.geometry import fps
        return [fps(p, k, rng) for p in clouds]
    out = [None] * len(clouds)
    big = [i for i, p in enumerate(clouds) if len(p) > k]
    for i, p in enumerate(clouds):
        if len(p) <= k:
            out[i] = p[rng.choice(len(p), k, replace=True)] if len(p) else np.zeros((k, 3), np.float32)
    if not big:
        return out
    n = max(len(clouds[i]) for i in big)
    X = torch.full((len(big), n, 3), float("nan"), device=DEVICE)
    for b, i in enumerate(big):
        X[b, : len(clouds[i])] = _t(clouds[i])
    valid = ~torch.isnan(X[..., 0])
    X = torch.nan_to_num(X)
    start = torch.tensor([int(rng.integers(len(clouds[i]))) for i in big], device=DEVICE)
    ar = torch.arange(len(big), device=DEVICE)
    sel = torch.empty(len(big), k, dtype=torch.long, device=DEVICE)
    sel[:, 0] = start
    d = (X - X[ar, start][:, None]).norm(dim=-1).masked_fill(~valid, -1.0)
    for s in range(1, k):
        j = d.argmax(1)
        sel[:, s] = j
        d = torch.minimum(d, (X - X[ar, j][:, None]).norm(dim=-1)).masked_fill(~valid, -1.0)
    pts = X[ar[:, None], sel].cpu().numpy()
    for b, i in enumerate(big):
        out[i] = pts[b]
    return out


# ---------------------------------------------------------------------------------------------- lifting + FPS on GPU
FPS_B, FPS_N = 32, 4096          # CUDA-graph FPS: up to 32 objects per launch, each resampled to 4096 points


class _FPSGraph:
    """Farthest-point sampling of k points from B clouds of exactly FPS_N points, captured once as a CUDA graph (the
    k sequential steps replay as one launch instead of ~6 k small kernels)."""

    def __init__(self, k: int):
        self.k = k
        self.X = torch.zeros(FPS_B, FPS_N, 3, device=DEVICE)
        self.start = torch.zeros(FPS_B, dtype=torch.long, device=DEVICE)
        self.sel = torch.zeros(FPS_B, k, dtype=torch.long, device=DEVICE)
        self.ar = torch.arange(FPS_B, device=DEVICE)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._body()                                     # warm-up before capture
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._body()

    def _body(self):
        X, ar = self.X, self.ar
        j = self.start
        self.sel[:, 0] = j
        d = ((X - X[ar, j][:, None]) ** 2).sum(-1)
        for s in range(1, self.k):
            j = d.argmax(1)
            self.sel[:, s] = j
            d = torch.minimum(d, ((X - X[ar, j][:, None]) ** 2).sum(-1))

    def __call__(self, clouds_t: list, starts: list):
        out = []
        for c0 in range(0, len(clouds_t), FPS_B):
            chunk = clouds_t[c0:c0 + FPS_B]
            for b, c in enumerate(chunk):
                self.X[b].copy_(c)
                self.start[b] = starts[c0 + b]
            self.graph.replay()
            out += [chunk[b][self.sel[b]] for b in range(len(chunk))]
        return out


_FPS = {}


@torch.no_grad()
def lift_objects(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, masks: np.ndarray, rng: np.random.Generator,
                 n_dense: int = 256, min_eroded: int = 30, min_points: int = 10):
    """All objects of a frame on the GPU: geometry.object_geometry (eroded mask -> centroid, 5-95 % extent) and the
    farthest-point "dense" points (cache.py: un-eroded mask, <= 4096 random points, FPS n_dense).
    -> list (per mask) of dict(centroid, extent, dense, n_points) or None (too few points)."""
    if DEVICE.type != "cuda":
        raise RuntimeError("lift_objects needs UNIFIED_SG_DEVICE=cuda")
    N = len(masks)
    if N == 0:
        return []
    m = torch.from_numpy(np.ascontiguousarray(masks)).to(DEVICE)
    dep = torch.from_numpy(np.ascontiguousarray(depth, np.float32)).to(DEVICE)
    valid = dep > 0
    er = -torch.nn.functional.max_pool2d(-m[:, None].float(), 3, 1, 1)[:, 0] > 0.5      # 3x3 erosion
    use_er = er.flatten(1).sum(1) >= min_eroded
    m_geo = torch.where(use_er[:, None, None], er, m)
    Kt, T = _t(K), _t(c2w)

    def points(mm):
        o, v, u = torch.nonzero(mm & valid[None], as_tuple=True)
        z = dep[v, u]
        x = (u.float() + 0.5 - Kt[0, 2]) / Kt[0, 0] * z
        y = (v.float() + 0.5 - Kt[1, 2]) / Kt[1, 1] * z
        p = torch.stack([x, y, z], 1) @ T[:3, :3].T + T[:3, 3]
        counts = torch.bincount(o, minlength=N).tolist()
        return list(torch.split(p, counts))

    pg, pd = points(m_geo), points(m)
    if n_dense not in _FPS:
        _FPS[n_dense] = _FPSGraph(n_dense)
    out, todo, starts, idx = [None] * N, [], [], []
    for i in range(N):
        if len(pg[i]) < min_points:
            continue
        q = torch.quantile(pg[i][torch.randperm(len(pg[i]), device=DEVICE)[:2048]], torch.tensor([0.05, 0.95], device=DEVICE), dim=0)
        out[i] = dict(centroid=pg[i].mean(0), extent=q[1] - q[0], n_points=len(pg[i]))
        p = pd[i]
        if len(p) <= n_dense:                               # small object: resample, as geometry.fps
            out[i]["dense"] = p[torch.from_numpy(rng.choice(len(p), n_dense, replace=True)).to(DEVICE)] if len(p) \
                else pg[i][torch.zeros(n_dense, dtype=torch.long, device=DEVICE)]
            continue
        sub = p[torch.from_numpy(rng.integers(0, len(p), FPS_N)).to(DEVICE)]      # 4096 random points (with replacement)
        todo.append(sub); starts.append(int(rng.integers(FPS_N))); idx.append(i)
    for i, d in zip(idx, _FPS[n_dense](todo, starts)):
        out[i]["dense"] = d
    for o in out:
        if o is not None:
            for k in ("centroid", "extent", "dense"):
                o[k] = o[k].cpu().numpy().astype(np.float32)
    return out
