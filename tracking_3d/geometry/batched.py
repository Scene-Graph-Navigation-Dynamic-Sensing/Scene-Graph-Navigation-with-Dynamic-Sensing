"""geometry/shape.py for all (detection, node) pairs of a frame in one call, with torch.

Shape fit and alignment are most of the tracker's time; batched on the GPU a frame takes ~75 ms instead of ~1.3 s.
On "cpu" the NumPy code of shape.py runs instead (torch on the CPU was slower). GPU and NumPy agree to ~1e-6.
Large models (512 cells) are processed in chunks so no intermediate exceeds CHUNK_FLOATS.
"""
from __future__ import annotations

import numpy as np
import torch

from . import shape

CHUNK_FLOATS = 2.5e7                # largest intermediate tensor per call (~100 MB)
_device = torch.device("cpu")
_rots: dict = {}


def set_device(name: str) -> None:
    global _device
    _device = torch.device(name)


def device() -> torch.device:
    return _device


def _t(a) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a, np.float32), device=_device)


def _rot_tensor() -> torch.Tensor:
    if _device not in _rots:
        _rots[_device] = torch.from_numpy(shape.ROTS).to(_device)
    return _rots[_device]


@torch.no_grad()
def fit_matrix(P: np.ndarray, V: np.ndarray, sp: np.ndarray) -> np.ndarray:
    """P [Nd, n, 3] view points, V [Nm, K, 3] node models (shape.pad_stack), sp [Nm] -> relative fit [Nd, Nm]."""
    if _device.type == "cpu":
        return np.stack([np.linalg.norm(P[:, :, None] - v[None, None], axis=-1).min(2).mean(1) / s
                         for v, s in zip(V, sp)], 1)
    Nd, n, _ = P.shape
    Nm, K, _ = V.shape
    Pt, out = _t(P).reshape(Nd * n, 3), []
    step = max(1, int(CHUNK_FLOATS // max(Nd * n * K, 1)))
    for a in range(0, Nm, step):
        Vc = _t(V[a:a + step])
        m = len(Vc)
        d = torch.cdist(Pt, Vc.reshape(m * K, 3)).reshape(Nd, n, m, K)
        out.append((d.min(-1).values.mean(1) / _t(sp[a:a + step])[None]).cpu().numpy())
    return np.concatenate(out, 1)


@torch.no_grad()
def dense_points_batch(P: np.ndarray) -> np.ndarray:
    """shape.dense_points for every detection of a frame: P [Nd, n, 3] -> bool [Nd, n]."""
    if _device.type == "cpu":
        return np.stack([shape.dense_points(p) for p in P])
    X = _t(P)
    d = torch.cdist(X, X)
    d.diagonal(dim1=1, dim2=2).fill_(float("inf"))
    kk = min(3, X.shape[1] - 2)
    k4 = d.kthvalue(kk + 1, dim=2).values
    return (k4 < 2 * k4.quantile(0.5, dim=1, keepdim=True)).cpu().numpy()


def align_batch(P: np.ndarray, V: np.ndarray, sp: np.ndarray, iters: int = 3) -> np.ndarray:
    """shape.align for B pairs: P [B, n, 3], V [B, K, 3], sp [B] -> aligned relative fit [B]."""
    if _device.type == "cpu" or len(P) == 0:
        return np.array([shape.align(p, v, s, iters) for p, v, s in zip(P, V, sp)], np.float32)
    step = max(1, int(CHUNK_FLOATS // (len(shape.ROTS) * P.shape[1] * V.shape[1] * 3)))
    return np.concatenate([_align_gpu(P[a:a + step], V[a:a + step], sp[a:a + step], iters)
                           for a in range(0, len(P), step)])


@torch.no_grad()
def _align_gpu(P: np.ndarray, V: np.ndarray, sp: np.ndarray, iters: int) -> np.ndarray:
    P, V, sp = _t(P), _t(V), _t(sp)
    R = _rot_tensor()                                                     # [Y, 3, 3]
    cV, cP = V.mean(1, keepdim=True), P.mean(1, keepdim=True)             # [B, 1, 3]
    W = torch.einsum("yac,bkc->byka", R, V - cV) + cP[:, None]           # [B, Y, K, 3]
    B, Y = W.shape[:2]
    t = torch.zeros(B, Y, 1, 3, device=_device)
    for _ in range(iters):
        D = P[:, None, :, None] - (W + t)[:, :, None]                     # [B, Y, n, K, 3]
        j = D.norm(dim=-1).argmin(-1)                                     # [B, Y, n]
        sel = torch.gather(D, 3, j[..., None, None].expand(-1, -1, -1, 1, 3))[:, :, :, 0]
        t = t + sel.mean(2, keepdim=True)
    cost = (P[:, None, :, None] - (W + t)[:, :, None]).norm(dim=-1).min(-1).values.mean(-1) / sp[:, None]
    return cost.min(1).values.cpu().numpy()
