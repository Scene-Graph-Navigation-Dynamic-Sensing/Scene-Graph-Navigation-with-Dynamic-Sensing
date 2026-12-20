"""From a mask + depth + camera to the 3D quantities of a detection, and the reduced-resolution 2D maps.

  object_geometry   centroid and extent from the eroded mask (edge pixels often carry background depth), and the
                    "dense" points: farthest-point samples of the whole mask, ordered so every prefix is well spread
  lift_objects_gpu  the same for all masks of a frame at once (CUDA; farthest-point sampling as one CUDA graph)
  quarter_depth     depth at 1/q resolution, keeping the nearest surface of each block (for occlusion tests)
  quarter_mask      mask at 1/q resolution (a block is on if at least half of it is)
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

MAX_GEO_POINTS = 2048               # points used for centroid / extent (random subset)
FPS_INPUT = 4096                    # points the farthest-point sampling starts from (random subset)


def backproject(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """World points [n, 3] of the mask's pixels with valid depth (pixel centres)."""
    v, u = np.nonzero(mask & (depth > 0))
    z = depth[v, u]
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * z
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * z
    return np.stack([x, y, z], 1) @ c2w[:3, :3].T + c2w[:3, 3]


def fps(p: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Farthest-point sampling of k points; the order is the sampling order. Fewer than k points: resampled."""
    if len(p) <= k:
        return p[rng.choice(len(p), k, replace=True)]
    sel = [int(rng.integers(len(p)))]
    d = np.linalg.norm(p - p[sel[0]], axis=1)
    for _ in range(k - 1):
        j = int(d.argmax())
        sel.append(j)
        d = np.minimum(d, np.linalg.norm(p - p[j], axis=1))
    return p[sel]


def object_geometry(depth, K, c2w, mask, rng, n_dense: int = 256) -> dict | None:
    """centroid [3], extent [3] (5-95 % range per world axis), dense [n_dense, 3]; None if under 10 points."""
    m = mask
    e = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if e.sum() >= 30:
        m = e
    p = backproject(depth, K, c2w, m)
    if len(p) < 10:
        return None
    if len(p) > MAX_GEO_POINTS:
        p = p[rng.choice(len(p), MAX_GEO_POINTS, replace=False)]
    lo, hi = np.percentile(p, 5, 0), np.percentile(p, 95, 0)
    full = backproject(depth, K, c2w, mask)
    full = full[rng.choice(len(full), min(len(full), FPS_INPUT), replace=False)]
    return dict(centroid=p.mean(0).astype(np.float32), extent=(hi - lo).astype(np.float32),
                dense=fps(full, n_dense, rng).astype(np.float32))


def quarter_depth(depth: np.ndarray, q: int) -> np.ndarray:
    H, W = depth.shape
    d = depth[: H // q * q, : W // q * q].reshape(H // q, q, W // q, q).transpose(0, 2, 1, 3).reshape(H // q, W // q, -1)
    d = np.where(d > 0, d, np.inf).min(-1)
    return np.where(np.isfinite(d), d, 0).astype(np.float16)


def quarter_masks(masks: np.ndarray, q: int) -> np.ndarray:
    """[N, H, W] bool -> [N, H/q, W/q] bool."""
    N, H, W = masks.shape
    return masks[:, : H // q * q, : W // q * q].reshape(N, H // q, q, W // q, q).mean((2, 4)) >= 0.5


# ----------------------------------------------------------------------------------------------- GPU version
FPS_BATCH = 32


class _FPSGraph:
    """Farthest-point sampling of k points from up to FPS_BATCH clouds of exactly FPS_INPUT points, captured once as
    a CUDA graph (the k sequential steps replay as one launch instead of thousands of small kernels)."""

    def __init__(self, k: int, device: torch.device):
        self.k = k
        self.X = torch.zeros(FPS_BATCH, FPS_INPUT, 3, device=device)
        self.start = torch.zeros(FPS_BATCH, dtype=torch.long, device=device)
        self.sel = torch.zeros(FPS_BATCH, k, dtype=torch.long, device=device)
        self.ar = torch.arange(FPS_BATCH, device=device)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._body()                                # warm-up before capture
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

    def __call__(self, clouds: list, starts: list) -> list:
        out = []
        for c0 in range(0, len(clouds), FPS_BATCH):
            chunk = clouds[c0:c0 + FPS_BATCH]
            for b, c in enumerate(chunk):
                self.X[b].copy_(c)
                self.start[b] = starts[c0 + b]
            self.graph.replay()
            out += [chunk[b][self.sel[b]] for b in range(len(chunk))]
        return out


_fps_graphs: dict = {}


@torch.no_grad()
def lift_objects_gpu(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, masks: np.ndarray, rng: np.random.Generator,
                     n_dense: int = 256, min_eroded: int = 30, min_points: int = 10) -> list:
    """object_geometry for all masks of a frame on the GPU -> list of dict(centroid, extent, dense) or None."""
    dev = torch.device("cuda")
    N = len(masks)
    if N == 0:
        return []
    m = torch.from_numpy(np.ascontiguousarray(masks)).to(dev)
    dep = torch.from_numpy(np.ascontiguousarray(depth, np.float32)).to(dev)
    valid = dep > 0
    er = -torch.nn.functional.max_pool2d(-m[:, None].float(), 3, 1, 1)[:, 0] > 0.5      # 3x3 erosion
    use_er = er.flatten(1).sum(1) >= min_eroded
    m_geo = torch.where(use_er[:, None, None], er, m)
    Kt = torch.as_tensor(np.asarray(K, np.float32), device=dev)
    T = torch.as_tensor(np.asarray(c2w, np.float32), device=dev)

    def points(mm):
        o, v, u = torch.nonzero(mm & valid[None], as_tuple=True)
        z = dep[v, u]
        x = (u.float() + 0.5 - Kt[0, 2]) / Kt[0, 0] * z
        y = (v.float() + 0.5 - Kt[1, 2]) / Kt[1, 1] * z
        p = torch.stack([x, y, z], 1) @ T[:3, :3].T + T[:3, 3]
        return list(torch.split(p, torch.bincount(o, minlength=N).tolist()))

    pg, pd = points(m_geo), points(m)
    if n_dense not in _fps_graphs:
        _fps_graphs[n_dense] = _FPSGraph(n_dense, dev)
    out, todo, starts, idx = [None] * N, [], [], []
    for i in range(N):
        if len(pg[i]) < min_points:
            continue
        sub = pg[i][torch.randperm(len(pg[i]), device=dev)[:MAX_GEO_POINTS]]
        qs = torch.quantile(sub, torch.tensor([0.05, 0.95], device=dev), dim=0)
        out[i] = dict(centroid=pg[i].mean(0), extent=qs[1] - qs[0])
        p = pd[i]
        if len(p) <= n_dense:                           # small object: resample, as fps()
            out[i]["dense"] = p[torch.from_numpy(rng.choice(len(p), n_dense, replace=True)).to(dev)] if len(p) \
                else pg[i][torch.zeros(n_dense, dtype=torch.long, device=dev)]
            continue
        todo.append(p[torch.from_numpy(rng.integers(0, len(p), FPS_INPUT)).to(dev)])
        starts.append(int(rng.integers(FPS_INPUT)))
        idx.append(i)
    for i, d in zip(idx, _fps_graphs[n_dense](todo, starts)):
        out[i]["dense"] = d
    for o in out:
        if o is not None:
            for k in ("centroid", "extent", "dense"):
                o[k] = o[k].cpu().numpy().astype(np.float32)
    return out
