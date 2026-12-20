"""One score per (detection, node) pair, and the assignment.

  A = (1 - w) x DINO cosine + w x SigLIP cosine          (best over the node's banks, clipped to [0, 1])

  same place   s_here  = 0.3 P + 0.1 H + 0.3 A + 0.3 exp(-fit)
               P = share of the node's projected points inside the mask, H = mask / projected-hull IoU,
               fit = shape fit of the view on the node. Allowed when the centroids are within gate_dist_m, or the
               view fits the node's shape (fit < gate_fit): a big object seen as a sliver has a far-off centroid.
  relocated    s_moved = 0.45 A + 0.3 exp(-fit_aligned) + 0.25 exp(-size_diff)
               only for dormant nodes, and only if A >= reloc_app, fit_aligned <= reloc_fit, size_diff <= reloc_size.
  score        s = max(s_here, s_moved) for dormant nodes, s_here otherwise.

The assignment is one Hungarian problem over [detections] x [nodes + one private "new object" option per detection]
whose score is new_threshold; one solution serves both directions (each detection gets at most one node and each node
at most one detection).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..config import ScoreConfig
from .cues import PairCues


def appearance(c: PairCues, cfg: ScoreConfig) -> np.ndarray:
    return np.clip(c.appearance(cfg.sig_weight), 0, 1)


def score_matrix(c: PairCues, cfg: ScoreConfig) -> np.ndarray:
    """[Nd, Nm] scores in [0, 1]; 0 = not allowed."""
    A = appearance(c, cfg)
    here = 0.3 * c.proj_in_mask + 0.1 * c.hull_iou + 0.3 * A + 0.3 * np.exp(-c.fit)
    here = np.where((c.dist < cfg.gate_dist_m) | (c.fit < cfg.gate_fit), here, 0.0)
    ok = (A >= cfg.reloc_app) & (c.fit_aligned <= cfg.reloc_fit) & (c.size_diff <= cfg.reloc_size)
    moved = np.where(ok, 0.45 * A + 0.3 * np.exp(-c.fit_aligned) + 0.25 * np.exp(-c.size_diff), 0.0)
    return np.where(c.dormant[None], np.maximum(here, moved), here)


def assign(S: np.ndarray, new_threshold: float) -> np.ndarray:
    """Hungarian on log scores -> node index per detection, -1 = new object."""
    Nd, Nm = S.shape
    S = np.where(np.isfinite(S), S, 0.0)        # a pair whose cues are not finite is not allowed (not a crash)
    cost = np.full((Nd, Nm + Nd), 1e6)
    cost[:, :Nm] = -np.log(np.maximum(S, 1e-9))
    cost[np.arange(Nd), Nm + np.arange(Nd)] = -np.log(new_threshold)
    r, c = linear_sum_assignment(cost)
    out = np.full(Nd, -1)
    for i, j in zip(r, c):
        if j < Nm:
            out[i] = j
    return out
