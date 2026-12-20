"""Second pass for detections the first assignment left as new: is one of them a known object that moved?

Candidates are confirmed or dormant nodes left unmatched in this frame, except those the presence check still sees at
their place. A candidate whose old place is known to be empty (dormant, or should be visible here but not seen) needs
appearance >= app. A candidate out of view needs appearance >= OUT_OF_VIEW_APP, i.e. it is never accepted (nothing says
it left its place), but it still takes one of the `top` slots below: the evaluated configuration works this way.

A (detection, candidate) pair is tested only for each detection's `top` best-looking candidates and needs
aligned shape fit <= fit and size difference <= size; it scores 0.45 A + 0.3 exp(-fit_aligned) + 0.25 exp(-size_diff)
(as the first pass's relocated score), and the pairs are assigned by Hungarian.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..config import PresenceConfig, RelocationConfig, ScoreConfig
from ..geometry import batched, shape
from ..memory import DORMANT, TENTATIVE, Node
from ..structures import Detection, Frame
from .cues import FIT_POINTS, PairCues
from .presence import presence, should_be_visible
from .scoring import appearance


OUT_OF_VIEW_APP = np.inf


def _needed_appearance(n: Node, inview: float, visible: float, frame: Frame, cfg: RelocationConfig,
                       pres: PresenceConfig) -> float | None:
    """Appearance a candidate needs, or None if it is not a candidate (seen still in place by the presence check)."""
    if n.state == DORMANT:
        return cfg.app
    if not should_be_visible(inview, visible):
        return OUT_OF_VIEW_APP
    if pres.enabled and frame.fmap is not None:
        cos, on = presence(n, frame)
        if cos >= pres.cos and on >= pres.on_surface:
            return None                                 # still there
    return cfg.app


def relocate(assign: np.ndarray, c: PairCues, dets: list[Detection], nodes: list[Node], frame: Frame,
             cfg: RelocationConfig, score_cfg: ScoreConfig, pres: PresenceConfig) -> np.ndarray:
    """assign (node index per detection, -1 = new) -> the same with relocated detections filled in."""
    U = np.nonzero(assign < 0)[0]
    taken = set(assign[assign >= 0].tolist())
    need = {}
    for j, n in enumerate(nodes):
        if j not in taken and n.state != TENTATIVE:
            v = _needed_appearance(n, c.inview[j], c.visible[j], frame, cfg, pres)
            if v is not None:
                need[j] = v
    if not len(U) or not need:
        return assign
    A = appearance(c, score_cfg)
    C = list(need)
    pairs = [(i, j) for i in U for j in sorted(C, key=lambda j: -A[i, j])[:cfg.top] if A[i, j] >= need[j]]
    if not pairs:
        return assign
    ii, jj = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    fal = batched.align_batch(np.stack([dets[i].dense[:FIT_POINTS] for i in ii]),
                              shape.pad_stack([nodes[j].V for j in jj]), np.array([nodes[j].sp for j in jj], np.float32))
    size = c.size_diff[ii, jj]
    ok = (fal <= cfg.fit) & (size <= cfg.size)
    if not ok.any():
        return assign
    cost = np.full((len(U), len(nodes)), 1e6)
    row = {i: k for k, i in enumerate(U)}
    for i, j, f, sz, g in zip(ii, jj, fal, size, ok):
        if g:
            cost[row[i], j] = -(0.45 * A[i, j] + 0.3 * np.exp(-f) + 0.25 * np.exp(-sz))
    out = assign.copy()
    cost = np.where(np.isfinite(cost), cost, 1e6)      # a pair with non-finite cues is not allowed
    for r, j in zip(*linear_sum_assignment(cost)):
        if cost[r, j] < 1e5:
            out[U[r]] = j
    return out
