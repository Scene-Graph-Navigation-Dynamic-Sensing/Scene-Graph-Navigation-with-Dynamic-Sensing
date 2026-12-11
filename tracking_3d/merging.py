"""Track merging, run at the end of every frame: two identities that turn out to be one object become one.

The older identity always absorbs the newer (Memory.merge); outputs given under the newer id are rewritten through
Memory.alias, so the scene graph keeps one node per object.

Moved objects (merge_moved). An object moved while out of view is first seen as a new track at its new place, and its
old node goes dormant when its old place is seen empty. Pairs (older node a, newer track b) are compared:
  - a node that just went dormant, against tracks born after it was last seen;
  - a track just confirmed, against dormant nodes last seen before it was born;
  - every moved_retry_frames frames, every dormant node against all tracks born after it.
A pair must not have been matched in one frame (that is two objects), and must pass appearance >= moved_app, aligned
shape fit <= moved_fit, size difference <= moved_size; score 0.45 A + 0.3 exp(-fit_aligned) + 0.25 exp(-size_diff).
Pairs merge best first, only if they beat each side's second-best candidate by moved_margin (a clear winner).

Splits (same_place_merge). One object can get two active nodes (an over-segmented view, a detection the first frame
did not match). A node matched in this frame is merged into an older active node when they are close relative to
their size, alike in appearance and size, their shapes overlap both ways, and they were never seen in one frame with
separate, non-touching masks (note_distinct).
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import MergeConfig
from .association.cues import unpack
from .geometry import shape
from .memory import CONFIRMED, DORMANT, Memory, Node

ALIGN_POINTS = 64                   # shape points of the newer track used for the alignment


def _log_size_diff(a: Node, b: Node) -> float:
    return float(np.abs(np.log(np.maximum(a.extent, 0.01)) - np.log(np.maximum(b.extent, 0.01))).sum())


def node_appearance(a: Node, b: Node, sig_weight: float) -> float:
    """Best DINO pair and best SigLIP pair over the two nodes' banks, mixed as in the pair score."""
    c = float((np.stack(a.bank) @ np.stack(b.bank).T).max())
    if a.sbank and b.sbank:
        c = (1 - sig_weight) * c + sig_weight * float((np.stack(a.sbank) @ np.stack(b.sbank).T).max())
    return c


def moved_score(a: Node, b: Node, cfg: MergeConfig, sig_weight: float) -> float:
    """Could older track a and newer track b be one object that moved? 0 if any check fails."""
    if set(a.seen) & set(b.seen):                   # matched in one frame: two objects
        return 0.0
    app = node_appearance(a, b, sig_weight)
    if app < cfg.moved_app:
        return 0.0
    pts = b.V[np.linspace(0, len(b.V) - 1, min(len(b.V), ALIGN_POINTS)).astype(int)]
    fal = shape.align(pts, a.V, a.sp)
    size = _log_size_diff(a, b)
    if fal > cfg.moved_fit or size > cfg.moved_size:
        return 0.0
    return 0.45 * app + 0.3 * np.exp(-fal) + 0.25 * np.exp(-size)


def merge_moved(mem: Memory, fi: int, cfg: MergeConfig, sig_weight: float, confirm_hits: int) -> None:
    gone = {tid for f, tid, ev in mem.events if f == fi and ev == "dormant"}
    if cfg.moved_retry_frames and fi % cfg.moved_retry_frames == 0:
        gone |= {n.tid for n in mem.nodes if n.state == DORMANT}
    fresh = [n for n in mem.nodes if n.state == CONFIRMED and n.hits == confirm_hits and n.last_seen == fi]
    pairs = []
    for a in [n for n in mem.nodes if n.tid in gone]:
        pairs += [(a, b) for b in mem.nodes if b is not a and b.state != DORMANT and b.born > a.last_seen]
    for b in fresh:
        pairs += [(a, b) for a in mem.nodes if a.state == DORMANT and a.tid not in gone and a.last_seen < b.born]
    scored = sorted(((moved_score(a, b, cfg, sig_weight), a, b) for a, b in pairs), key=lambda x: -x[0])
    ranked: dict[int, list[float]] = {}             # per track, its candidates' scores, best first
    for sc, a, b in scored:
        for t in (a.tid, b.tid):
            ranked.setdefault(t, []).append(sc)
    used = set()
    for sc, a, b in scored:
        if sc <= 0 or a.tid in used or b.tid in used:
            continue
        if any(len(ranked[t]) > 1 and ranked[t][1] > sc - cfg.moved_margin for t in (a.tid, b.tid)):
            continue                                # no clear winner on one side
        mem.merge(a, b, fi)
        used |= {a.tid, b.tid}


def note_distinct(mem: Memory, fi: int, shape_hw) -> None:
    """Nodes matched in this frame whose masks do not touch are two objects; touching masks may be fragments of one
    object (an over-segmented view), which says nothing."""
    frame_nodes = [n for n in mem.nodes if n.last_seen == fi]
    if len(frame_nodes) < 2:
        return
    M = np.stack([cv2.dilate(unpack(n.mask_q, shape_hw).astype(np.uint8), np.ones((5, 5), np.uint8))
                  for n in frame_nodes]).reshape(len(frame_nodes), -1).astype(np.float32)
    touch = (M @ M.T) > 0
    for i in range(len(frame_nodes)):
        for j in range(i + 1, len(frame_nodes)):
            if not touch[i, j]:
                mem.distinct.add(frozenset((frame_nodes[i].tid, frame_nodes[j].tid)))


def same_place_merge(mem: Memory, fi: int, cfg: MergeConfig, sig_weight: float) -> None:
    active = [n for n in mem.nodes if n.state != DORMANT]
    fresh = [n for n in active if n.last_seen == fi]
    used = set()
    for b in sorted(fresh, key=lambda n: -n.born):
        if b.tid in used:
            continue
        best = None
        for a in active:
            if a is b or a.tid in used or a.born > b.born or frozenset((a.tid, b.tid)) in mem.distinct:
                continue
            size = max(np.linalg.norm(a.extent), np.linalg.norm(b.extent))
            if np.linalg.norm(a.centroid - b.centroid) > max(cfg.same_place_dist_m, cfg.same_place_dist_rel * size):
                continue
            if node_appearance(a, b, sig_weight) < cfg.same_place_app:
                continue
            if _log_size_diff(a, b) > cfg.same_place_size:
                continue
            f = max(shape.fit(a.V, b.V, b.sp), shape.fit(b.V, a.V, a.sp))
            if f <= cfg.same_place_fit and (best is None or f < best[0]):
                best = (f, a)
        if best is not None:
            mem.merge(best[1], b, fi)
            used |= {best[1].tid, b.tid}
