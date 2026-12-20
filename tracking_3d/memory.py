"""The tracker's memory: one Node per object identity.

A node holds what association needs about its object:
  appearance   banks of recent DINOv3 tokens and SigLIP embeddings
  shape        an adaptive voxel model (geometry/voxels.py) built from every matched view, in world coordinates
  place        centroid and extent, the last 2D mask and box
  presence     a reference of the pooled image features under its masks (association/presence.py)
  lifecycle    tentative -> confirmed (after confirm_hits matches) -> dormant (existence r fell below r_dormant);
               a dormant node keeps everything and comes back when matched again ("revived")

Identities are never reused. When two nodes turn out to be one object (merging.py), the older identity absorbs the
newer one and `alias` maps the newer id to it, so earlier outputs can be rewritten (Memory.resolve).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .config import LifecycleConfig, ShapeConfig
from .geometry import shape
from .geometry.voxels import AdaptiveVoxels, main_cluster
from .structures import Detection

TENTATIVE, CONFIRMED, DORMANT = 0, 1, 2


@dataclass
class Node:
    tid: int                                    # identity (track id)
    bank: list                                  # recent DINOv3 tokens
    sbank: list                                 # recent SigLIP embeddings
    centroid: np.ndarray
    extent: np.ndarray
    vox: AdaptiveVoxels
    V: np.ndarray                               # [n_cells, 3] shape points (the voxel cells' mean points)
    sp: float                                   # shape spacing used to normalise fits (m)
    mask_q: np.ndarray                          # last mask (packed bits, 1/q resolution)
    box_q: np.ndarray
    last_seen: int                              # frame index of the last match
    born: int
    hits: int = 1
    r: float = 0.5                              # existence
    state: int = TENTATIVE
    pref: np.ndarray | None = None              # presence reference (unit pooled feature)
    present: int = 0                            # frames judged present by the presence check without a detection
    seen: list = field(default_factory=list)    # recent frames it was matched in
    gt_votes: Counter = field(default_factory=Counter)   # ground-truth ids of its detections (evaluation only)

    @property
    def token(self) -> np.ndarray:
        t = np.mean(self.bank, 0)
        return t / max(np.linalg.norm(t), 1e-8)

    @property
    def gt(self) -> int:
        return self.gt_votes.most_common(1)[0][0] if self.gt_votes else -1


def _unit(x: np.ndarray) -> np.ndarray:
    return x / max(float(np.linalg.norm(x)), 1e-8)


class Memory:
    def __init__(self, shape_cfg: ShapeConfig, life_cfg: LifecycleConfig):
        self.cs, self.cl = shape_cfg, life_cfg
        self.nodes: list[Node] = []
        self.next_tid = 0
        self.events: list[tuple[int, int, str]] = []   # (frame, tid, born | revived | dormant | deleted | merged)
        self.alias: dict[int, int] = {}                # merged-away tid -> tid that absorbed it
        self.distinct: set = set()                     # tid pairs seen in one frame with separate masks

    # -------------------------------------------------------------------------------------------------- shape
    def _view_points(self, det: Detection) -> np.ndarray:
        """The detection's points that go into the voxel model: non-isolated ones, main clusters only."""
        P = det.dense
        if det.cover_ok is not None and det.cover_ok.sum() >= 8:
            P = P[det.cover_ok]
        if self.cs.clean_views:
            P = P[main_cluster(P)]
        return P

    def _new_voxels(self, det: Detection) -> AdaptiveVoxels:
        vox = AdaptiveVoxels(self.cs.max_cells, self.cs.min_cell_m)
        vox.add(self._view_points(det))
        return vox

    def _set_shape(self, n: Node) -> None:
        n.V = n.vox.means
        n.sp = max(shape.spacing(n.V) if len(n.V) > 1 else float(n.vox.s), self.cs.min_fit_spacing_m)

    # --------------------------------------------------------------------------------------------- lifecycle
    def new(self, det: Detection, fi: int) -> Node:
        vox = self._new_voxels(det)
        n = Node(tid=self.next_tid, bank=[det.token], sbank=[det.sig] if det.sig is not None else [],
                 centroid=det.centroid.copy(), extent=det.extent.copy(), vox=vox, V=vox.means, sp=0.0,
                 mask_q=det.mask_q, box_q=det.box_q, last_seen=fi, born=fi, r=self.cl.r_init,
                 pref=det.pref, seen=[fi])
        n.sp = max(shape.spacing(n.V), self.cs.min_fit_spacing_m)
        n.gt_votes[det.gt_id] += 1
        self.next_tid += 1
        self.nodes.append(n)
        self.events.append((fi, n.tid, "born"))
        return n

    def update(self, n: Node, det: Detection, fi: int) -> None:
        """A matched detection: appearance banks, shape, place and existence."""
        cl = self.cl
        # moved: the centre jumped by more than the object's own size (a partial view of a big object shifts its
        # centre without any motion) and the view's points do not lie on the current shape
        jump = float(np.linalg.norm(det.centroid - n.centroid))
        moved = jump > max(cl.move_jump_m, cl.move_jump_rel * float(np.linalg.norm(n.extent))) and \
            shape.fit(det.dense[:64], n.V, n.sp) > cl.move_fit
        if n.state == DORMANT:
            self.events.append((fi, n.tid, "revived"))
            n.state = CONFIRMED
        n.bank = (n.bank + [det.token])[-cl.bank_size:]
        if det.sig is not None:
            n.sbank = (n.sbank + [det.sig])[-cl.bank_size:]
        if moved:                                       # the shape starts afresh at the new place
            n.vox = self._new_voxels(det)
            n.extent = det.extent.copy()
        else:                                           # the extent only grows: partial views must not shrink it
            n.vox.add(self._view_points(det))
            n.extent = np.maximum(0.8 * n.extent + 0.2 * det.extent, n.extent)
        self._set_shape(n)
        n.centroid = det.centroid.copy()
        n.mask_q, n.box_q, n.last_seen = det.mask_q, det.box_q, fi
        n.seen = (n.seen + [fi])[-cl.seen_frames:]
        n.hits += 1
        n.r = min(1.0, n.r + cl.r_hit)
        if n.state == TENTATIVE and n.hits >= cl.confirm_hits:
            n.state = CONFIRMED
        n.gt_votes[det.gt_id] += 1
        if det.pref is not None:
            n.pref = det.pref if n.pref is None else _unit(0.7 * n.pref + 0.3 * det.pref)

    def miss(self, n: Node, fi: int) -> None:
        """The node should have been visible, was not matched, and the presence check did not see it."""
        n.r *= self.cl.r_miss_factor
        if n.r < self.cl.r_dormant:
            if n.state == TENTATIVE:
                self.nodes.remove(n)
                self.events.append((fi, n.tid, "deleted"))
            elif n.state == CONFIRMED:
                n.state = DORMANT
                self.events.append((fi, n.tid, "dormant"))

    def merge(self, a: Node, b: Node, fi: int) -> None:
        """a (the older identity) absorbs b (a newer track of the same object): a's id, b's current state."""
        k = self.cl.bank_size
        a.bank = (a.bank + b.bank)[-k:]
        a.sbank = (a.sbank + b.sbank)[-k:]
        a.vox, a.V, a.sp = b.vox, b.V, b.sp
        a.centroid, a.extent, a.mask_q, a.box_q = b.centroid, b.extent, b.mask_q, b.box_q
        a.last_seen, a.hits, a.r = max(a.last_seen, b.last_seen), a.hits + b.hits, max(b.r, 0.5)
        a.state = CONFIRMED if b.state != DORMANT else DORMANT
        a.gt_votes.update(b.gt_votes)
        a.seen = sorted(set(a.seen + b.seen))[-self.cl.seen_frames:]
        self.nodes.remove(b)
        self.alias[b.tid] = a.tid
        self.distinct = {frozenset(a.tid if t == b.tid else t for t in p) for p in self.distinct}
        self.events.append((fi, a.tid, "merged"))

    def resolve(self, tid: int) -> int:
        """The identity a (possibly merged-away) track id now belongs to."""
        while tid in self.alias:
            tid = self.alias[tid]
        return tid
