"""Memory graph nodes for tracking (M2). Relations (edges) come in M3.

A node keeps what the 2D/3D cues and the track head need: a bank of appearance tokens, the last 2D mask and box (with
the frame they were seen in), 3D location and extent, a fixed-size vertex model refined over frames
(vertex_model.py: K vertices + confidence counts, K = 32 or 64), and its lifecycle (tentative -> confirmed -> dormant; existence probability r).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np

from unified_sg import vertex_model as vm
from unified_sg.cues import unpack

SEEN = 60                # frames remembered per node for the same-place merge
BANK = 8                 # appearance tokens kept per node
MOVE_M = 0.5             # a match this far from the node's location: the object moved (re-align the vertex model)
MOVE_REL = 0.75           # ... and more than this x the object's size (extent diagonal)
MOVE_FIT = 1.5            # ... and the view does not fit the current vertex model (relative fit)
MOVE_EXT = "ema"         # object size for the move test: "model" = the vertex model's extent (whole object seen so
                         # far), "ema" = running mean of view extents (shrinks under partial views of big objects)
VOX_CLEAN = True         # voxel shape: add only the view's main point clusters (voxels.main_cluster), not mask-edge
                         # strips that took depth from the surface behind the object
EXT_SHRINK = 1.0         # node extent = running mean of view extents, but never below EXT_SHRINK x its previous value:
                         # 1.0 = it only grows (partial views of a big object no longer shrink it to a part's size, so a
                         # cushion stops looking like a size match for the couch); 0 = plain running mean
MOVE_REFIT = 1.5         # after a move, keep the model if it aligns to the new view within this relative fit
SP_MIN = 0.02            # voxel shape: shape fits are measured in units of max(cell spacing, SP_MIN); 1 cm cells would
                         # otherwise make every fit test 1 cm strict, below depth + pose noise
CONFIRM_HITS = 2
R_HIT, R_MISS_FACTOR, R_DORMANT = 0.35, 0.6, 0.1
TENTATIVE, CONFIRMED, DORMANT = 0, 1, 2


@dataclass
class Node:
    tid: int
    bank: list
    centroid: np.ndarray
    extent: np.ndarray
    V: np.ndarray                 # [K, 3] vertices (world)
    vc: np.ndarray                # [K] confidence counts
    sp: float                     # mean vertex spacing (m)
    mask_q: np.ndarray            # packed bits
    box_q: np.ndarray
    last_seen: int                # cache frame index
    born: int
    hits: int = 1
    r: float = 0.5
    state: int = TENTATIVE
    gt_votes: Counter = field(default_factory=Counter)
    pref: np.ndarray | None = None      # presence reference: pooled frame features under its masks (unit, EMA)
    present: int = 0                    # frames it was judged present though not detected (presence check)
    pres_run: int = 0                   # ... in a row since its last match (capped by tracker.PRES_MAX)
    seen: list = field(default_factory=list)   # recent frames it was matched in (same-place merge: co-observed = distinct)
    av: object = None                   # shape "voxM": adaptive voxels (<= M cells; V = their mean points)
    sbank: list = field(default_factory=list)   # SigLIP embeddings of recent views (second appearance cue), <= BANK
    solid: object = None                # lowpoly.SolidMap (Memory(solid=True)): carved solid for low-poly shapes

    @property
    def token(self) -> np.ndarray:
        t = np.mean(self.bank, 0)
        return t / max(np.linalg.norm(t), 1e-8)

    @property
    def gt(self) -> int:
        return self.gt_votes.most_common(1)[0][0] if self.gt_votes else -1


def _unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-8)


class Memory:
    def __init__(self, rng: np.random.Generator | None = None, n_vert: int | str = "vox512", shape_v2: bool = False,
                 solid: bool = False):
        """n_vert: "voxM" (default "vox512": adaptive voxels, at most M cells whose size grows with the object; the
        cells' mean points stand in for the vertices in every shape cue), or the older vertex models: fixed K, "adaptive" (K from the object's size).
        solid: keep a carved solid per node (lowpoly.SolidMap) from every matched view; reset when the node moves."""
        self.n_vert = n_vert
        self.vox = int(n_vert[3:]) if isinstance(n_vert, str) and n_vert.startswith("vox") else 0
        self.use_solid = solid
        self.shape_v2 = shape_v2              # v2: register each view to the model, local-mean refine, no averaging
        self.nodes: list[Node] = []
        self.next_tid = 0
        self.rng = rng or np.random.default_rng(0)
        self.events: list[tuple] = []        # (frame index, tid, "dormant" | "revived" | "born" | "deleted" | "merged")
        self.alias: dict[int, int] = {}      # merged-away tid -> tid that absorbed it
        self.distinct: set = set()           # tid pairs seen in one frame with separate (non-touching) masks

    def alive(self) -> list[Node]:
        return self.nodes

    def _vox(self, det):
        from unified_sg.voxels import AdaptiveVoxels
        av = AdaptiveVoxels(self.vox)
        av.add(self._vpts(det))
        return av

    def _vpts(self, det):
        P = self._pts(det)
        if VOX_CLEAN:
            from unified_sg.voxels import main_cluster
            P = P[main_cluster(P)]
        return P

    @staticmethod
    def _pts(det):
        P = det["dense"]
        ok = det.get("cover_ok")
        return P[ok] if ok is not None and ok.sum() >= 8 else P

    def _solid_add(self, n, det, cam, reset=False):
        if not self.use_solid:
            return
        from unified_sg.lowpoly import SolidMap
        if reset or n.solid is None:
            n.solid = SolidMap()
        n.solid.add(self._pts(det), cam)

    def new(self, det: dict, fi: int, cam=None) -> Node:
        av = None
        if self.vox:
            av = self._vox(det)
            V, vc = av.means, av.cnt.copy()
        else:
            k = vm.k_for(det["extent"]) if self.n_vert == "adaptive" else self.n_vert
            P0 = vm.clean_points(det["dense"], det.get("cover_ok")) if self.shape_v2 else det["dense"]
            if self.shape_v2 and len(P0) > k:
                from unified_sg.geometry import fps
                P0 = fps(P0, k, self.rng)
            V, vc = vm.init(P0, k)
        n = Node(tid=self.next_tid, bank=[det["token"]], centroid=det["centroid"].copy(), extent=det["extent"].copy(),
                 V=V, vc=vc, sp=max(vm.spacing(V), SP_MIN) if self.vox else vm.spacing(V), mask_q=det["mask_q"], box_q=det["box_q"], last_seen=fi, born=fi)
        n.gt_votes[det["obj"]] += 1
        n.pref = det.get("pref")
        n.sbank = [det["sig"]] if det.get("sig") is not None else []
        n.seen = [fi]
        n.av = av
        self._solid_add(n, det, cam)
        self.next_tid += 1
        self.nodes.append(n)
        self.events.append((fi, n.tid, "born"))
        return n

    def update(self, n: Node, det: dict, fi: int, cam=None):
        """cam = (c2w, K, depth_q, Q, mask shape) of this frame: needed to know which vertices the view can judge."""
        # moved: the centre jumped by more than the object's own size (a partial view of a big object shifts its centre
        # without any motion) AND the view's points do not lie on the current shape
        jump = np.linalg.norm(det["centroid"] - n.centroid)
        size = float(np.linalg.norm(n.extent))
        if MOVE_EXT == "model":
            size = max(size, float(np.linalg.norm(np.percentile(n.V, 95, 0) - np.percentile(n.V, 5, 0))))
        moved = jump > max(MOVE_M, MOVE_REL * size) and \
            vm.fit(det["dense"][:64], n.V, n.sp) > MOVE_FIT
        if n.state == DORMANT:
            self.events.append((fi, n.tid, "revived"))
            n.state = CONFIRMED
        n.bank = (n.bank + [det["token"]])[-BANK:]
        if det.get("sig") is not None:
            n.sbank = (n.sbank + [det["sig"]])[-BANK:]
        P = det["dense"]
        self._solid_add(n, det, cam, reset=moved)
        if self.vox:                                          # voxel shape: add the view (a move starts it afresh)
            if moved:
                n.av = self._vox(det)
                n.extent = det["extent"].copy()
            else:
                n.av.add(self._vpts(det))
                n.extent = np.maximum(0.8 * n.extent + 0.2 * det["extent"], EXT_SHRINK * n.extent)
            n.V, n.vc = n.av.means, n.av.cnt.copy()
            n.sp = max(vm.spacing(n.V) if len(n.V) > 1 else float(n.av.s), SP_MIN)
            self._finish(n, det, fi)
            return
        if moved:
            cost, tf = vm.align(P[:64], n.V, n.sp)
            if cost < MOVE_REFIT:
                n.V = tf(n.V).astype(np.float32)
            else:
                n.V, n.vc = vm.init(P, len(n.V))
            n.extent = det["extent"].copy()
        else:
            n.extent = np.maximum(0.8 * n.extent + 0.2 * det["extent"], EXT_SHRINK * n.extent)
        if self.shape_v2:
            P = vm.clean_points(P, det.get("cover_ok"))
            if not moved and n.hits >= 3:
                P = P + vm.register(P, n.V, n.sp)                 # view onto model: per-frame depth/pose jitter
        if cam is not None:
            c2w, K, depth_q, Q, shape = cam
            m = cv2.dilate(unpack(det["mask_q"], shape).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            ui, vi, _, vis = vm.project_points(n.V, c2w, K, depth_q, Q, shape)
            idx = np.nonzero(vis)[0]
            idx = idx[m[vi[idx], ui[idx]]]
            (vm.refine_v2 if self.shape_v2 else vm.refine)(n.V, n.vc, P, idx, 0.5 * n.sp)
        if self.n_vert == "adaptive" and vm.k_for(n.extent) > len(n.V):      # the object turned out bigger
            n.V, n.vc = vm.grow(n.V, n.vc, P, vm.k_for(n.extent))
        if self.shape_v2:
            vm.cover_v2(n.V, n.vc, P)
        else:
            vm.cover(n.V, n.vc, P, ok=det.get("cover_ok"))
        n.sp = vm.spacing(n.V)
        self._finish(n, det, fi)

    def _finish(self, n, det, fi):
        n.centroid = det["centroid"].copy()
        n.mask_q, n.box_q, n.last_seen = det["mask_q"], det["box_q"], fi
        n.pres_run = 0
        n.seen = (n.seen + [fi])[-SEEN:]
        n.hits += 1
        n.r = min(1.0, n.r + R_HIT)
        if n.state == TENTATIVE and n.hits >= CONFIRM_HITS:
            n.state = CONFIRMED
        n.gt_votes[det["obj"]] += 1
        if det.get("pref") is not None:
            n.pref = det["pref"] if n.pref is None else _unit(0.7 * n.pref + 0.3 * det["pref"])

    def merge(self, a: Node, b: Node, fi: int):
        """a (the older identity) absorbs b (a newer track of the same object): b's current state, a's identity."""
        a.bank = (a.bank + b.bank)[-BANK:]
        a.sbank = (a.sbank + b.sbank)[-BANK:]
        a.V, a.vc, a.sp, a.av = b.V, b.vc, b.sp, b.av
        if a.solid is not None and b.solid is not None:
            a.solid.absorb(b.solid)
        elif b.solid is not None:
            a.solid = b.solid
        a.centroid, a.extent, a.mask_q, a.box_q = b.centroid, b.extent, b.mask_q, b.box_q
        a.last_seen, a.hits, a.r = max(a.last_seen, b.last_seen), a.hits + b.hits, max(b.r, 0.5)
        a.state = CONFIRMED if b.state != DORMANT else DORMANT
        a.gt_votes.update(b.gt_votes)
        a.seen = sorted(set(a.seen + b.seen))[-SEEN:]
        self.nodes.remove(b)
        self.alias[b.tid] = a.tid
        self.distinct = {frozenset(a.tid if t == b.tid else t for t in p) for p in self.distinct}
        self.events.append((fi, a.tid, "merged"))

    def resolve(self, tid: int) -> int:
        while tid in self.alias:
            tid = self.alias[tid]
        return tid

    def miss(self, n: Node, fi: int):
        """Called for a node that should have been visible and was not matched."""
        n.r *= R_MISS_FACTOR
        if n.r < R_DORMANT:
            if n.state == TENTATIVE:
                self.nodes.remove(n)
                self.events.append((fi, n.tid, "deleted"))
            elif n.state == CONFIRMED:
                n.state = DORMANT
                self.events.append((fi, n.tid, "dormant"))
