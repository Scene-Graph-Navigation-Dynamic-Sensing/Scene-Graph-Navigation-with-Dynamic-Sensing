"""Online tracker over a cached episode (M2), with three ways to decide the assignment:

  gt     ground-truth ids (teacher forcing: builds the memory a perfect tracker would have)
  head   the track head: log assignment matrix -> Hungarian over (nodes + one "new" option per detection)
  rule   hand-set baseline: projected-mask overlap, appearance, 3D distance (same Hungarian)

After the assignment: matched nodes are updated, unmatched detections start tentative nodes, and nodes that should
have been visible (in view, not occluded by the current depth) but were not matched lose existence; confirmed nodes
then become dormant (kept, and can be revived by a later match), tentative ones are deleted.

With collect=True every frame also yields a training sample: the head's inputs plus labels. A detection's label is the
node that holds the most detections of its ground-truth object (or "new" if no node does), so samples collected while
the head itself runs (on-policy) are labelled the same way.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from unified_sg.cues import CUE_NAMES, mask_weight, pair_cues, presence, project, region_feature, unpack
from unified_sg import gpu_ops, vertex_model as vm
from unified_sg.memory import CONFIRM_HITS, CONFIRMED, DORMANT, Memory

TOKEN_PARTS = ("grid", "mask_mean", "text")      # concatenated in this order (grid cells first)
CI = {n: i for i, n in enumerate(CUE_NAMES)}
N_HEAD_CUE = 18                                   # cues the track head was trained on (sig_max came later)
USE_SIG = True                                    # load the SigLIP embeddings when the cache has them
RELOC = dict(scope="dormant", cos=0.8, fit=1.0, size=1.0)   # rule v1 relocation: who may be relocated, and the
                                                              # appearance / aligned-fit / size checks it must pass


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


class EpisodeCache:
    def __init__(self, path: str, parts=TOKEN_PARTS):
        z = np.load(path)
        self.name = path.split("/")[-1].split(".npz")[0]
        self.frames, self.poses, self.depth_q = z["frame"], z["pose"], z["depth_q"]
        self.K, self.Q = z["K"], int(z["Q"])
        self.shape = tuple(int(v) for v in z["mask_q_shape"])
        n = len(z["obj"])
        parts = [p for p in parts if p in z.files]
        self.parts = parts
        tok = np.concatenate([_unit(z[p].reshape(n, -1).astype(np.float32)) for p in parts], 1)
        self.token = _unit(tok).astype(np.float32)
        self.det_frame, self.obj, self.cls = z["det_frame"], z["obj"], z["cls"]
        self.keys = {k: z[k] for k in ["centroid", "extent", "shape", "dense", "mask_q", "box_q", "n_px", "depth_valid"]}
        self.rows = [np.nonzero(self.det_frame == fi)[0] for fi in range(len(self.frames))]
        self.events = json.loads(str(z["events_json"])) if "events_json" in z.files else None
        sp = path.replace(".npz", "_siglip.npy")           # SigLIP embedding per detection (data/siglip_cache.py)
        try:
            self.sig = np.load(sp).astype(np.float32) if USE_SIG else None
        except FileNotFoundError:
            self.sig = None
        fp = path.replace(".npz", "_fmap.npy")             # pooled feature maps for the presence check
        try:
            self.fmap = np.load(fp, mmap_mode="r")
        except FileNotFoundError:
            self.fmap = None

    def det(self, r: int) -> dict:
        d = {k: v[r] for k, v in self.keys.items()}
        d.update(token=self.token[r], obj=int(self.obj[r]), sig=self.sig[r] if self.sig is not None else None)
        return d


def det_geo(dets):
    return np.stack([np.concatenate([np.log(np.maximum(d["extent"], 0.01)), [d["depth_valid"], np.log(d["n_px"]) / 10]])
                     for d in dets]).astype(np.float32)


def mem_geo(nodes, fi, node_vis):
    return np.stack([np.concatenate([np.log(np.maximum(n.extent, 0.01)), [np.log1p(n.hits), np.log1p(fi - n.last_seen)],
                                     np.eye(3)[n.state], [node_vis[j, 1]]]) for j, n in enumerate(nodes)]).astype(np.float32)


def labels_for(dets, nodes):
    """Index of the node holding the most detections of each detection's object, or -1."""
    best = {}
    for j, n in enumerate(nodes):
        g = n.gt
        if g >= 0 and (g not in best or n.gt_votes[g] > nodes[best[g]].gt_votes[g]):
            best[g] = j
    return np.array([best.get(d["obj"], -1) for d in dets])


def solve(logP: np.ndarray, min_p: float = 0.0):
    """Hungarian over [Nd, Nm + Nd]: node j, or "new" (one private column per detection)."""
    Nd, Nm = logP.shape[0] - 1, logP.shape[1] - 1
    cost = np.full((Nd, Nm + Nd), 1e6)
    cost[:, :Nm] = -logP[:Nd, :Nm]
    cost[np.arange(Nd), Nm + np.arange(Nd)] = -logP[:Nd, Nm]
    r, c = linear_sum_assignment(cost)
    out = np.full(Nd, -1)
    for i, j in zip(r, c):
        if j < Nm and np.exp(logP[i, j]) > min_p:
            out[i] = j
    return out


SIG_W = 0.5        # appearance = (1 - SIG_W) x DINO token cos + SIG_W x SigLIP cos (best over each node's banks); with no
                   # SigLIP embeddings the sig column holds the DINO cos, so this is DINO alone


def appearance(E):
    return (1 - SIG_W) * E[..., CI["cos_max"]] + SIG_W * E[..., CI["sig_max"]]


MASK_LOCK = dict(on=False, dt=2, iou=0.5, app=0.5, base=0.6)
"""Rule v1 short-gap lock: a node last seen <= dt frames ago whose last 2D mask overlaps the detection's (IoU >= iou)
and whose appearance agrees (>= app) scores at least base + (1 - base) x IoU, i.e. above any other candidate unless
that one also overlaps. The camera moves little between consecutive frames, so this is BoT-SORT's cue."""


def rule_scores(E, thr, version: int = 1, continuity: float = 0.0):
    """Hand-set score in [0, 1] per pair, as a log matrix with the "new" column at log(thr).

    v0  0.4 projected-vertices-in-mask + 0.35 appearance + 0.25 exp(-dist / 0.3 m); pairs over 1 m apart score 0
        unless the node is dormant.
    v1  same place:  0.3 vertices-in-mask + 0.1 hull IoU + 0.3 appearance + 0.3 exp(-shape fit), allowed when the
                     centroids are within 1 m or the view's points fit on the node's vertex model (relative fit < 1;
                     big objects seen as a sliver have a far-off centroid but fit)
        relocated:   0.45 appearance + 0.3 exp(-aligned shape fit) + 0.25 exp(-size difference), allowed for dormant
                     nodes and nodes mostly out of view (they cannot be "here", so a match means they moved), and
                     only if appearance >= 0.8, aligned fit <= 1 and size difference <= 1 (RELOC)
        a pair takes the larger of the two it is allowed.
    """
    dist = np.expm1(E[..., CI["dist3d"]])
    cos = np.clip(appearance(E), 0, 1)
    dorm = E[..., CI["dormant"]] > 0
    if version == 0:
        s = 0.4 * E[..., CI["proj_in_mask"]] + 0.35 * cos + 0.25 * np.exp(-dist / 0.3)
        s = np.where((dist < 1.0) | dorm, s, 0.0)
    else:
        fit = np.expm1(E[..., CI["shape_fit"]])
        here = (0.3 * E[..., CI["proj_in_mask"]] + 0.1 * E[..., CI["hull_iou"]] + 0.3 * cos + 0.3 * np.exp(-fit))
        here = np.where((dist < 1.0) | (fit < 1.0), here, 0.0)
        relocatable = dorm | (E[..., CI["inview"]] < 0.3) if RELOC["scope"] == "outofview" else dorm
        fal = np.expm1(E[..., CI["shape_fit_al"]])
        ok = (cos >= RELOC["cos"]) & (fal <= RELOC["fit"]) & (E[..., CI["size_diff"]] <= RELOC["size"])
        reloc = np.where(ok, 0.45 * cos + 0.3 * np.exp(-fal) + 0.25 * np.exp(-E[..., CI["size_diff"]]), 0.0)
        s = np.where(relocatable, np.maximum(here, reloc), here)
    if MASK_LOCK["on"]:                # short gap + the same pixels: the node seen there a moment ago (as a 2D tracker)
        dt = np.expm1(E[..., CI["dt"]])
        iou = E[..., CI["last_mask_iou"]]
        lock = (dt <= MASK_LOCK["dt"]) & (iou >= MASK_LOCK["iou"]) & (cos >= MASK_LOCK["app"])
        s = np.where(lock, np.maximum(s, MASK_LOCK["base"] + (1 - MASK_LOCK["base"]) * iou), s)
    if continuity:                     # the node matched in the previous frame keeps a small edge (no flip-flopping
        prev = E[..., CI["dt"]] <= np.log1p(1) + 1e-6        # between two near-equal candidates)
        s = np.where((s > 0) & prev, s + continuity, s)
    Nd, Nm = s.shape
    logP = np.full((Nd + 1, Nm + 1), -1e3)
    logP[:Nd, :Nm] = np.log(np.maximum(s, 1e-9))
    logP[:Nd, Nm] = np.log(thr)
    return logP


U = dict(w_mask=0.25, w_proj=0.2, w_app=0.3, w_geo=0.25, w_size=0.1, w_align=0.3, tau=3.0,
         near_d=0.1, near_d_rel=0.25, near_c=0.25, near_c_rel=0.75, sig=0.03, sig_rel=0.1,
         thr=0.45, thr_free=0.75, app_free=0.72)
"""Rule v2: one score per (detection, node) pair, S = sum w_k r_k c_k / sum w_k r_k over the cues c_k in [0, 1] that can
be measured for the pair (reliability r_k = 0 drops a cue instead of counting it as a miss):
  mask   2D IoU with the node's last mask            r = exp(-(dt - 1) / tau)       (dt = frames since last seen)
  proj   0.75 projected-voxels-in-mask + 0.25 hull IoU  r = min(1, inview / 0.3)  (0 when it is mostly out of frame)
  app    0.5 DINO + 0.5 SigLIP (best over the banks)  r = 1
  geo    exp(-D / sigma), D = mean distance (m) from the view's points to the nearest node points,
         sigma = sig + sig_rel x node size                r = near
  size   exp(-growth): only a view bigger than the node is penalised (a partial view is smaller)   r = 1
  align  exp(-aligned shape fit) (best turn + shift: location-free)                               r = 1 - near
near = D < near_d + near_d_rel x size, or centroid distance < near_c + near_c_rel x size (adaptive to the object's size).
A pair is allowed if near, or if the node is dormant (then scored location-free: app, size, align). Location-free pairs
need S >= thr_free and appearance >= app_free; located pairs S >= thr. Both are compared to the "new" option by shifting
S by its own threshold."""


UCFG = U                  # (relocate() has a local U)


def rule_scores_v2(E, thr0=0.3, cfg=U):
    A = np.clip(appearance(E), 0, 1)
    dt = np.expm1(E[..., CI["dt"]])
    D, diag = E[..., CI["mean_dist"]], E[..., CI["node_diag"]]
    cdist = np.expm1(E[..., CI["dist3d"]])
    near = (D < cfg["near_d"] + cfg["near_d_rel"] * diag) | (cdist < cfg["near_c"] + cfg["near_c_rel"] * diag)
    dorm = E[..., CI["dormant"]] > 0
    r_mask = np.exp(-np.maximum(dt - 1, 0) / cfg["tau"]) * near
    r_proj = np.clip(E[..., CI["inview"]] / 0.3, 0, 1) * near
    proj = 0.75 * E[..., CI["proj_in_mask"]] + 0.25 * E[..., CI["hull_iou"]]
    geo = np.exp(-D / (cfg["sig"] + cfg["sig_rel"] * diag))
    r_geo = near.astype(np.float32)
    r_al = 1.0 - r_geo
    al = np.exp(-np.expm1(E[..., CI["shape_fit_al"]]))
    size = np.where(near, np.exp(-E[..., CI["size_up"]]), np.exp(-E[..., CI["size_diff"]]))
    num = (cfg["w_mask"] * r_mask * E[..., CI["last_mask_iou"]] + cfg["w_proj"] * r_proj * proj + cfg["w_app"] * A
           + cfg["w_geo"] * r_geo * geo + cfg["w_size"] * size + cfg["w_align"] * r_al * al)
    den = cfg["w_mask"] * r_mask + cfg["w_proj"] * r_proj + cfg["w_app"] + cfg["w_geo"] * r_geo + cfg["w_size"] + cfg["w_align"] * r_al
    S = num / den
    allowed = near | (dorm & (A >= cfg["app_free"]))
    thr = np.where(near, cfg["thr"], cfg["thr_free"])
    s = np.where(allowed, np.clip(S - thr + thr0, 0, None), 0.0)       # > thr0 (the "new" option) iff S > its threshold
    Nd, Nm = s.shape
    logP = np.full((Nd + 1, Nm + 1), -1e3)
    logP[:Nd, :Nm] = np.log(np.maximum(s, 1e-9))
    logP[:Nd, Nm] = np.log(thr0)
    return logP


MERGE = dict(cos=0.6, fit=1.0, size=1.0)   # (move sweep 2026-12-07: appearance = DINO + SigLIP)
MERGE_RETRY = 10          # > 0: every this many frames, compare all dormant nodes with tracks born after them
MERGE_MARGIN = 0.03       # merge only if the pair beats each side's next-best candidate by this much


def merge_score(a, b) -> float:
    """Could tracks a (older) and b (newer) be the same object moved? Appearance (best token pair), b's vertex model
    aligned onto a's (turn about the vertical + shift), size. 0 if any check fails."""
    if set(a.seen) & set(b.seen):                 # both matched in one frame: two objects
        return 0.0
    cos = node_app(a, b)
    if cos < MERGE["cos"]:
        return 0.0
    fal = vm.align(b.V[np.linspace(0, len(b.V) - 1, min(len(b.V), 64)).astype(int)], a.V, a.sp)[0]
    size = float(np.abs(np.log(np.maximum(a.extent, 0.01)) - np.log(np.maximum(b.extent, 0.01))).sum())
    if cos < MERGE["cos"] or fal > MERGE["fit"] or size > MERGE["size"]:
        return 0.0
    return 0.45 * cos + 0.3 * np.exp(-fal) + 0.25 * np.exp(-size)


def merge_moved(mem, fi):
    """Track merging for objects moved while out of view, run at the end of each frame:
      - a node that just went dormant (expected here, not here) vs tracks born after it was last seen
      - a node just confirmed vs dormant nodes last seen before it was born
    The best compatible pair is merged: the older identity absorbs the newer track (scene-graph node merge)."""
    gone = {tid for f, tid, ev in mem.events if f == fi and ev == "dormant"}
    if MERGE_RETRY and fi % MERGE_RETRY == 0:     # retry every dormant node, not only on the frame it went dormant
        gone |= {n.tid for n in mem.nodes if n.state == DORMANT}
    fresh = [n for n in mem.nodes if n.state == CONFIRMED and n.hits == CONFIRM_HITS and n.last_seen == fi]
    pairs = []
    for a in [n for n in mem.nodes if n.tid in gone]:
        pairs += [(a, b) for b in mem.nodes if b is not a and b.state != DORMANT and b.born > a.last_seen]
    for b in fresh:
        pairs += [(a, b) for a in mem.nodes if a.state == DORMANT and a.tid not in gone and a.last_seen < b.born]
    scored = sorted(((merge_score(a, b), a, b) for a, b in pairs), key=lambda x: -x[0])
    best = {}                       # per track: its two best scores (a merge needs a clear winner on both sides)
    for sc, a, b in scored:
        for t in (a.tid, b.tid):
            best.setdefault(t, []).append(sc)
    used = set()
    for sc, a, b in scored:
        if sc <= 0 or a.tid in used or b.tid in used:
            continue
        if any(len(best[t]) > 1 and best[t][1] > sc - MERGE_MARGIN for t in (a.tid, b.tid)):
            continue
        mem.merge(a, b, fi)
        used |= {a.tid, b.tid}


PRESENCE = dict(cos=0.5, depth=0.5)   # an undetected node that should be visible is "still there" (no miss) when the
                                      # features in its projected outline match its reference and its vertices sit on
                                      # the observed surface (chosen on validation: checks/presence_sweep.py)


PRES_MAX = 10 ** 9   # the presence check may keep an undetected node for at most this many expected-visible frames in a
                     # row: a thin object taken off a table leaves the table at its depth and similar pooled features,
                     # so an unlimited check keeps a moved object "present" at its old place indefinitely


SAME_PLACE = dict(dist=0.5, rel_dist=0.3, fit=1.0, cos=0.9, size=1.0)


def note_distinct(mem, frame_nodes, shape):
    """Nodes matched in one frame with masks that do not touch are two objects; touching masks may be fragments of one
    object (an over-segmented view), which says nothing."""
    if len(frame_nodes) < 2:
        return
    M = np.stack([cv2.dilate(unpack(mq, shape).astype(np.uint8), np.ones((5, 5), np.uint8)) for _, mq in frame_nodes])
    M = M.reshape(len(M), -1).astype(np.float32)
    touch = (M @ M.T) > 0
    for i in range(len(frame_nodes)):
        for j in range(i + 1, len(frame_nodes)):
            if not touch[i, j]:
                mem.distinct.add(frozenset((frame_nodes[i][0], frame_nodes[j][0])))


SP_V2 = dict(cos=0.8, dist=0.5, dist_rel=0.5, size=1.5, fit=1.5)   # same-place merge on DINO + SigLIP, size-adaptive distance; None = old rule


def node_app(a, b):
    """Appearance of two nodes: best DINO pair and best SigLIP pair over their banks, averaged."""
    c = float((np.stack(a.bank) @ np.stack(b.bank).T).max())
    if a.sbank and b.sbank:
        c = (1 - SIG_W) * c + SIG_W * float((np.stack(a.sbank) @ np.stack(b.sbank).T).max())
    return c


def same_place_merge(mem, fi, cfg=SAME_PLACE):
    """Two active nodes on one object (a split, often from an over-segmented view): close relative to their size, vertex
    models overlap both ways, alike in appearance and size, and never seen in one frame with separate masks. The older
    identity absorbs the newer. Run at the end of a frame, for nodes matched in it."""
    act = [n for n in mem.nodes if n.state != DORMANT]
    fresh = [n for n in act if n.last_seen == fi]
    used = set()
    for b in sorted(fresh, key=lambda n: -n.born):
        if b.tid in used:
            continue
        best = None
        for a in act:
            if a is b or a.tid in used or a.born > b.born:
                continue
            if frozenset((a.tid, b.tid)) in mem.distinct:
                continue
            d = np.linalg.norm(a.centroid - b.centroid)
            if not SP_V2 and (d > cfg["dist"] or d > cfg["rel_dist"] * max(np.linalg.norm(a.extent), np.linalg.norm(b.extent))):
                continue
            if SP_V2:                                # DINO + SigLIP appearance, size-relative distance
                size = max(np.linalg.norm(a.extent), np.linalg.norm(b.extent))
                if d > max(SP_V2["dist"], SP_V2["dist_rel"] * size):
                    continue
                if node_app(a, b) < SP_V2["cos"]:
                    continue
            elif float(a.token @ b.token) < cfg["cos"]:
                continue
            if np.abs(np.log(np.maximum(a.extent, 0.01)) - np.log(np.maximum(b.extent, 0.01))).sum() > \
                    (SP_V2 or cfg)["size"]:
                continue
            f = max(vm.fit(a.V, b.V, b.sp), vm.fit(b.V, a.V, a.sp))
            if f <= (SP_V2 or cfg)["fit"] and (best is None or f < best[0]):
                best = (f, a)
        if best is not None:
            mem.merge(best[1], b, fi)
            used |= {best[1].tid, b.tid}


RULE_V2 = False          # set by run(rule_version=2): relocation scored with rule v2's location-free form
RELOC2 = dict(on=True, app=0.72, app_out=9.0, fit=1.5, size=1.5, top=8)
"""Second pass for detections left unmatched by the first assignment: were they a known object that moved? Candidates
are confirmed or dormant nodes left unmatched in this frame, except those the presence check still sees at their place:
  dormant, or in view where it should be visible but not there  -> appearance >= app      (its place is empty)
  out of view / hidden                                          -> appearance >= app_out  (no evidence it left)
and in both cases aligned shape fit <= fit and size difference <= size. Score as rule v1's relocation; Hungarian."""


def relocate(E, assign, dets, nodes, nv, cam, fmap, cfg=RELOC2):
    U = np.nonzero(assign < 0)[0]
    taken = set(assign[assign >= 0].tolist())
    C = [j for j, n in enumerate(nodes) if j not in taken and n.state != 0]
    if not len(U) or not C:
        return assign
    need = np.zeros(len(nodes))
    for j in C:
        n = nodes[j]
        if n.state == DORMANT:
            need[j] = cfg["app"]
        elif should_be_visible(n, nv[j, 0], nv[j, 1]):
            if fmap is not None:
                cos, on = presence(n, *cam[:5], fmap)
                if cos >= PRESENCE["cos"] and on >= PRESENCE["depth"]:
                    continue                                        # still there: not a candidate
            need[j] = cfg["app"]
        else:
            need[j] = cfg["app_out"]
    C = [j for j in C if need[j] > 0]
    if not C:
        return assign
    app = appearance(E)
    pairs = [(i, j) for i in U for j in sorted(C, key=lambda j: -app[i, j])[:cfg["top"]] if app[i, j] >= need[j]]
    if not pairs:
        return assign
    ii, jj = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    P = np.stack([dets[i]["dense"][:64] for i in ii])
    fal, _ = gpu_ops.align_batch(P, vm.pad_stack([nodes[j].V for j in jj]), np.array([nodes[j].sp for j in jj], np.float32))
    size = E[ii, jj, CI["size_diff"]]
    ok = (fal <= cfg["fit"]) & (size <= cfg["size"])
    if not ok.any():
        return assign
    cost = np.full((len(U), len(nodes)), 1e6)
    ui = {i: k for k, i in enumerate(U)}
    for i, j, f, sz, g in zip(ii, jj, fal, size, ok):
        if g:
            if RULE_V2:                              # the location-free form of rule v2's score
                S = (UCFG["w_app"] * app[i, j] + UCFG["w_align"] * np.exp(-f) + UCFG["w_size"] * np.exp(-sz)) / \
                    (UCFG["w_app"] + UCFG["w_align"] + UCFG["w_size"])
                if S >= UCFG["thr_free"]:
                    cost[ui[i], j] = -S
            else:
                cost[ui[i], j] = -(0.45 * app[i, j] + 0.3 * np.exp(-f) + 0.25 * np.exp(-sz))
    r, c = linear_sum_assignment(cost)
    out = assign.copy()
    for a_, b_ in zip(r, c):
        if cost[a_, b_] < 1e5:
            out[U[a_]] = b_
    return out


def should_be_visible(node, inview, visible):
    """At least 30 % of the vertices in view, at least half of those (and 25 % of all) not hidden."""
    return inview >= 0.3 and visible >= max(0.5 * inview, 0.25)


@torch.no_grad()
def _head_logP(head, dets, nodes, E, nv, fi, device):
    t = lambda a: torch.from_numpy(a).to(device)
    mt = np.stack([n.token for n in nodes]) if nodes else np.zeros((0, dets[0]["token"].shape[0]), np.float32)
    mg = mem_geo(nodes, fi, nv) if nodes else np.zeros((0, 9), np.float32)
    return head(t(np.stack([d["token"] for d in dets])), t(det_geo(dets)), t(mt.astype(np.float32)), t(mg),
                t(E[..., :N_HEAD_CUE])).float().cpu().numpy()


def gate_mask(E, max_dist=1.0):
    """Pairs a detection may match: node within max_dist metres, or the view's points fit on its vertex model
    (relative fit < 1), or dormant (location-free revival)."""
    return ((np.expm1(E[..., CI["dist3d"]]) < max_dist) | (np.expm1(E[..., CI["shape_fit"]]) < 1.0)
            | (E[..., CI["dormant"]] > 0))


def run(ep: EpisodeCache, mode: str = "head", head=None, device="cuda", rule_thr: float = 0.45, min_p: float = 0.0,
        collect: bool = False, gate: float | None = None, n_vert: int | str = "vox512", rule_version: int = 1,
        merge: bool = False, presence_check: dict | None = None, p_gt: float = 0.0, rng=None,
        continuity: float = 0.0, same_place: bool = False, snapshots: list | None = None, shape_v2: bool = False,
        solid: bool = False, frame_hook=None):
    """presence_check: dict(cos, depth) turns the presence check on (needs the cache's pooled feature maps).
    p_gt (mode "head" with collect): per frame, use the ground-truth assignment with this probability (scheduled
    sampling: the memory mixes the head's own decisions with correct ones).
    n_vert: K, "adaptive" or "voxM" (memory.Memory). solid: carved solid per node (low-poly shapes).
    frame_hook(fi, mem): called after every frame (e.g. snapshots of shapes for a video)."""
    global RULE_V2
    RULE_V2 = rule_version == 2
    mem = Memory(n_vert=n_vert, shape_v2=shape_v2, solid=solid)
    use_pres = presence_check is not None and ep.fmap is not None
    rng = rng or np.random.default_rng(0)
    pred = np.full(len(ep.obj), -1)
    samples = []
    for fi in range(len(ep.frames)):
        rows = ep.rows[fi]
        cam = (ep.poses[fi], ep.K, ep.depth_q[fi], ep.Q, ep.shape)
        dets = [ep.det(r) for r in rows]
        if dets:                              # cover candidates of all detections at once (GPU when enabled)
            for d, ok in zip(dets, gpu_ops.dense_points_batch(np.stack([d["dense"] for d in dets]))):
                d["cover_ok"] = ok
        if use_pres:
            fm = ep.fmap[fi]
            for d in dets:
                d["pref"] = region_feature(fm, mask_weight(unpack(d["mask_q"], ep.shape), fm.shape[0]))
        nodes = list(mem.nodes)
        E, nv = pair_cues(dets, nodes, fi, ep.poses[fi], ep.K, ep.depth_q[fi], ep.Q, ep.shape) if dets else \
            (np.zeros((0, len(nodes), len(CUE_NAMES)), np.float32), None)
        if nv is None and nodes:
            nv = np.array([[p[2], p[3]] for p in project(nodes, ep.poses[fi], ep.K, ep.depth_q[fi], ep.Q, ep.shape)])
        if dets:
            lab = labels_for(dets, nodes)
            if collect:
                samples.append(dict(det_tok=np.stack([d["token"] for d in dets]), det_geo=det_geo(dets),
                                    mem_tok=np.stack([n.token for n in nodes]) if nodes else None,
                                    mem_geo=mem_geo(nodes, fi, nv) if nodes else None, cue=E[..., :N_HEAD_CUE], label=lab))
            if mode == "gt":
                assign = lab
            elif mode == "rule":
                assign = solve(rule_scores_v2(E, rule_thr) if rule_version == 2 else
                               rule_scores(E, rule_thr, rule_version, continuity))
                if RELOC2["on"] and nodes:
                    assign = relocate(E, assign, dets, nodes, nv, cam, ep.fmap[fi] if use_pres else None)
            else:
                logP = _head_logP(head, dets, nodes, E, nv, fi, device)
                if gate is not None and nodes:
                    logP[:-1, :-1] = np.where(gate_mask(E, gate), logP[:-1, :-1], -1e3)
                assign = solve(logP, min_p)
                if collect and p_gt > 0 and rng.random() < p_gt:
                    assign = lab
        else:
            assign = np.zeros(0, int)
        matched = set()
        for i, (r, d) in enumerate(zip(rows, dets)):
            j = assign[i]
            if j >= 0 and nodes[j].tid not in matched:
                n = nodes[j]
                mem.update(n, d, fi, cam)
            else:
                n = mem.new(d, fi, cam)
            matched.add(n.tid)
            pred[r] = n.tid
        for j, n in enumerate(nodes):
            if n.tid in matched or n.state == DORMANT:
                continue
            if should_be_visible(n, nv[j, 0], nv[j, 1]):
                if use_pres:
                    cos, on = presence(n, *cam[:5], ep.fmap[fi])
                    if cos >= presence_check["cos"] and on >= presence_check["depth"] and n.pres_run < PRES_MAX:
                        n.present += 1
                        n.pres_run += 1
                        continue
                mem.miss(n, fi)
        if merge and mode != "gt":
            merge_moved(mem, fi)
        if same_place and mode != "gt":
            note_distinct(mem, [(n.tid, n.mask_q) for n in mem.nodes if n.last_seen == fi], ep.shape)
            same_place_merge(mem, fi)
        if snapshots is not None:             # every node's vertex model after this frame (for the mesh video)
            snapshots.append({n.tid: (n.V.copy(), int(n.state), n.last_seen == fi, n.hits) for n in mem.nodes})
        if frame_hook is not None:
            frame_hook(fi, mem)
    if mem.alias:      # merged tracks carry the older identity (the scene graph keeps one node per object)
        pred = np.array([mem.resolve(int(t)) for t in pred])
    return pred, mem, samples
