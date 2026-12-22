"""Streaming inference: frames in, a relation graph out.

    from sgn.relations.infer import RelateAnything3D
    rel = RelateAnything3D(head="ra3d_stage2_3d.pt")              # loads RelateAnything + the head + DINOv3
    for rgb, depth, c2w, masks, ids in stream:                      # masks [N, H, W] bool, ids: stable object ids
        rel.frame(rgb, masks, ids, depth=depth, K=K, c2w=c2w)       # depth (m) + pose: 3D cues and floor / walls
    for s, r, o in rel.graph():                                     # e.g. (12, "on", 3), (7, "mounted_on", 1000002)
        ...

The world frame must be gravity-aligned (z up), as a SLAM map after gravity alignment is. Object ids must be stable
over frames (a tracker's); ids from 1_000_000 up are reserved for floor (1_000_000), ceiling (1_000_001) and wall
planes (sgn.relations.structure).

With a tracker that already runs DINOv3 and keeps a 3D map, pass fmap= (its [42, 42, 384] feature map) and
points= ({id: [n, 3] world points}): relations then cost only the head and the cues.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from . import model as ra_model
from .geometry3d import K as K18, K3, pair_features, summarize
from .graph import edges, pooled
from .regions import encode, select
from .structure import DS, FLOOR, Structure, VoxelPoints, structure_name, world_grid
from .vocab import ORIGINAL_VOCAB, PHRASES

# Edge thresholds chosen on the 3RScan validation scans (RelateAnything3D: ra3d.eval.thresholds) for the released heads.
THRESHOLDS = {
    "stage2_3d": {"on": 0.77, "in": 0.85, "mounted_on": 0.96, "near": 0.93},
    "original": {"on": 0.23, "in": 0.49, "mounted_on": 0.29, "near": 0.24},
}
QUERY_PTS = 1000           # points per object in the cue queries (summaries use up to 3000)
REFRESH = 10               # an object's summary is rebuilt when its points changed and it is this many frames old


class Cues:
    """3D cues of the pairs the head samples, from the objects' current points; summaries are cached."""

    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.store = {}
        self.ms = 0.0

    def set_frame(self, fi: int, ids: np.ndarray, points: dict, floor_z: float):
        self.fi, self.ids, self.points, self.floor_z = fi, ids, points, floor_z

    def _obj(self, k: int):
        from scipy.spatial import cKDTree
        i = int(self.ids[k])
        p = self.points.get(i)
        n = 0 if p is None else len(p)
        old = self.store.get(i)
        if old is not None and (old[1] == n or self.fi - old[0] < REFRESH):
            return old[2]
        val = None
        if n >= 10:
            q = np.asarray(p, np.float64).copy()
            q[:, 2] -= self.floor_z
            o = summarize(q, self.rng)
            if len(o["p"]) > QUERY_PTS:
                o["p"] = o["p"][self.rng.permutation(len(o["p"]))[:QUERY_PTS]]
            val = (o, cKDTree(o["p"]))
        self.store[i] = (self.fi, n, val)
        return val

    def __call__(self, sub: np.ndarray, obj: np.ndarray) -> np.ndarray:
        t = time.perf_counter()
        f = np.zeros((len(sub), K3), np.float32)
        N = len(self.ids)
        for r, (s, o) in enumerate(zip(sub, obj)):
            if s >= N or o >= N or s == o:
                continue
            a, b = self._obj(int(s)), self._obj(int(o))
            if a is not None and b is not None:
                f[r, :K18] = pair_features(a[0], b[0], b[1])
                f[r, -1] = 1.0
        self.ms += 1000 * (time.perf_counter() - t)
        return f


class RelateAnything3D:
    """head: a RelateAnything3D checkpoint (None: RelateAnything's released model, 2D only).
    structure: add floor / ceiling / wall regions from depth. floor_z: floor height (estimated when None)."""

    def __init__(self, head: str | Path | None = None, vocab=None, device: str = "cuda", structure: bool = True,
                 floor_z: float | None = None, ceil_z: float | None = None, thresholds: dict | None = None,
                 backbone=None):
        self.device = device
        vocab = vocab or (PHRASES if head is not None else ORIGINAL_VOCAB)
        self.ra = ra_model.load(vocab, head=head, device=device)
        self.vocab = list(vocab)
        self.use3d = hasattr(self.ra.model, "geo3d")
        self.dinov3 = hasattr(self.ra.model, "feat_adapter")      # trained on Meta's DINOv3 map
        self._backbone = backbone
        self.thresholds = thresholds or THRESHOLDS["stage2_3d" if self.use3d else "original"]
        self.structure = Structure(floor_z, ceil_z) if structure else None
        self._floor_z = floor_z
        self.points = VoxelPoints()
        self.cues = Cues()
        self.reset_records()

    # ---------------------------------------------------------------------------------------------------- state
    def reset_records(self):
        self.records = {"frame": [], "sub": [], "obj": [], "scores": []}
        self.fi = 0

    @property
    def backbone(self):
        if self._backbone is None and self.dinov3:
            from .backbone import DinoV3
            self._backbone = DinoV3(device=self.device)
        return self._backbone

    @property
    def floor_z(self) -> float:
        if self._floor_z is not None:
            return self._floor_z
        if self.structure is not None and self.structure.floor_z is not None:
            return self.structure.floor_z
        return 0.0

    # ---------------------------------------------------------------------------------------------------- frame
    @torch.no_grad()
    def frame(self, rgb: np.ndarray | None, masks, ids, depth: np.ndarray | None = None, K: np.ndarray | None = None,
              c2w: np.ndarray | None = None, points: dict | None = None, fmap: torch.Tensor | None = None) -> dict:
        """Score the object pairs of one frame. rgb: H x W x 3 uint8 RGB (may be None with fmap); masks: [N, H, W]
        bool; ids: [N] ints;
        depth (metres) + K + c2w: object points and structure regions; points: {id: world points} from your own
        3D map instead; fmap: a precomputed DINOv3 map. Returns this frame's {"sub", "obj", "scores", "ids"}."""
        masks = [np.asarray(m, bool) for m in masks]
        H, W = rgb.shape[:2] if rgb is not None else masks[0].shape if masks else depth.shape
        ids = [int(i) for i in ids]
        reg_ids, reg_masks = list(ids), list(masks)
        self.last_regions = {}                       # this frame's structure masks (full resolution), for display
        if depth is not None and K is not None and c2w is not None:
            if points is None:
                self._add_object_points(depth, K, c2w, masks, ids)
            if self.structure is not None:
                covered = np.any(masks, 0) if masks else None
                for sid, m in self.structure.frame(depth, K, c2w, covered).items():
                    full = np.zeros((H, W), bool)
                    up = np.kron(m, np.ones((DS, DS), bool))[:H, :W]
                    full[:up.shape[0], :up.shape[1]] = up
                    reg_ids.append(sid)
                    reg_masks.append(full)
                    self.last_regions[sid] = full
        kid, kmasks, boxes = select(np.asarray(reg_ids), reg_masks)
        out = {"sub": np.zeros(0, int), "obj": np.zeros(0, int), "scores": np.zeros((0, len(self.vocab))), "ids": kid}
        if len(kid) >= 2:
            batch = encode(kmasks, boxes, self.device)
            batch["precomputed_features"] = self._features(rgb, fmap)
            cues = None
            if self.use3d:
                pts = dict(self.points.pts if points is None else points)
                if self.structure is not None:
                    pts.update(self.structure.points.pts)
                self.cues.set_frame(self.fi, kid, pts, self.floor_z)
                cues = self.cues
            res = ra_model.run(self.ra.model, batch, cues=cues)
            sc = self.ra.contract.scores(res["logits"][0].float(), res["pair_logits"][0].float()).cpu().numpy()
            s, o = res["sub_idx"][0].cpu().numpy(), res["obj_idx"][0].cpu().numpy()
            N = len(kid)
            keep = res["valid_mask"][0].cpu().numpy().astype(bool) & (s < N) & (o < N) & (s != o)
            out.update(sub=kid[s[keep]], obj=kid[o[keep]], scores=sc[keep].astype(np.float16))
            for k in ("sub", "obj", "scores"):
                self.records[k].append(out[k])
            self.records["frame"].append(np.full(int(keep.sum()), self.fi))
        self.fi += 1
        return out

    def _features(self, rgb, fmap):
        if self.dinov3:
            f = fmap if fmap is not None else self.backbone.feature_map(rgb)
            return f[None].float().to(self.device)
        import cv2
        bb = self.ra.model.backbone
        img, _, _ = self.ra._to_chw(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), self.ra.img_size)
        return bb.extract(bb.preprocess(img.to(self.device))).float()

    def _add_object_points(self, depth, K, c2w, masks, ids, ds: int = 2):
        P, valid = world_grid(depth, K, c2w, ds)
        for i, m in zip(ids, masks):
            sel = m[ds // 2::ds, ds // 2::ds][:P.shape[0], :P.shape[1]] & valid
            if sel.sum() >= 10:
                p = P[sel]
                d = np.linalg.norm(p - np.median(p, 0), axis=1)           # drop mask-edge points behind the object
                self.points.add(i, p[d <= np.percentile(d, 95) + 0.05])

    # ---------------------------------------------------------------------------------------------------- graph
    def pooled(self, resolve=None) -> dict:
        """{(s, o): {relation: score}} over every frame so far. resolve: id -> current id (a tracker's merges)."""
        r = self.records
        if not r["sub"]:
            return {}
        sub, obj = np.concatenate(r["sub"]), np.concatenate(r["obj"])
        if resolve is not None:
            fix = np.vectorize(lambda i: i if structure_name(int(i)) else resolve(int(i)), otypes=[np.int64])
            sub, obj = fix(sub), fix(obj)
        return pooled(sub, obj, np.concatenate(r["scores"]), self.vocab)

    def graph(self, thresholds: dict | None = None, structure_subjects: bool = False, resolve=None) -> set:
        """{(subject id, relation, object id)} over every frame so far (relations: on, in, near, mounted_on).
        Floor / ceiling / wall are objects of relations only, unless structure_subjects. resolve: as pooled()."""
        e = edges(self.pooled(resolve), thresholds or self.thresholds)
        return e if structure_subjects else {x for x in e if structure_name(x[0]) is None}

    @staticmethod
    def name(i: int, labels: dict | None = None) -> str:
        """Display name: floor / ceiling / wall for structure ids, labels[i] or the id otherwise."""
        return structure_name(i) or (labels or {}).get(i, str(i))


__all__ = ["RelateAnything3D", "THRESHOLDS", "FLOOR"]
