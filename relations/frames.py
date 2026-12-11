"""Cached frames (relations/features.py output) as model inputs, and the 3DSSG targets per frame."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

from relations.vocab import INDEX


class Scan:
    def __init__(self, sdir: Path, feats: str = "feats.npy", use3d: bool = False):
        self.dir = sdir
        self.p3 = None
        if use3d:                    # relations/geometry3d.py: 3D cues of every ordered object pair
            z = np.load(sdir / "pair3d.npz")
            self.p3 = ({int(i): k for k, i in enumerate(z["ids"])}, z["feat"].astype(np.float32))
        self.meta = json.loads((sdir / "meta.json").read_text())
        r = np.load(sdir / "regions.npz")
        self.n = r["n"]
        self.start = np.concatenate([[0], np.cumsum(self.n)])
        self.oids, self.boxes, self.cov, self.fill, self.wh = r["oids"], r["boxes"], r["cov"], r["fill"], r["wh"]
        self.feats_path = sdir / feats     # opened per read: a thousand scans held open exhaust the file limit
        # 3DSSG relations in the vocabulary: (sub id, obj id) -> {predicate index}
        self.gt = {}
        for s, o, p in self.meta["gt"]:
            if p in INDEX and s != o:
                self.gt.setdefault((int(s), int(o)), set()).add(INDEX[p])

    def __len__(self):
        return len(self.n)

    def frame(self, f: int) -> dict:
        a, b = self.start[f], self.start[f + 1]
        W, H = self.wh[f]
        xyxy = self.boxes[a:b].copy()
        xyxy[:, [0, 2]] /= W
        xyxy[:, [1, 3]] /= H
        cxcywh = np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2,
                           xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]], -1).astype(np.float32)
        fr = {"feat": np.array(np.load(self.feats_path, mmap_mode="r")[f]), "boxes": cxcywh, "cov": self.cov[a:b], "fill": self.fill[a:b],
              "oids": self.oids[a:b]}
        if self.p3 is not None:
            fr["p3"] = self.pair3d(fr["oids"])
        return fr

    def pair3d(self, oids: np.ndarray) -> np.ndarray:
        """[N, N, 19]: the 3D cues of every ordered region pair, plus a flag that they exist (both
        objects have points, and they are different objects)."""
        index, feat = self.p3
        k = np.array([index.get(int(o), -1) for o in oids])
        N = len(oids)
        out = np.zeros((N, N, feat.shape[-1] + 1), np.float32)
        ok = (k[:, None] >= 0) & (k[None, :] >= 0) & ~np.eye(N, dtype=bool)
        ii, jj = np.nonzero(ok)
        out[ii, jj, :-1] = feat[k[ii], k[jj]]
        out[ii, jj, -1] = 1.0
        return out

    def targets(self, oids: np.ndarray) -> np.ndarray:
        """[R, 3] (subject slot, object slot, predicate) for the labelled pairs among the frame's regions."""
        slot = {int(o): i for i, o in enumerate(oids)}
        rel = [(slot[s], slot[o], p) for (s, o), ps in self.gt.items() if s in slot and o in slot for p in ps]
        return np.asarray(rel, np.int64).reshape(-1, 3)


class TrainFrames(torch.utils.data.Dataset):
    """Frames with at least one labelled pair. Augmentation: horizontal flip of the feature map, boxes
    and rasters (no 3DSSG predicate in the vocabulary is left / right)."""

    def __init__(self, scans: list[Scan], flip: bool = True):
        self.scans, self.flip = scans, flip
        self.items = [(i, f) for i, s in enumerate(scans) for f in range(len(s))
                      if s.n[f] >= 2 and len(s.targets(s.oids[s.start[f]:s.start[f + 1]]))]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        s = self.scans[self.items[k][0]]
        fr = s.frame(self.items[k][1])
        fr["rel"] = s.targets(fr["oids"])
        if self.flip and random.random() < 0.5:
            fr["feat"] = fr["feat"][:, ::-1].copy()
            fr["cov"] = fr["cov"][:, :, ::-1].copy()
            fr["boxes"][:, 0] = 1.0 - fr["boxes"][:, 0]
        return fr


def collate(frames: list[dict], device) -> dict:
    """Pad to the largest region count: the inputs of RelSGG.forward."""
    B, N = len(frames), max(len(f["boxes"]) for f in frames)
    g = frames[0]["cov"].shape[-1] if len(frames[0]["cov"]) else 32
    boxes = torch.zeros(B, N, 4)
    cov = torch.zeros(B, N, g, g)
    fill = torch.ones(B, N)
    for b, f in enumerate(frames):
        n = len(f["boxes"])
        boxes[b, :n] = torch.from_numpy(f["boxes"])
        cov[b, :n] = torch.from_numpy(f["cov"].astype(np.float32))
        fill[b, :n] = torch.from_numpy(f["fill"].astype(np.float32))
    out = {"precomputed_features": torch.from_numpy(np.stack([f["feat"] for f in frames])).to(device).float(),
           "boxes": boxes.to(device), "cov": cov.to(device), "fill": fill.to(device),
           "box_counts": torch.tensor([len(f["boxes"]) for f in frames], device=device)}
    if "p3" in frames[0]:
        p3 = torch.zeros(B, N, N, frames[0]["p3"].shape[-1])
        for b, f in enumerate(frames):
            n = len(f["boxes"])
            p3[b, :n, :n] = torch.from_numpy(f["p3"])
        out["pair3d"] = p3.to(device)
    if "rel" in frames[0]:
        out["targets"] = [{"relations": torch.from_numpy(f["rel"]).to(device)} for f in frames]
    return out
