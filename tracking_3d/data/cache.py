"""Detection cache: the tracker's inputs for a whole sequence, saved once and replayed many times.

Feature extraction (DINOv3, SigLIP, lifting) costs far more than tracking, so evaluation and parameter sweeps read the
cache instead. One sequence = three files:
  <name>.npz          per frame: frame number, pose, depth at 1/q; per detection: frame index, ground-truth id,
                      class, DINOv3 tokens (grid [16, d], mask_mean [d]), centroid, extent, dense points, mask and box
                      at 1/q; K, H, W, q, mask shape, stride
  <name>_siglip.npy   SigLIP embedding per detection [n, 1152]
  <name>_fmap.npy     pooled image features per frame [n_frames, G, G, d] (presence check)

The format is the one the unified_sg experiments used, so their caches (outputs/unified_sg/cache) are read as they are.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

from ..structures import Detection, Frame
from .sources import file_name

TOKEN_PARTS = ("grid", "mask_mean", "text")     # concatenated in this order; each part and the whole unit-normalised


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def object_token(parts: dict) -> np.ndarray:
    """DINOv3 object token(s) from their parts: unit(concat(unit(grid), unit(mask_mean)[, unit(text)]))."""
    n = len(next(iter(parts.values())))
    tok = np.concatenate([_unit(np.asarray(parts[p]).reshape(n, -1).astype(np.float32))
                          for p in TOKEN_PARTS if p in parts], 1)
    return _unit(tok).astype(np.float32)


def find(cache_dir: str, name: str, tag: str = "dinov3-vits16plus_672") -> str:
    """Cache file of a sequence (any stride)."""
    hits = sorted(glob.glob(f"{cache_dir}/{file_name(name)}_{tag}.npz")
                  or glob.glob(f"{cache_dir}/{file_name(name)}_{tag}_s*.npz"))
    if not hits:
        raise FileNotFoundError(f"no cache for {name} ({tag}) in {cache_dir}")
    return hits[0]


class CachedSequence:
    """A cached sequence as Frames and Detections (Frame.index = position in the cache)."""

    def __init__(self, path: str):
        z = np.load(path)
        self.path = path
        self.frames = z["frame"]                        # source frame numbers
        self.poses, self.depth_q, self.K, self.q = z["pose"], z["depth_q"], z["K"], int(z["Q"])
        self.det_frame, self.gt_id = z["det_frame"], z["obj"]
        self.cls = z["cls"]
        self.events = json.loads(str(z["events_json"])) if "events_json" in z.files else None
        self.token = object_token({p: z[p] for p in TOKEN_PARTS if p in z.files})
        self._keys = {k: z[k] for k in ["centroid", "extent", "dense", "mask_q", "box_q"]}
        sp = Path(path.replace(".npz", "_siglip.npy"))
        self.sig = np.load(sp).astype(np.float32) if sp.exists() else None
        fp = Path(path.replace(".npz", "_fmap.npy"))
        self.fmap = np.load(fp, mmap_mode="r") if fp.exists() else None
        self.rows = [np.nonzero(self.det_frame == fi)[0] for fi in range(len(self.frames))]

    def __len__(self) -> int:
        return len(self.frames)

    def frame(self, fi: int) -> Frame:
        return Frame(index=fi, c2w=self.poses[fi], K=self.K, depth_q=self.depth_q[fi], q=self.q,
                     fmap=self.fmap[fi] if self.fmap is not None else None)

    def detection(self, r: int) -> Detection:
        k = self._keys
        return Detection(token=self.token[r], sig=self.sig[r] if self.sig is not None else None,
                         centroid=k["centroid"][r], extent=k["extent"][r], dense=k["dense"][r],
                         mask_q=k["mask_q"][r], box_q=k["box_q"][r], gt_id=int(self.gt_id[r]))

    def __iter__(self):
        """(Frame, [Detection], cache rows) per frame."""
        for fi in range(len(self.frames)):
            rows = self.rows[fi]
            yield self.frame(fi), [self.detection(r) for r in rows], rows


class CacheWriter:
    """Collects extract.FrameRecord outputs and writes the three files."""

    def __init__(self):
        self.F = {k: [] for k in ["frame", "pose", "depth_q"]}
        self.D = {k: [] for k in ["det_frame", "obj", "cls", "grid", "mask_mean", "centroid", "extent", "dense",
                                  "mask_q", "box_q"]}
        self.sig, self.fmaps = [], []

    def add(self, source_frame: int, frame: Frame, dets: list[Detection], parts: dict, classes: list[str]) -> None:
        fi = len(self.F["frame"])
        self.F["frame"].append(source_frame)
        self.F["pose"].append(frame.c2w.astype(np.float32))
        self.F["depth_q"].append(frame.depth_q)
        self.fmaps.append(frame.fmap)
        for i, d in enumerate(dets):
            self.D["det_frame"].append(fi); self.D["obj"].append(d.gt_id); self.D["cls"].append(classes[i])
            self.D["grid"].append(parts["grid"][i]); self.D["mask_mean"].append(parts["mask_mean"][i])
            for k in ["centroid", "extent", "dense", "mask_q", "box_q"]:
                self.D[k].append(getattr(d, k))
            self.sig.append(d.sig)

    def save(self, path: str, K: np.ndarray, H: int, W: int, q: int, stride: int, events: list | None) -> None:
        out = {k: np.stack(v) for k, v in self.F.items()}
        out.update({k: np.asarray(v) if k in ("det_frame", "obj", "cls") else np.stack(v).astype(
            np.float16 if k in ("grid", "mask_mean") else (np.uint8 if k == "mask_q" else np.float32))
            for k, v in self.D.items() if v})
        out.update(K=K.astype(np.float32), H=H, W=W, Q=q, stride=stride, mask_q_shape=np.array([H // q, W // q]),
                   events_json=json.dumps(events or []))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **out)
        if self.sig and self.sig[0] is not None:
            np.save(path.replace(".npz", "_siglip.npy"), np.stack(self.sig).astype(np.float16))
        if self.fmaps and self.fmaps[0] is not None:
            np.save(path.replace(".npz", "_fmap.npy"), np.stack(self.fmaps).astype(np.float16))
