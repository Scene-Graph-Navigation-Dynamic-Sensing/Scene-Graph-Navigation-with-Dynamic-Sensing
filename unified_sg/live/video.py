"""A recorded video (prepared by prep_video.py) as an episode, with Mask2Former masks instead of ground truth.

Directory layout: rgb/NNNNNN.jpg, depth/NNNNNN.npy (metres, float16), K.npy, poses.npy (camera-to-world for every
source frame, z up, OpenCV axes), frames.json (the kept source frames), masks.npz (from `segment`).

Mask2Former Swin-L ADE20K panoptic, as the repository's panoptic front end: stuff classes are dropped, each remaining
segment is a detection. There is no ground truth: a detection's "object id" is its own running index (unique), and its
class is the ADE label (used for display only, never for matching).

python -m unified_sg.live.video segment outputs/unified_sg/video/test_mp4
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ADE_DROP = {"wall", "floor", "ceiling", "building", "sky", "tree", "road", "grass", "sidewalk", "earth", "mountain",
            "water", "sea", "field", "sand", "river", "hill", "land", "skyscraper", "path", "runway", "dirt track",
            "lake", "waterfall", "house", "hovel", "tower", "bridge", "pier",
            # structure that the house ground truth also leaves out of the countable objects
            "windowpane", "door", "double door", "screen door", "rug", "curtain", "blind", "stairs", "stairway", "step",
            "railing", "bannister", "column", "fireplace"}
MODEL = "facebook/mask2former-swin-large-ade-panoptic"


class VideoEpisode:
    def __init__(self, path: str, masks: str = "masks"):
        """masks: which mask file to use (masks = Mask2Former, masks_yoloe_sam2 = YOLOE-pf + SAM2)."""
        self.path = Path(path)
        self.mask_file = masks
        self.meta = json.load(open(self.path / "frames.json"))
        self.srcs = [f["src"] for f in self.meta["frames"]]
        self.K = np.load(self.path / "K.npy").astype(np.float64)
        self._poses = np.load(self.path / "poses.npy")
        self.H, self.W = cv2.imread(str(self.path / "rgb" / f"{self.srcs[0]:06d}.jpg")).shape[:2]
        self.n_frames = len(self.srcs)
        self.name = f"video:{self.path.name}" + ("" if masks == "masks" else "@" + masks.replace("masks_", ""))
        self.events = []
        self._masks = None

    def pass_of(self, i):
        return 0

    def rgb(self, i):
        return cv2.cvtColor(cv2.imread(str(self.path / "rgb" / f"{self.srcs[i]:06d}.jpg")), cv2.COLOR_BGR2RGB)

    def depth(self, i):
        return np.load(self.path / "depth" / f"{self.srcs[i]:06d}.npy").astype(np.float32)

    def pose(self, i):
        return self._poses[self.srcs[i]].astype(np.float64)

    def _load_masks(self):
        if self._masks is None:
            z = np.load(self.path / f"{self.mask_file}.npz", allow_pickle=True)
            self._masks = dict(frame=z["frame"], bits=z["bits"], label=z["label"], score=z["score"])
            self._rows = [np.nonzero(self._masks["frame"] == i)[0] for i in range(self.n_frames)]
        return self._masks

    def nodes(self, i):
        m = self._load_masks()
        return {int(r): {"class": str(m["label"][r]), "kind": "countable"} for r in self._rows[i]}

    def object_masks(self, i, kinds=("countable",), min_px: int = 300):
        """Masks of frame i. Per-box masks (YOLOE + SAM2) can overlap (a part inside its whole); they are made disjoint
        like a panoptic map: every pixel goes to the smallest mask that covers it, and a mask left with < 30 % of its
        area (a near-duplicate of a smaller one) is dropped. Mask2Former's panoptic masks are already disjoint."""
        m = self._load_masks()
        rows = list(self._rows[i])
        full = [np.unpackbits(m["bits"][r])[: self.H * self.W].reshape(self.H, self.W).astype(bool) for r in rows]
        if self.mask_file != "masks" and len(full) > 1:
            order = np.argsort([-f.sum() for f in full])                  # largest first, smaller ones paint over
            lab = np.full((self.H, self.W), -1, np.int32)
            for k in order:
                lab[full[k]] = k
            full = [(lab == k) if (lab == k).sum() >= 0.3 * f.sum() else np.zeros_like(f) for k, f in enumerate(full)]
        ids, masks = [], []
        for r, mk in zip(rows, full):
            if mk.sum() >= min_px:
                ids.append(int(r)); masks.append(mk)
        return np.array(ids, np.int64), (np.stack(masks) if masks else np.zeros((0, self.H, self.W), bool))


def segment(path: str, threshold: float = 0.5, device: str = "cuda"):
    import torch
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    ep = VideoEpisode(path)
    proc = AutoImageProcessor.from_pretrained(MODEL)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(MODEL).to(device).eval().half()
    names = {int(k): v.strip() for k, v in model.config.id2label.items()}
    drop = {k for k, v in names.items() if v in ADE_DROP}
    F, B, L, S = [], [], [], []
    t0 = time.time()
    for i in range(ep.n_frames):
        rgb = ep.rgb(i)
        inp = proc(images=rgb, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(pixel_values=inp["pixel_values"].half(), pixel_mask=inp.get("pixel_mask"))
        out.class_queries_logits = out.class_queries_logits.float()
        out.masks_queries_logits = out.masks_queries_logits.float()
        pan = proc.post_process_panoptic_segmentation(out, threshold=threshold, target_sizes=[(ep.H, ep.W)],
                                                      label_ids_to_fuse=drop)[0]
        seg = pan["segmentation"].cpu().numpy()
        for s in pan["segments_info"]:
            if s["label_id"] in drop:
                continue
            mk = seg == s["id"]
            if mk.sum() < 30:
                continue
            F.append(i); B.append(np.packbits(mk.ravel())); L.append(names[s["label_id"]]); S.append(float(s["score"]))
        if i % 100 == 0:
            print(f"[segment] {i}/{ep.n_frames} {len(F)} masks {(time.time() - t0) / (i + 1):.3f} s/frame", flush=True)
    np.savez_compressed(ep.path / "masks.npz", frame=np.array(F), bits=np.stack(B), label=np.array(L),
                        score=np.array(S, np.float32))
    print(f"[segment] done: {len(F)} masks, {len(F) / ep.n_frames:.1f} per frame", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "segment":
        segment(sys.argv[2])
