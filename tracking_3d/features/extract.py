"""(RGB, depth, pose, intrinsics, masks) of one image -> the tracker's Frame and Detections.

Steps per frame: DINOv3 feature map (and its pooled copy), 3D lifting of every mask (masks with fewer than 10 valid
depth points are dropped), DINOv3 tokens and SigLIP embeddings of the kept masks, masks / depth at 1/q resolution.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import FeatureConfig
from ..data.cache import object_token
from ..geometry.lifting import lift_objects_gpu, object_geometry, quarter_depth, quarter_masks
from ..structures import Detection, Frame
from .dino import DinoTokens
from .siglip import SigLIP


@dataclass
class FrameRecord:
    frame: Frame
    detections: list[Detection]
    keep: np.ndarray                    # indices of the input masks that became detections
    parts: dict                         # DINOv3 token parts of the kept masks (for the cache)
    masks: np.ndarray | None = None     # the kept masks, full resolution (relations_3d)
    fmap_full: object = None            # the frame's full DINOv3 map, [42, 42, d] torch (relations_3d)


class FeatureExtractor:
    def __init__(self, cfg: FeatureConfig, device: str = "cuda", seed: int = 0):
        self.cfg, self.device = cfg, device
        self.dino = DinoTokens(cfg.dino, cfg.dino_size, device)
        self.siglip = SigLIP(cfg.siglip, device, cfg.crop_context)
        self.rng = np.random.default_rng(seed)

    def __call__(self, index: int, rgb: np.ndarray, depth: np.ndarray, c2w: np.ndarray, K: np.ndarray,
                 masks: np.ndarray, gt_ids: np.ndarray | None = None) -> FrameRecord:
        q = self.cfg.quarter
        fmap = self.dino.feature_map(rgb)
        frame = Frame(index=index, c2w=c2w, K=K, depth_q=quarter_depth(depth, q), q=q,
                      fmap=DinoTokens.pooled(fmap, self.cfg.fmap_grid))
        if len(masks) == 0:
            return FrameRecord(frame, [], np.zeros(0, int), {})
        if self.device == "cuda":
            geo = lift_objects_gpu(depth, K, c2w, masks, self.rng, self.cfg.dense_points)
        else:
            geo = [object_geometry(depth, K, c2w, m, self.rng, self.cfg.dense_points) for m in masks]
        keep = np.array([i for i, g in enumerate(geo) if g is not None], int)
        if not len(keep):
            return FrameRecord(frame, [], keep, {})
        masks = masks[keep]
        parts = self.dino.object_tokens(fmap, masks)
        tokens = object_token({"grid": parts["grid"], "mask_mean": parts["mask_mean"]})
        sig = self.siglip.embed(rgb, parts["boxes"])
        mq = quarter_masks(masks, q)
        dets = [Detection(token=tokens[k], sig=sig[k], centroid=geo[i]["centroid"], extent=geo[i]["extent"],
                          dense=geo[i]["dense"], mask_q=np.packbits(mq[k]), box_q=(parts["boxes"][k] / q).astype(np.float32),
                          gt_id=int(gt_ids[i]) if gt_ids is not None else -1)
                for k, i in enumerate(keep)]
        return FrameRecord(frame, dets, keep, parts, masks=masks, fmap_full=fmap)
