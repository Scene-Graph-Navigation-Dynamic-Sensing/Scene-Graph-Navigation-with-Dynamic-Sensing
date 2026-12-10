#!/usr/bin/env python3
"""Frozen-backbone cache (relateanything env): per prepared scan

  feats.npy     [F, 28, 28, 384] fp16  RelateAnything's fused backbone map of every frame (448 px)
  regions.npz   the regions the head gets per frame, as main's ra_predict.py picks them: object ids
                covering at least 0.2 % of the image, largest first, at most 60; their pixel boxes
                (xyxy), 32 x 32 coverage rasters and fill (mask area / box area). Ragged, so stored
                flat with n[F] regions per frame.

    PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=2 python relations/features.py --root /mnt/.../relations_data
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relations import ra_model  # noqa: E402

MIN_AREA_FRAC = 0.002
TRAIN_STRIDE = 2       # training / validation scans: every 2nd prepared frame (consecutive frames are near copies)


def cached_names(sdir: Path, test: set) -> list:
    """Frames that get cached; regions.npz and the feature files use the same list, in this order."""
    names = [f["name"] for f in json.loads((sdir / "meta.json").read_text())["frames"]]
    return names if sdir.name in test else names[::TRAIN_STRIDE]
MAX_BOXES = 60


def regions(ids: np.ndarray):
    """(object ids, xyxy boxes, masks) of one id image, as ra_predict.py on main."""
    H, W = ids.shape
    oids, counts = np.unique(ids[ids > 0], return_counts=True)
    big = counts >= MIN_AREA_FRAC * H * W
    oids, counts = oids[big], counts[big]
    oids = oids[np.argsort(-counts, kind="stable")][:MAX_BOXES]
    masks = np.stack([ids == k for k in oids]) if len(oids) else np.zeros((0, H, W), bool)
    boxes = []
    for m in masks:
        ys, xs = np.nonzero(m)
        boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    return oids, np.asarray(boxes, np.float32).reshape(-1, 4), masks


@torch.no_grad()
def cache_tracker_feats(dino, sdir: Path, names: list) -> int:
    """The tracker's DINOv3 feature map of every cached frame (tracking_3d DinoTokens.feature_map, 672 px)."""
    feats = None
    for i, name in enumerate(names):
        rgb = cv2.cvtColor(cv2.imread(str(sdir / "frames" / f"{name}.jpg")), cv2.COLOR_BGR2RGB)
        f = dino.feature_map(rgb).half().cpu().numpy()
        if feats is None:
            feats = np.lib.format.open_memmap(sdir / "feats_tracker.tmp.npy", "w+", np.float16, (len(names),) + f.shape)
        feats[i] = f
    feats.flush()
    del feats
    (sdir / "feats_tracker.tmp.npy").rename(sdir / "feats_tracker.npy")
    return len(names)


@torch.no_grad()
def cache_scan(ra, sdir: Path, names: list, batch: int = 16) -> int:
    n, oid_l, box_l, cov_l, fill_l, wh = [], [], [], [], [], []
    feats = None
    bb = ra.model.backbone
    for i0 in range(0, len(names), batch):
        imgs = []
        for name in names[i0:i0 + batch]:
            img = cv2.imread(str(sdir / "frames" / f"{name}.jpg"))
            ids = cv2.imread(str(sdir / "frames" / f"{name}.ids.png"), cv2.IMREAD_UNCHANGED)
            t, W, H = ra._to_chw(img, ra.img_size)
            imgs.append(t)
            oids, boxes, masks = regions(ids)
            if len(oids):
                cov, fill = ra._rasterize(masks, boxes, W, H)
                cov_l.append(cov[0].numpy().astype(np.float16))
                fill_l.append(fill[0].numpy())
            n.append(len(oids)); oid_l.append(oids.astype(np.int32)); box_l.append(boxes); wh.append((W, H))
        f = bb.extract(bb.preprocess(torch.cat(imgs).to(ra.device))).half().cpu().numpy()
        if feats is None:
            feats = np.lib.format.open_memmap(sdir / "feats.tmp.npy", "w+", np.float16, (len(names),) + f.shape[1:])
        feats[i0:i0 + len(f)] = f
    feats.flush()
    del feats
    (sdir / "feats.tmp.npy").rename(sdir / "feats.npy")
    g = ra_model_raster()
    np.savez(sdir / "regions.npz", names=np.asarray(names), n=np.asarray(n), oids=np.concatenate(oid_l), boxes=np.concatenate(box_l),
             cov=np.concatenate(cov_l) if cov_l else np.zeros((0, g, g), np.float16),
             fill=np.concatenate(fill_l) if fill_l else np.zeros(0, np.float32), wh=np.asarray(wh))
    return len(names)


def ra_model_raster() -> int:
    from relsgg.api import RASTER_RES
    return RASTER_RES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--source", choices=["ra", "tracker"], default="ra",
                    help="ra: RelateAnything's backbone (+ the regions); tracker: the tracker's DINOv3 map only")
    args = ap.parse_args()
    if args.source == "tracker":
        from tracking_3d.config import FeatureConfig
        from tracking_3d.features.dino import DinoTokens
        cfg = FeatureConfig()
        dino = DinoTokens(cfg.dino, img_size=cfg.dino_size, device="cuda")
    else:
        ra = ra_model.load(["on"], device="cuda")
    split = json.loads((args.root / "split.json").read_text())
    test = set(split["test"])
    keep = set(split["test"]) | set(split["train"]) | set(split["val"])
    scans = sorted(p for p in args.root.iterdir() if (p / "meta.json").exists() and p.name in keep)
    for i, sdir in enumerate(scans):
        done = (sdir / "feats_tracker.npy").exists() if args.source == "tracker" else \
            (sdir / "feats.npy").exists() and (sdir / "regions.npz").exists()
        if done:
            continue
        t0 = time.time()
        names = cached_names(sdir, test)
        nf = cache_tracker_feats(dino, sdir, names) if args.source == "tracker" else cache_scan(ra, sdir, names)
        print(f"[{i + 1}/{len(scans)}] {sdir.name}: {nf} frames, {(time.time() - t0) / max(nf, 1) * 1000:.0f} ms/frame",
              flush=True)


if __name__ == "__main__":
    main()
