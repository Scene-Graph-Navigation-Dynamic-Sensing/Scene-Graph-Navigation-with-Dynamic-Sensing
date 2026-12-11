"""Re-identification: does a SigLIP / CLIP embedding of a detection separate "same object" from "different object"
better than the tracker's DINOv3 token? Ground-truth episodes; per object up to 8 detections spread over the episode.
  same object pairs (>= 10 cache frames apart), split by view change (angle between viewing rays, distance ratio)
  different objects: all, and hard (same class: two chairs, two books)
Crops: the detection's box + 15 % (context kept), as CLIP-style models expect.
python -m unified_sg.checks.reid_embed_test house_s7003_ep000 living_room_s0_ep004 3rscan:...
"""
import sys
from collections import defaultdict

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.stats import rankdata

from unified_sg.cues import unpack
from unified_sg.data.sources import open_episode
from unified_sg.tracker import EpisodeCache
from unified_sg.train_track import cache_path

MODELS = {"SigLIP so400m/14-384": ("google/siglip-so400m-patch14-384", 384, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
          "CLIP ViT-B/32": ("openai/clip-vit-base-patch32", 224, (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758))}


def prep(crops, size, mean, std):
    """Crops (PIL) -> [n, 3, size, size] normalised (the models' standard square resize; boxes are already crops)."""
    x = np.stack([np.asarray(c.convert("RGB").resize((size, size), Image.BICUBIC), np.float32) / 255 for c in crops])
    x = (x - np.array(mean, np.float32)) / np.array(std, np.float32)
    return torch.from_numpy(x.transpose(0, 3, 1, 2))


def auroc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def main():
    from transformers import AutoModel
    models = {k: (AutoModel.from_pretrained(v[0]).half().cuda().eval(), v[1:]) for k, v in MODELS.items()}
    rng = np.random.default_rng(0)
    for name in sys.argv[1:]:
        ep = EpisodeCache(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))
        src = open_episode(name)
        z = np.load(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))
        mm = unit(z["mask_mean"].astype(np.float32))
        by = defaultdict(list)
        for r, o in enumerate(ep.obj):
            by[int(o)].append(r)
        rows = []
        for o, rs in by.items():
            if len(rs) >= 2:
                rows += [rs[i] for i in np.linspace(0, len(rs) - 1, min(8, len(rs))).astype(int)]
        rows = np.array(sorted(set(rows)))
        if len(rows) > 900:
            rows = np.sort(rng.choice(rows, 900, replace=False))
        crops = []
        Q = ep.Q
        for r in rows:
            fi = int(ep.det_frame[r]); img = src.rgb(int(ep.frames[fi]))
            x0, y0, x1, y1 = ep.keys["box_q"][r] * Q
            w, h = x1 - x0, y1 - y0
            x0, y0 = int(max(0, x0 - 0.15 * w)), int(max(0, y0 - 0.15 * h))
            x1, y1 = int(min(img.shape[1], x1 + 0.15 * w)), int(min(img.shape[0], y1 + 0.15 * h))
            crops.append(Image.fromarray(img[y0:y1, x0:x1]))
        emb = {"DINOv3 tracker token (grid+mask mean)": ep.token[rows], "DINOv3 mask mean": mm[rows]}
        for k, (m, p) in models.items():
            out = []
            for i in range(0, len(crops), 64):
                px = prep(crops[i:i + 64], *p).cuda().half()
                with torch.no_grad():
                    f = m.get_image_features(pixel_values=px)
                f = f.pooler_output if hasattr(f, "pooler_output") else f
                out.append(f.float().cpu().numpy())
            emb[k] = unit(np.concatenate(out))
        obj, cls = ep.obj[rows], ep.cls[rows]
        fr = ep.det_frame[rows]
        cam = ep.poses[fr][:, :3, 3]; cen = ep.keys["centroid"][rows]
        ray = unit(cen - cam); dist = np.linalg.norm(cen - cam, axis=1)
        I, J = np.triu_indices(len(rows), 1)
        same = obj[I] == obj[J]
        far = np.abs(fr[I] - fr[J]) >= 10
        angle = np.degrees(np.arccos(np.clip((ray[I] * ray[J]).sum(1), -1, 1)))
        ratio = np.maximum(dist[I], dist[J]) / np.maximum(np.minimum(dist[I], dist[J]), 1e-3)
        big = (angle > 45) | (ratio > 1.5)
        hard = (~same) & (cls[I] == cls[J])
        print(f"\n### {name}: {len(rows)} detections of {len(set(obj))} objects; same-object pairs {int((same & far).sum())} "
              f"(big view change {int((same & far & big).sum())}), different {int((~same).sum())}, hard (same class) {int(hard.sum())}")
        print(f"{'embedding':40s} {'all':>7s} {'hard neg':>9s} {'big view':>9s} {'big view, hard':>15s}")
        for k, E in emb.items():
            s = (E[I] * E[J]).sum(1)
            print(f"{k:40s} {auroc(s[same & far], s[~same]):7.3f} {auroc(s[same & far], s[hard]):9.3f} "
                  f"{auroc(s[same & far & big], s[~same]):9.3f} {auroc(s[same & far & big], s[hard]):15.3f}")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
