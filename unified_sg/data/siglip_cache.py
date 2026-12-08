"""SigLIP embedding of every detection in a tracker cache, saved next to it as <cache>_siglip.npy ([n, 1152] float16,
unit norm). Crop = the detection's box + 15 % context, square-resized to 384 (SigLIP so400m/14-384). The tracker uses
it beside the DINOv3 token as a second appearance cue (tracker.EpisodeCache.sig).

python -m unified_sg.data.siglip_cache episode [episode ...] [--tag dinov3-vits16plus_672]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MODEL = "google/siglip-so400m-patch14-384"
SIZE = 384
CTX = 0.15


def sig_path(cache_file) -> Path:
    return Path(str(cache_file).replace(".npz", "_siglip.npy"))


def crop(img, box, ctx=CTX):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    x0, y0 = int(max(0, x0 - ctx * w)), int(max(0, y0 - ctx * h))
    x1, y1 = int(min(img.shape[1], x1 + ctx * w)), int(min(img.shape[0], y1 + ctx * h))
    return Image.fromarray(img[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)])


class SigLIP:
    def __init__(self, device="cuda"):
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained(MODEL).half().to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, crops, bs=64):
        out = []
        for i in range(0, len(crops), bs):
            x = np.stack([np.asarray(c.convert("RGB").resize((SIZE, SIZE), Image.BICUBIC), np.float32) / 255
                          for c in crops[i:i + bs]])
            x = torch.from_numpy(((x - 0.5) / 0.5).transpose(0, 3, 1, 2)).half().to(self.device)
            f = self.m.get_image_features(pixel_values=x)
            f = f.pooler_output if hasattr(f, "pooler_output") else f
            out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1152), np.float32)


def build(name, cache_file, model):
    from unified_sg.data.sources import open_episode
    z = np.load(cache_file)
    src = open_episode(name)
    frames, det_frame, box_q, Q = z["frame"], z["det_frame"], z["box_q"], int(z["Q"])
    emb = np.zeros((len(det_frame), 1152), np.float16)
    for fi in np.unique(det_frame):
        rs = np.nonzero(det_frame == fi)[0]
        img = src.rgb(int(frames[fi]))
        emb[rs] = model([crop(img, box_q[r] * Q) for r in rs]).astype(np.float16)
    np.save(sig_path(cache_file), emb)
    return emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--cache", default="outputs/unified_sg/cache")
    ap.add_argument("--tag", default="dinov3-vits16plus_672")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    from unified_sg.train_track import cache_path
    model = SigLIP()
    for e in a.episodes:
        cf = cache_path(a.cache, e, a.tag)
        if sig_path(cf).exists() and not a.force:
            print(e, "exists", flush=True)
            continue
        emb = build(e, cf, model)
        print(e, emb.shape, flush=True)


if __name__ == "__main__":
    main()
