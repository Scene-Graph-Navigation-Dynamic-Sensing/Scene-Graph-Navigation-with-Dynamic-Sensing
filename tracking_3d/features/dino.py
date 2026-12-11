"""DINOv3 object tokens: one backbone pass per frame, then a token per object mask.

Backbone: DINOv3 ViT-S+/16 (Hugging Face format), frozen, input resized to dino_size x dino_size (672: a 42 x 42
patch grid). Per object, from its mask:
  grid        [16, d]: 4 x 4 RoIAlign over the mask's box enlarged by 10 % (layout of the object's parts)
  mask_mean   [d]: patch features averaged with the mask's coverage of each patch
The tracker's token is unit(concat(unit(grid), unit(mask_mean))) (data/cache.object_token).
Per frame, the feature map average-pooled to G x G is kept for the presence check.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.ops import roi_align

GRID = 4                            # grid token: GRID x GRID cells
RASTER = 32                         # mask coverage is computed on a RASTER x RASTER grid, then resized to the patches
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class DinoTokens:
    def __init__(self, model: str, img_size: int = 672, device: str = "cuda", half: bool = True):
        from transformers import AutoModel
        self.device = torch.device(device)
        self.img_size = img_size
        self.dtype = torch.float16 if half else torch.float32
        self.model = AutoModel.from_pretrained(os.path.expanduser(model)).to(self.device).eval()
        self.n_prefix = 1 + int(getattr(self.model.config, "num_register_tokens", 0))   # CLS + register tokens
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def feature_map(self, rgb: np.ndarray) -> torch.Tensor:
        """HxWx3 uint8 RGB -> [g, g, d] float patch features."""
        pil = Image.fromarray(rgb).resize((self.img_size, self.img_size), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(pil, np.float32).transpose(2, 0, 1) / 255.0)[None].to(self.device)
        x = (x - IMNET_MEAN.to(x.device)) / IMNET_STD.to(x.device)
        with torch.autocast("cuda", dtype=self.dtype, enabled=self.dtype == torch.float16):
            hs = self.model(pixel_values=x).last_hidden_state[0, self.n_prefix:]
        g = self.img_size // 16
        return hs.reshape(g, g, -1).float()

    @staticmethod
    def pooled(fmap: torch.Tensor, G: int) -> np.ndarray:
        """[G, G, d] float16 average-pooled feature map (the whole image)."""
        f = F.adaptive_avg_pool2d(fmap.permute(2, 0, 1)[None], G)[0]
        return f.permute(1, 2, 0).half().cpu().numpy()

    @torch.no_grad()
    def object_tokens(self, fmap: torch.Tensor, masks: np.ndarray) -> dict:
        """masks [N, H, W] bool at image resolution -> dict(grid [N, 16, d], mask_mean [N, d], boxes [N, 4]) numpy."""
        m = torch.from_numpy(masks).to(self.device).float()
        N, H, W = m.shape
        h, w, _ = fmap.shape
        boxes = _boxes(m)
        cov = F.adaptive_avg_pool2d(_raster(m, RASTER)[:, None], (h, w))[:, 0]               # [N, h, w]
        mask_mean = torch.einsum("nhw,hwd->nd", cov, fmap) / cov.sum((1, 2)).clamp_min(1e-6)[:, None]
        b = boxes.cpu().numpy()
        bw, bh = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
        g = np.stack([b[:, 0] - 0.05 * bw, b[:, 1] - 0.05 * bh, b[:, 2] + 0.05 * bw, b[:, 3] + 0.05 * bh], -1)
        g = torch.from_numpy(g * np.array([w / W, h / H, w / W, h / H], np.float32)).to(self.device)   # as extracted
        rois = torch.cat([torch.zeros(N, 1, device=self.device), g], 1)
        grid = roi_align(fmap.permute(2, 0, 1)[None], rois, (GRID, GRID), 1.0, 2, aligned=True)   # [N, d, 4, 4]
        grid = grid.flatten(2).transpose(1, 2)
        return dict(grid=grid.cpu().numpy(), mask_mean=mask_mean.cpu().numpy(), boxes=b)


def _boxes(m: torch.Tensor) -> torch.Tensor:
    """[N, H, W] -> [N, 4] xyxy pixels (x2, y2 exclusive)."""
    N, H, W = m.shape
    rows, cols = m.amax(2) > 0, m.amax(1) > 0
    ar_h, ar_w = torch.arange(H, device=m.device)[None], torch.arange(W, device=m.device)[None]
    y1 = torch.where(rows, ar_h, H).amin(1); y2 = torch.where(rows, ar_h, -1).amax(1) + 1
    x1 = torch.where(cols, ar_w, W).amin(1); x2 = torch.where(cols, ar_w, -1).amax(1) + 1
    return torch.stack([x1, y1, x2, y2], 1).float()


def _raster(m: torch.Tensor, g: int) -> torch.Tensor:
    """Exact box filter of each mask over a g x g grid of cells [i * n // g, (i + 1) * n // g)."""
    N, H, W = m.shape
    I = F.pad(m.double().cumsum(1).cumsum(2), (1, 0, 1, 0))
    yb = torch.cat([(torch.arange(g, device=m.device) * H) // g, torch.tensor([H], device=m.device)])
    xb = torch.cat([(torch.arange(g, device=m.device) * W) // g, torch.tensor([W], device=m.device)])
    S = I[:, yb][:, :, xb]
    box = S[:, 1:, 1:] - S[:, :-1, 1:] - S[:, 1:, :-1] + S[:, :-1, :-1]
    cnt = (yb[1:] - yb[:-1])[:, None] * (xb[1:] - xb[:-1])[None]
    return (box / cnt.clamp_min(1)).float()
