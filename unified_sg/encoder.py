"""Shared scene encoder (M0): one backbone pass per frame, then tokens for every object mask.

The backbone is RelateAnything's (relsgg-vits16plus): DINOv3 ViT-S+/16 that RelateAnything fine-tuned (about 5-10 %
relative weight change against the released DINOv3) plus its learned fusion of three layers. It is frozen here.
Using its own copy, not the plain DINOv3 weights, keeps RelateAnything's relation head valid on these features.

Per object, from its mask (all tokens 384-d unless noted):
  appearance   RelateAnything's SoftSpatialPool (box query + mask coverage), exactly as RelSGG.forward computes it
  text         512-d, unit norm: appearance through RelateAnything's two object-name projections
               (trained with InfoNCE against object names encoded by its text student), averaged
  mask_mean    feature map averaged over the mask
  grid         [16, 384]: 4x4 RoIAlign over the box enlarged by 10 %, and grid_cov [16]: share of each cell
               covered by the mask
  surround     [4, 384]: the feature map around the object (above, below, left, right; box x2, mask excluded),
               and surround_valid [4]
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.ops import roi_align

from . import ra

GRID = 4
TEXT_TEMPLATES = ["{p}", "a photo of a {p}"]
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)          # the templates RelateAnything trained its object names with


@dataclass
class FrameFeatures:
    fmap: torch.Tensor          # [h, w, d] fused patch features
    W: int                      # original image size
    H: int


class SceneEncoder:
    """backbone="ra": RelateAnything's fine-tuned DINOv3 (all tokens, including `appearance` and `text`).
    backbone=<path or HF id of a DINOv3 model>: that model's last-layer patch features (no `appearance`/`text`:
    those need RelateAnything's pooling and projections, which were trained on its own features)."""

    def __init__(self, ckpt: str | None = None, device: str = "cuda", img_size: int = 448, half: bool = True,
                 backbone: str = "ra"):
        self.device = torch.device(device)
        self.img_size = img_size
        self.dtype = torch.float16 if half else torch.float32
        self.is_ra = backbone == "ra"
        if self.is_ra:
            self.ckpt = ckpt or ra.ra_checkpoint()
            ck = ra.load_checkpoint(self.ckpt)
            self.model = ra.build_model_from_ckpt(ck, weights="ema", strict=True).to(self.device).eval()
            self.text_student = ra.resolve_student_path(ck["args"].get("text_student") or "text_student.pt",
                                                        near=self.ckpt)
        else:
            from transformers import AutoModel
            self.model = AutoModel.from_pretrained(os.path.expanduser(backbone)).to(self.device).eval()
            self.n_prefix = 1 + int(getattr(self.model.config, "num_register_tokens", 0))
        for p in self.model.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------------ image
    def preprocess(self, rgb: np.ndarray) -> torch.Tensor:
        """HWC uint8 RGB -> [1, 3, S, S] in [0, 1], resized the way RelateAnything's API does (PIL bilinear)."""
        pil = Image.fromarray(rgb).resize((self.img_size, self.img_size), Image.BILINEAR)
        return torch.from_numpy(np.asarray(pil, np.float32).transpose(2, 0, 1) / 255.0)[None].to(self.device)

    @torch.no_grad()
    def features(self, rgb: np.ndarray) -> FrameFeatures:
        x = self.preprocess(rgb)
        with torch.autocast("cuda", dtype=self.dtype, enabled=self.dtype == torch.float16):
            if self.is_ra:
                bb = self.model.backbone
                fmap = bb.extract(bb.preprocess(x))[0]
            else:
                x = (x - IMNET_MEAN.to(x.device)) / IMNET_STD.to(x.device)
                hs = self.model(pixel_values=x).last_hidden_state[0, self.n_prefix:]
                g = self.img_size // 16
                fmap = hs.reshape(g, g, -1)
        return FrameFeatures(fmap=fmap.float(), W=rgb.shape[1], H=rgb.shape[0])

    # ---------------------------------------------------------------- objects
    def to_masks(self, masks) -> torch.Tensor:
        """[N, H, W] bool numpy or torch -> float tensor on the device."""
        if isinstance(masks, np.ndarray):
            masks = torch.from_numpy(masks)
        return masks.to(self.device, non_blocking=True).float()

    @staticmethod
    def boxes_from_masks(m: torch.Tensor) -> torch.Tensor:
        """[N, H, W] float -> [N, 4] xyxy pixels (x2, y2 exclusive)."""
        N, H, W = m.shape
        rows, cols = m.amax(2) > 0, m.amax(1) > 0                                     # [N, H], [N, W]
        ar_h = torch.arange(H, device=m.device)[None]
        ar_w = torch.arange(W, device=m.device)[None]
        y1 = torch.where(rows, ar_h, H).amin(1); y2 = torch.where(rows, ar_h, -1).amax(1) + 1
        x1 = torch.where(cols, ar_w, W).amin(1); x2 = torch.where(cols, ar_w, -1).amax(1) + 1
        return torch.stack([x1, y1, x2, y2], 1).float()

    @staticmethod
    def raster(m: torch.Tensor, g: int) -> torch.Tensor:
        """RelateAnything's mask_raster (exact box filter over cells [i*n//g, (i+1)*n//g)), on the GPU."""
        N, H, W = m.shape
        I = F.pad(m.double().cumsum(1).cumsum(2), (1, 0, 1, 0))                       # [N, H+1, W+1]
        yb = torch.cat([(torch.arange(g, device=m.device) * H) // g, torch.tensor([H], device=m.device)])
        xb = torch.cat([(torch.arange(g, device=m.device) * W) // g, torch.tensor([W], device=m.device)])
        S = I[:, yb][:, :, xb]                                                        # [N, g+1, g+1]
        box = S[:, 1:, 1:] - S[:, :-1, 1:] - S[:, 1:, :-1] + S[:, :-1, :-1]
        cnt = (yb[1:] - yb[:-1])[:, None] * (xb[1:] - xb[:-1])[None]
        return (box / cnt.clamp_min(1)).float()

    def region_inputs(self, m: torch.Tensor, boxes: torch.Tensor, W: int, H: int):
        """RelateAnything's own box and coverage encoding: cxcywh in [0, 1]; 32x32 coverage rasters; fill."""
        b = boxes / torch.tensor([W, H, W, H], device=boxes.device, dtype=boxes.dtype)
        cxcywh = torch.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], -1)
        cov = self.raster(m, ra.RASTER_RES)
        box_area = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).clamp_min(1.0)
        fill = (m.sum((1, 2)) / box_area).clamp(0, 1)
        return cxcywh, cov, fill

    @torch.no_grad()
    def object_tokens(self, ff: FrameFeatures, masks) -> dict:
        """masks [N, H, W] bool (original resolution; numpy or torch) -> dict of per-object tokens (on device)."""
        m = self.to_masks(masks)
        N = len(m)
        h, w, d = ff.fmap.shape
        boxes_t = self.boxes_from_masks(m)
        cxcywh, cov, fill = self.region_inputs(m, boxes_t, ff.W, ff.H)
        boxes = boxes_t.cpu().numpy()
        cov_grid = F.adaptive_avg_pool2d(cov[:, None], (h, w))[:, 0]                       # [N, h, w]

        appearance = text = None
        if self.is_ra:
            appearance = self.model.spatial_pool(ff.fmap[None], cxcywh[None], cov=cov_grid.reshape(1, N, h * w))[0]
            t_sub = F.normalize(self.model.sub_text_proj(appearance), dim=-1)
            t_obj = F.normalize(self.model.obj_text_proj(appearance), dim=-1)
            text = F.normalize(t_sub + t_obj, dim=-1)

        wsum = cov_grid.sum((1, 2)).clamp_min(1e-6)
        mask_mean = torch.einsum("nhw,hwd->nd", cov_grid, ff.fmap) / wsum[:, None]

        # 4x4 grid over the box (+10 %), in feature-grid coordinates
        sx, sy = w / ff.W, h / ff.H
        bw, bh = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
        g = np.stack([boxes[:, 0] - 0.05 * bw, boxes[:, 1] - 0.05 * bh, boxes[:, 2] + 0.05 * bw,
                      boxes[:, 3] + 0.05 * bh], -1)
        g_feat = torch.from_numpy(g * np.array([sx, sy, sx, sy], np.float32)).to(self.device)
        rois = torch.cat([torch.zeros(N, 1, device=self.device), g_feat], 1)
        grid = roi_align(ff.fmap.permute(2, 0, 1)[None], rois, (GRID, GRID), 1.0, 2, aligned=True)  # [N, d, 4, 4]
        grid = grid.flatten(2).transpose(1, 2)                                                         # [N, 16, d]
        # coverage of each cell, from the masks at quarter resolution
        q = 4
        m_q = F.avg_pool2d(m[:, None], q)                                                             # [N, 1, H/4, W/4]
        rois_q = torch.cat([torch.arange(N, device=self.device, dtype=torch.float32)[:, None],
                            torch.from_numpy((g / q).astype(np.float32)).to(self.device)], 1)
        grid_cov = roi_align(m_q, rois_q, (GRID, GRID), 1.0, 2, aligned=True).flatten(1)            # [N, 16]

        surround, surround_valid = self._surround(ff, boxes, cov_grid)
        return dict(appearance=appearance, text=text, mask_mean=mask_mean, grid=grid, grid_cov=grid_cov,
                    surround=surround, surround_valid=surround_valid, boxes=boxes_t, fill=fill)

    def _surround(self, ff: FrameFeatures, boxes: np.ndarray, cov_grid: torch.Tensor):
        """Mean features in four bands around the box (box scaled x2), excluding the object's own mask."""
        h, w, _ = ff.fmap.shape
        ys = (torch.arange(h, device=self.device, dtype=torch.float32) + 0.5) * ff.H / h                 # cell centres
        xs = (torch.arange(w, device=self.device, dtype=torch.float32) + 0.5) * ff.W / w
        b = torch.from_numpy(boxes).to(self.device)
        x1, y1, x2, y2 = b.unbind(1)
        cx, cy, bw, bh = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        X1, X2, Y1, Y2 = cx - bw, cx + bw, cy - bh, cy + bh                                              # box x2
        Y, X = ys[None, :, None], xs[None, None, :]
        inx = (X >= X1[:, None, None]) & (X <= X2[:, None, None])
        iny = (Y >= Y1[:, None, None]) & (Y <= Y2[:, None, None])
        inbx = (X >= x1[:, None, None]) & (X <= x2[:, None, None])
        inby = (Y >= y1[:, None, None]) & (Y <= y2[:, None, None])
        bands = [inx & iny & (Y < y1[:, None, None]),          # above
                 inx & iny & (Y > y2[:, None, None]),          # below
                 inby & inx & (X < x1[:, None, None]),         # left
                 inby & inx & (X > x2[:, None, None])]         # right
        keep = (1 - cov_grid).clamp(0, 1)
        toks, valid = [], []
        for band in bands:
            wgt = band.float() * keep
            s = wgt.sum((1, 2))
            toks.append(torch.einsum("nhw,hwd->nd", wgt, ff.fmap) / s.clamp_min(1e-6)[:, None])
            valid.append(s > 0.5)
        return torch.stack(toks, 1), torch.stack(valid, 1)

    # ------------------------------------------------------------------- text
    @torch.no_grad()
    def encode_names(self, names: list[str]) -> torch.Tensor:
        """Object names in the space of the `text` token (RelateAnything's text student, its training templates)."""
        return ra.encode_texts_student(names, self.text_student, templates=TEXT_TEMPLATES,
                                       device=self.device).to(self.device)
