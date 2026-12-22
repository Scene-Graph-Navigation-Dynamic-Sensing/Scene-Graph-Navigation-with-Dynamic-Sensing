"""The frozen image backbone: Meta's pretrained DINOv3 ViT-S+/16 (not RelateAnything's fine-tuned copy).

One pass per frame at 672 x 672 gives a 42 x 42 grid of last-layer patch features. A tracker that already runs
this backbone (for object tokens) can hand the same map to the relation head, so relations cost no second
backbone pass. The head was trained on exactly this map.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from .hub import dinov3_model

IMG_SIZE = 672
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class DinoV3:
    def __init__(self, model: str | None = None, img_size: int = IMG_SIZE, device: str = "cuda", half: bool = True):
        from transformers import AutoModel
        self.device = torch.device(device)
        self.img_size = img_size
        self.dtype = torch.float16 if half else torch.float32
        self.model = AutoModel.from_pretrained(model or dinov3_model()).to(self.device).eval()
        self.n_prefix = 1 + int(getattr(self.model.config, "num_register_tokens", 0))   # CLS + registers
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def feature_map(self, rgb: np.ndarray) -> torch.Tensor:
        """H x W x 3 uint8 RGB -> [g, g, d] float patch features (g = img_size / 16)."""
        pil = Image.fromarray(rgb).resize((self.img_size, self.img_size), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(pil, np.float32).transpose(2, 0, 1) / 255.0)[None].to(self.device)
        x = (x - IMNET_MEAN.to(x.device)) / IMNET_STD.to(x.device)
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.dtype == torch.float16):
            hs = self.model(pixel_values=x).last_hidden_state[0, self.n_prefix:]
        g = self.img_size // 16
        return hs.reshape(g, g, -1).float()
