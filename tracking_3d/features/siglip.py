"""SigLIP embedding of each detection's box crop: a second appearance cue beside the DINOv3 token.

Crop = the mask's box + 15 % of its size on each side (some context helps tell similar objects apart), square-resized
to 384 for SigLIP so400m/14-384. Output: unit vectors [N, 1152].
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

SIZE = 384
DIM = 1152


def crop(img: np.ndarray, box, context: float) -> Image.Image:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    x0, y0 = int(max(0, x0 - context * w)), int(max(0, y0 - context * h))
    x1, y1 = int(min(img.shape[1], x1 + context * w)), int(min(img.shape[0], y1 + context * h))
    return Image.fromarray(img[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)])


class SigLIP:
    def __init__(self, model: str, device: str = "cuda", context: float = 0.15):
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained(model).half().to(device).eval()
        self.device, self.context = device, context

    @torch.no_grad()
    def embed(self, img: np.ndarray, boxes: np.ndarray, batch: int = 64) -> np.ndarray:
        """boxes [N, 4] xyxy at image resolution -> [N, 1152] unit float32."""
        crops = [crop(img, b, self.context) for b in boxes]
        out = []
        for i in range(0, len(crops), batch):
            x = np.stack([np.asarray(c.convert("RGB").resize((SIZE, SIZE), Image.BICUBIC), np.float32) / 255
                          for c in crops[i:i + batch]])
            x = torch.from_numpy(((x - 0.5) / 0.5).transpose(0, 3, 1, 2)).half().to(self.device)
            f = self.m.get_image_features(pixel_values=x)
            f = f.pooler_output if hasattr(f, "pooler_output") else f
            out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, DIM), np.float32)
