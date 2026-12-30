"""A second, larger image-text model asked about a crop the detector's name score already accepted (verify_target.py
--second_model). The crop has a fixed real size, not the detector's box: YOLOE often boxes only a part, and the neck of
room_0's gourd-shaped vase alone looks like a bird's head to both models (2026-12-30)."""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger("verify_target")


def object_window(box, depth_m: float, fx: float, size, crop_m: float) -> tuple[int, int, int, int]:
    """The pixel window of crop_m x crop_m at depth_m around the box's centre, never smaller than the box, cut at the
    image (size = width, height)."""
    x0, y0, x1, y1 = (float(v) for v in box)
    h = max(crop_m * fx / max(depth_m, 0.3), x1 - x0, y1 - y0) / 2
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    return int(max(0, x - h)), int(max(0, y - h)), int(min(size[0], x + h)), int(min(size[1], y + h))


def box_depth(depth: np.ndarray, box_mask) -> float | None:
    """Median depth (m) on the detection's mask, or in its box; None where there is none."""
    box, mask = box_mask
    if mask is not None and mask.shape == depth.shape and (depth[mask] > 0).any():
        d = depth[mask]
    else:
        x0, y0, x1, y1 = (int(max(v, 0)) for v in box)
        d = depth[y0:y1, x0:x1]
    d = d[d > 0]
    return float(np.median(d)) if d.size else None


class SecondOpinion:
    """classes: the target's name first, then the names it competes with."""

    def __init__(self, tag: str, classes: list[str], crop_m: float = 0.5, device: str = "cuda"):
        import torch

        self.torch, self.tag, self.classes, self.crop_m = torch, tag, classes, crop_m
        self._or_cpu(lambda: self._load(device))

    def _or_cpu(self, step):
        """step(), or once more on the CPU when the GPU is full (a shared server: 3 of 18 looks died so, 2026-12-30)."""
        try:
            return step()
        except self.torch.OutOfMemoryError:
            logger.warning("no GPU memory for the second model: it runs on the CPU")
        self.model = self.text = None
        self.torch.cuda.empty_cache()
        self._load("cpu")
        return step() if step.__name__ == "judge" else None

    def _load(self, device: str) -> None:
        import open_clip

        self.device, self.dtype = device, self.torch.float16 if device == "cuda" else self.torch.float32
        self.model, self.pre = open_clip.create_model_from_pretrained(
            self.tag, precision="fp16" if device == "cuda" else "fp32", device=device)
        self.model.eval()
        with self.torch.no_grad():
            self.text = self._unit(self.model.encode_text(
                open_clip.get_tokenizer(self.tag)([f"a photo of a {c}" for c in self.classes]).to(device)))

    def _unit(self, x):
        return self.torch.nn.functional.normalize(x.float(), dim=-1)

    def __call__(self, rgb: np.ndarray, windows: list) -> np.ndarray:
        """The target's probability per window."""
        from PIL import Image

        im = Image.fromarray(rgb)

        def judge():
            with self.torch.no_grad():
                x = self.torch.stack([self.pre(im.crop(w)) for w in windows]).to(self.device, self.dtype)
                return (100 * self._unit(self.model.encode_image(x)) @ self.text.T).softmax(1)[:, 0].cpu().numpy()
        return self._or_cpu(judge)
