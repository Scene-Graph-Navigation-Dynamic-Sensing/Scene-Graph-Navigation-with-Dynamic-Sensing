"""Grounding DINO asked for a named target; used only by evaluation/dynamic/eval_verifier.py.

Not part of the search: on h3L1 (2026-12-22) it saw the basket the prompt-free detector never named (5 of 7 frames),
but scored other objects as high (docs/research_plan_unrecognised_changes.md, log).

A target the prompt-free detector never named is judged by that same detector's embedding when the robot arrives, so
what it could not recognise once it may miss again. Grounding DINO is asked for the phrase directly.
"""
from __future__ import annotations

import numpy as np

MODEL = "IDEA-Research/grounding-dino-base"


class GroundingDINO:
    def __init__(self, model: str = MODEL, device: str = "cuda"):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch, self.device = torch, device
        self.processor = AutoProcessor.from_pretrained(model, local_files_only=True)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model, local_files_only=True).to(device).eval()

    def detect(self, rgb: np.ndarray, phrase: str, min_score: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
        """(boxes (N, 4) x1 y1 x2 y2 in pixels, scores (N,)), best first."""
        from PIL import Image

        text = phrase.strip().lower().rstrip(".") + "."
        inputs = self.processor(images=Image.fromarray(rgb), text=text, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model(**inputs)
        r = self.processor.post_process_grounded_object_detection(out, inputs.input_ids, threshold=min_score,
                                                                  text_threshold=min_score, target_sizes=[rgb.shape[:2]])[0]
        boxes, scores = r["boxes"].cpu().numpy(), r["scores"].float().cpu().numpy()
        order = np.argsort(-scores)
        return boxes[order], scores[order]
