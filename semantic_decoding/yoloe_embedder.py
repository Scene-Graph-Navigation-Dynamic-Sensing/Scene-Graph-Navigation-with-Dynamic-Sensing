"""semantic_decoding.embedding "yoloe": the detector's own YOLOE embeddings in place of CLIP.

YOLOE-26x-seg-pf already returns, from the forward pass that finds each object, a 512-d unit embedding in YOLOE's
text space (perception/detection/yoloe_pf_embedder.py). With this embedder the pipeline uses it for everything CLIP
was used for, and CLIP is never loaded:

  fusion       the detection's YOLOE embedding is the "crop embedding": object_fusion/streaming.py detect_frame()
               hands the embeddings through the embedding queue in place of crops, and embed_crops() stacks them.
               No crop is cut and no second model runs, so the embedding thread costs nothing.
  text         embed_text() uses YOLOE's own text tower (MobileCLIP2 + the text-prompt head's projection, through
               ultralytics get_text_pe), the space YOLOE's vocabulary scores are computed in: name confidences,
               near-duplicate names, the planner's similarity tool and the search's name test.

On Replica (results/yoloe_only, 2026-12-07) the YOLOE embedding matched CLIP DFN5B ViT-H-14 for 3D association (F1
0.640 vs 0.645), separated same / different objects better (re-identification AUC 0.968 vs 0.951) and classified
better closed-set (Acc@5 90.8% vs 70.6%). Its cosines sit on a different scale from CLIP's, so every threshold on
an embedding cosine has a YOLOE value of its own (scripts/calibrate_yoloe_embedding.py).

Same interface as CLIPEmbedder (embed_crops, embed_text, close, is_stub); there is no decoder, so it needs
semantic_decoding.naming "yoloe".
"""
from __future__ import annotations

import logging
import threading

import numpy as np

logger = logging.getLogger(__name__)

SPACE = "yoloe"


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


class YOLOETextModel:
    """YOLOE's text tower alone (the text-prompt model of the same size, e.g. yoloe-26x-seg.pt): unit text embeddings
    in the space of the prompt-free model's detection embeddings. Loaded once, on first use unless eager."""

    def __init__(self, text_weights: str, device: str = "cuda", eager: bool = True):
        self.text_weights, self.device = str(text_weights), device
        self._model = None
        self._lock = threading.Lock()
        if eager:
            self._load()

    def _load(self):
        import torch
        from ultralytics import YOLOE

        if not torch.cuda.is_available():
            self.device = "cpu"
        self._model = YOLOE(self.text_weights).to(self.device)
        logger.info("YOLOE text model %s loaded on %s", self.text_weights, self.device)

    def __call__(self, texts: list[str]) -> np.ndarray:
        import torch

        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        with self._lock:
            if self._model is None:
                self._load()
            with torch.no_grad():
                pe = torch.cat([self._model.get_text_pe(list(texts[i:i + 512]))[0]
                                for i in range(0, len(texts), 512)])
        return _unit(pe.float().cpu().numpy())

    def close(self):
        with self._lock:
            self._model = None


def text_weights_for(pf_weights: str, text_weights: str | None = None) -> str:
    """The text-prompt YOLOE of the same size as a prompt-free one (yoloe-26x-seg-pf.pt -> yoloe-26x-seg.pt)."""
    return text_weights or str(pf_weights).replace("-seg-pf.pt", "-seg.pt")


class YOLOEEmbedder:
    space = SPACE

    def __init__(self, text_fn):
        """text_fn: texts -> (N, 512) unit text embeddings, e.g. the detector's YOLOEPromptFree.text_embeddings or a
        YOLOETextModel."""
        self._text_fn = text_fn

    @classmethod
    def from_config(cls, sem_cfg: dict, det_cfg: dict | None = None, device: str | None = None) -> "YOLOEEmbedder":
        """Text through semantic_decoding.yoloe_text_weights, or the text-prompt model matching detection.weights.
        The planner and the search need text only, so only the semantic_decoding section is required."""
        tw = sem_cfg.get("yoloe_text_weights")
        if not tw:
            if not det_cfg:
                raise ValueError("semantic_decoding.yoloe_text_weights is not set and no detection config was given")
            tw = text_weights_for(det_cfg["weights"], (det_cfg.get("yoloe_clean") or {}).get("text_weights"))
        return cls(YOLOETextModel(tw, device or sem_cfg.get("device", "cuda")))


    @property
    def is_stub(self) -> bool:
        return False

    def embed_crops(self, items) -> np.ndarray:
        """(N, 512) float32: the detections' own YOLOE embeddings, which detect_frame() passes in place of crops."""
        if items is None or len(items) == 0:
            return np.empty((0, 0), dtype=np.float32)
        first = np.asarray(items[0])
        if first.ndim != 1:
            raise TypeError("YOLOEEmbedder takes the detections' YOLOE embeddings, not image crops: with "
                            "semantic_decoding.embedding 'yoloe' the detector must be 'yoloe_clean'")
        return _unit(np.stack([np.asarray(e, np.float32) for e in items]))

    def embed_text(self, texts: list[str]) -> np.ndarray:
        return self._text_fn(list(texts))

    def decode_embeddings(self, embeddings):
        raise RuntimeError("YOLOEEmbedder has no decoder: name objects with semantic_decoding.naming 'yoloe'")

    def target_nouns(self) -> list[str]:
        return []

    def close(self):
        close = getattr(self._text_fn, "close", None)
        if close is not None:
            close()


def text_embedder(sem_cfg: dict, space: str, det_cfg: dict | None = None, device: str | None = None):
    """An object with embed_text() (and close()) in the given embedding space: what a saved graph's node embeddings
    must be compared with (scene_graph.storage.serializer.load_scene_graph()["embedding_space"])."""
    if space == SPACE:
        return YOLOEEmbedder.from_config(sem_cfg, det_cfg, device)
    from semantic_decoding.clip_embedder import CLIPEmbedder
    return CLIPEmbedder(novic_dir=sem_cfg["novic_dir"], checkpoint_path=sem_cfg["novic_checkpoint"],
                        device=device or sem_cfg.get("device", "cuda"))
