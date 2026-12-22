"""CLIP on its own: the image / text embedder of NOVIC's checkpoint, without NOVIC's decoder.

With semantic_decoding.naming "yoloe" objects are named from YOLOE's labels, so the pipeline needs only CLIP:
its image tower embeds every detection crop for fusion (and as the object's visual embedding), its text tower
compares words (name-confidence synonym pooling, near-duplicate name merge, nested-name check). NOVICDecoder
also loaded the embedding decoder, its 42,919-noun target vocabulary and the beam search, none of which is used.

The embedder is built exactly as NOVIC builds it (external/novic infer.py NOVICModel.__init__): the checkpoint's
own embedder_spec (openclip:apple/DFN5B-CLIP-ViT-H-14-378) and AMP settings through NOVIC's embedders.Embedder,
the same image transform and the same inference calls, so the embeddings are the ones NOVICDecoder.embed_crops
gave. Only the decoder is skipped. Same interface as NOVICDecoder for embedding (embed_crops, embed_text,
close, is_stub); decode_embeddings raises, since there is no decoder.
"""
from __future__ import annotations

import functools
import logging
import os
import sys
import threading

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


def _serialized(method):
    """One model call at a time: crops are embedded on the detection thread(s), text on the fusion thread."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


class CLIPEmbedder:
    def __init__(self, novic_dir: str, checkpoint_path: str, device: str = "cuda", embedding_batch_size: int = 8):
        if os.environ.get("SGN_NO_CLIP"):
            raise RuntimeError("SGN_NO_CLIP is set: this run must not load CLIP / NOVIC (use a graph and a config "
                               "with semantic_decoding.embedding 'yoloe')")
        if isinstance(embedding_batch_size, bool) or not isinstance(embedding_batch_size, int) or embedding_batch_size < 1:
            raise ValueError("embedding_batch_size must be an integer greater than zero")
        if not (checkpoint_path and os.path.exists(checkpoint_path)):
            raise FileNotFoundError(f"no NOVIC checkpoint at '{checkpoint_path}' (it holds the CLIP embedder spec)")
        self.device = device if torch.cuda.is_available() else "cpu"
        self.embedding_batch_size = embedding_batch_size
        self._lock = threading.RLock()
        if novic_dir not in sys.path:
            sys.path.insert(0, novic_dir)
        import embedders
        import utils
        utils.allow_tf32(enable=True)
        # the checkpoint's flat config names the embedder; mmap avoids reading the decoder weights
        cfg_flat = torch.load(checkpoint_path, map_location="cpu", mmap=True)["cfg_flat"]
        cfg = utils.AttrDict.from_dict(utils.unflatten_dict(cfg_flat))
        self.spec = cfg.embedder_spec
        self._embedder = embedders.Embedder.create(
            spec=cfg.embedder_spec, amp=cfg.embedder_amp, amp_bf16=cfg.embedder_amp_bf16,
            tokenizer_batch_size=128, inference_batch_size=128, image_batch_size=128, load_model=False,
            compile_model=cfg.embedder_compile, use_optimum=cfg.embedder_optimum, device=torch.device(self.device),
            check=False)
        self._ctx = self._embedder.inference_model(release=True)
        self._ctx.__enter__()                                  # keep the model loaded for the pipeline's lifetime
        self._transform = self._embedder.get_image_transform()
        logger.info(f"CLIP embedder {self.spec} loaded on its own (no NOVIC decoder), device {self.device}.")

    def close(self):
        if self._ctx is not None:
            self._ctx.__exit__(None, None, None)
            self._ctx = None

    @property
    def is_stub(self) -> bool:
        return False

    @_serialized
    @torch.no_grad()
    def embed_crops(self, crops_rgb: list[np.ndarray]) -> np.ndarray:
        """(N, F) float32 image embeddings of RGB crops (as NOVICDecoder.embed_crops)."""
        if not crops_rgb:
            return np.empty((0, 0), dtype=np.float32)
        out = []
        for a in range(0, len(crops_rgb), self.embedding_batch_size):
            images = torch.utils.data.default_collate(
                tuple(self._transform(Image.fromarray(c)) for c in crops_rgb[a:a + self.embedding_batch_size]))
            with self._embedder.inference_mode():
                e = self._embedder.inference_image(images=images)
            out.append(e.detach().cpu().numpy().astype(np.float32))
            del e, images
            if self.device == "cuda":
                torch.cuda.empty_cache()
        return np.concatenate(out, axis=0)

    @_serialized
    @torch.no_grad()
    def embed_text(self, texts: list[str]) -> np.ndarray:
        """(N, F) float32 text embeddings, same space as embed_crops (as NOVICDecoder.embed_text)."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        with self._embedder.inference_mode():
            tokens = self._embedder.tokenize(texts, output_dict=True)
            e = self._embedder.inference_tokens(tokens)
        return e.detach().cpu().numpy().astype(np.float32)

    def decode_embeddings(self, embeddings):
        raise RuntimeError("CLIPEmbedder has no decoder: name objects with semantic_decoding.naming 'yoloe', "
                           "or use NOVICDecoder for naming 'novic'")

    def target_nouns(self) -> list[str]:
        return []
