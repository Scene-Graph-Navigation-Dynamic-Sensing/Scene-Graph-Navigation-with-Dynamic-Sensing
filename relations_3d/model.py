"""RelateAnything's relation head on a frozen backbone: loading, the feature adapter, the 3D branch, the objective.

The backbone is frozen, so its feature map is computed once per frame and the head runs on it through
RelSGG.forward(precomputed_features=...). A RelateAnything3D checkpoint holds only the head.

Two additions, both attached without changing RelateAnything's code:
  feat_adapter  LayerNorm + linear (identity at start) between Meta's DINOv3 map and the head, which was
                trained on RelateAnything's own fine-tuned, multi-layer backbone
  geo3d         Geo3D: 19 pairwise 3D inputs -> an addition to the head's 2D geometry embedding, through
                forward hooks; its output layer starts at zero, so adding it changes nothing until trained
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import torch

from .geometry3d import K3
from .hub import relsgg_checkpoint

# Feature sources: "dinov3" = Meta's pretrained DINOv3 ViT-S+/16 (sgn.relations.backbone, last layer, 672 px; the
# default); "relsgg" = RelateAnything's own fine-tuned backbone (fused layers, 448 px), for comparison.
FEATS = {"relsgg": "feats.npy", "dinov3": "feats_dinov3.npy"}
IMG_SIZE = 448                              # RelateAnything's own inference resolution
HEAD_EXCLUDE = ("backbone.", "vocab_head.W", "vocab_head.alpha", "W_obj")


def load(vocab: Sequence[str], head: Optional[Path] = None, device: str = "cuda"):
    """RelateAnything (released weights, or with a RelateAnything3D head), vocabulary set.

    The released model keeps its calibration; a fine-tuned head has none (the identity), which changes no
    ranking."""
    from relsgg import RelateAnything
    from relsgg.api import load_sidecar_embeddings
    from relsgg.scoring import ScoreContract
    ckpt = relsgg_checkpoint()
    # The phrase vectors from predicate_embeddings.npz beside the checkpoint when it covers the vocabulary: the
    # text student's tokenizer does not load under transformers 4.x (the scene_graph env). None = encode them.
    emb = load_sidecar_embeddings(ckpt, list(vocab))
    ra = RelateAnything.from_checkpoint(ckpt, list(vocab), device=device, img_size=IMG_SIZE, embeddings=emb)
    if head is not None:
        sd = torch.load(head, map_location=device, weights_only=False)
        sd = sd.get("head", sd)
        if any(k.startswith("feat_adapter.") for k in sd):
            add_adapter(ra.model)
        if any(k.startswith("geo3d.") for k in sd):
            add_geo3d(ra.model)
        missing, unexpected = ra.model.load_state_dict(sd, strict=False)
        missing = [k for k in missing if not k.startswith(HEAD_EXCLUDE)]
        if missing or unexpected:
            raise RuntimeError(f"head checkpoint mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}")
        ra.set_vocabulary(list(vocab), embeddings=emb)     # recompute the routing weights with the trained gate
        ra._set_contract(ScoreContract())
    ra.model.eval()
    return ra


def add_adapter(model) -> None:
    """LayerNorm + linear (identity at start) in front of the head, for a backbone it was not trained on."""
    d = model.backbone.d_model
    lin = torch.nn.Linear(d, d)
    torch.nn.init.eye_(lin.weight)
    torch.nn.init.zeros_(lin.bias)
    model.feat_adapter = torch.nn.Sequential(torch.nn.LayerNorm(d), lin).to(next(model.parameters()).device)


class Geo3D(torch.nn.Module):
    """3D pair cues -> an addition to RelateAnything's 2D geometry embedding (geo_feat, d_model).

    geo_feat feeds the pair embedding (pair_proj, then the relation transformer, deformable read and
    interaction block) and the spatial query expert (spa_proj), so both see the 3D cues."""

    def __init__(self, d_model: int = 512, hidden: int = 256):
        super().__init__()
        self.mlp = torch.nn.Sequential(torch.nn.Linear(K3, hidden), torch.nn.GELU(),
                                       torch.nn.Linear(hidden, d_model), torch.nn.LayerNorm(d_model))
        self.out = torch.nn.Linear(d_model, d_model)
        torch.nn.init.zeros_(self.out.weight)
        torch.nn.init.zeros_(self.out.bias)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.out(self.mlp(10.0 * torch.tanh(f / 10.0)))     # RelateAnything's squashing of geometry


def add_geo3d(model) -> None:
    """Attach Geo3D with forward hooks: the sampler hook records which pairs were kept, the geometry-encoder hook
    adds the 3D embedding of those pairs, read from model._ctx3d["p3"] ([B, N, N, 19]) or computed on demand by
    model._ctx3d["fn"](sub, obj) -> [K, 19] (inference: only the kept pairs need cues)."""
    model.geo3d = Geo3D(model.config.d_model).to(next(model.parameters()).device)
    model._ctx3d = {}

    def sampled(_m, _inp, out):
        model._ctx3d["sub"], model._ctx3d["obj"] = out[0], out[1]

    def add3d(_m, _inp, out):
        sub, obj = model._ctx3d["sub"], model._ctx3d["obj"]
        p3, fn = model._ctx3d.get("p3"), model._ctx3d.get("fn")
        if p3 is not None:
            b = torch.arange(sub.shape[0], device=sub.device).unsqueeze(1).expand_as(sub)
            f = p3[b, sub, obj]
        elif fn is not None:                                   # batch of one
            f = torch.from_numpy(fn(sub[0].cpu().numpy(), obj[0].cpu().numpy())).to(out.device)[None]
        else:
            return out
        return out + model.geo3d(f.to(out.dtype)).to(out.dtype)

    model.sampler.register_forward_hook(sampled)
    model.geo_encoder.register_forward_hook(add3d)


def run(model, batch: dict, targets=None, cues: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None):
    """RelSGG.forward on precomputed features: through the adapter when the head has one, with the 3D cues when
    it has the 3D branch (batch["pair3d"], or a cues(sub, obj) callable for one frame)."""
    batch = dict(batch)
    p3 = batch.pop("pair3d", None)
    if hasattr(model, "geo3d"):
        model._ctx3d["p3"], model._ctx3d["fn"] = p3, cues
    if targets is not None:
        batch["targets"] = targets
    if hasattr(model, "feat_adapter"):
        batch["precomputed_features"] = model.feat_adapter(batch["precomputed_features"])
    return model(None, **batch)


def head_state(model) -> dict:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith(HEAD_EXCLUDE)}


def prepare_for_training(model, symmetric: Sequence[bool]) -> None:
    """Freeze the backbone and install RelateAnything's own objective for a small closed vocabulary.

    The released objective uses soft-supervision tables over its 19K-phrase corpus (synonym weights, spatial
    inverses). For a handful of distinct 3DSSG predicates they reduce to: every predicate is only its own
    positive, no down-weighted negatives, no forced inverses; `symmetric` weights the direction hinge."""
    from relsgg.training.losses import PredicateOntology
    V = len(symmetric)
    onto = PredicateOntology([str(i) for i in range(V)], pos_w=torch.eye(V, dtype=torch.float16),
                             neg_lw=torch.zeros(V, V, dtype=torch.float16),
                             sym=torch.tensor([float(s) for s in symmetric]),
                             inverse_mask=torch.zeros(V, V, dtype=torch.bool))
    model.install_losses(onto, n_neg=V, hard_frac=0.5)
    model.backbone.requires_grad_(False)
    model.vocab_head.is_reparameterized = False      # the gate trains: alpha computed live from W
