"""RelateAnything with a frozen backbone: loading, the fine-tuned head, the training objective.

The backbone (RelateAnything's fine-tuned DINOv3 ViT-S+/16 and its layer combiner) is frozen,
so its feature map is computed once per frame (relations/features.py) and the head runs on it
through RelSGG.forward(precomputed_features=...). A fine-tuned checkpoint holds only the head.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import torch

from unified_sg.ra import ra_checkpoint   # puts the RelateAnything checkout on sys.path

# Feature sources: "ra" = RelateAnything's own fine-tuned DINOv3, read at layers -6/-3/-1 (fused), 448 px;
# "tracker" = the tracker's DINOv3 (Meta's pretrained ViT-S+/16, not fine-tuned), last layer, 672 px,
# exactly what tracking_3d/features/dino.py computes per frame.
FEATS = {"ra": "feats.npy", "tracker": "feats_tracker.npy"}

IMG_SIZE = 448                              # RelateAnything's inference resolution (api.RelateAnything)
HEAD_EXCLUDE = ("backbone.", "vocab_head.W", "vocab_head.alpha", "W_obj")


def load(vocab: Sequence[str], head: Optional[Path] = None, device: str = "cuda"):
    """RelateAnything (original weights, or with the fine-tuned head from `head`), vocabulary set.

    The original model keeps its calibration.json; a fine-tuned head has none (the identity),
    which changes no ranking."""
    from relsgg import RelateAnything
    from relsgg.scoring import ScoreContract
    ra = RelateAnything.from_checkpoint(ra_checkpoint(), list(vocab), device=device, img_size=IMG_SIZE)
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
        ra.set_vocabulary(list(vocab))     # recompute the routing weights with the trained gate
        ra._set_contract(ScoreContract())
    ra.model.eval()
    return ra


def add_adapter(model) -> None:
    """LayerNorm + linear (identity at start) between cached features from another backbone and the head.
    RelateAnything's fused map is a weighted sum of LayerNorm-ed layers; this maps the tracker's
    last-layer features onto the same footing and lets training correct the rest."""
    d = model.backbone.d_model
    lin = torch.nn.Linear(d, d)
    torch.nn.init.eye_(lin.weight)
    torch.nn.init.zeros_(lin.bias)
    model.feat_adapter = torch.nn.Sequential(torch.nn.LayerNorm(d), lin).to(next(model.parameters()).device)


K3 = 19          # relations/geometry3d.py's 18 pair features + 1 "3D known for this pair" flag


class Geo3D(torch.nn.Module):
    """3D pair cues -> an addition to RelateAnything's 2D geometry embedding (geo_feat, d_model).

    The output layer starts at zero, so a head with this branch starts exactly where it was trained
    without it. geo_feat feeds the pair embedding (pair_proj, then the transformers) and the spatial
    query expert (spa_proj), so both see the 3D cues."""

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
    """Attach Geo3D with forward hooks: the sampler hook records which pairs were sampled, the
    geometry-encoder hook adds the 3D embedding of those pairs. RelateAnything's code is not changed
    and its parameter names stay the same; the new weights are geo3d.*"""
    model.geo3d = Geo3D(model.config.d_model).to(next(model.parameters()).device)
    model._ctx3d = {}

    def sampled(_m, _inp, out):
        model._ctx3d["sub"], model._ctx3d["obj"] = out[0], out[1]

    def add3d(_m, _inp, out):
        p3 = model._ctx3d.get("p3")
        if p3 is None:
            return out
        sub, obj = model._ctx3d["sub"], model._ctx3d["obj"]
        b = torch.arange(sub.shape[0], device=sub.device).unsqueeze(1).expand_as(sub)
        return out + model.geo3d(p3[b, sub, obj].to(out.dtype)).to(out.dtype)

    model.sampler.register_forward_hook(sampled)
    model.geo_encoder.register_forward_hook(add3d)


def run(model, batch: dict, targets=None):
    """RelSGG.forward on cached features (through the adapter when the head has one; with the 3D
    pair cues when the head has the 3D branch and the batch carries them)."""
    batch = dict(batch)
    p3 = batch.pop("pair3d", None)
    if hasattr(model, "geo3d"):
        model._ctx3d["p3"] = p3
    if targets is not None:
        batch["targets"] = targets
    if hasattr(model, "feat_adapter"):
        batch["precomputed_features"] = model.feat_adapter(batch["precomputed_features"])
    return model(None, **batch)


def head_state(model) -> dict:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith(HEAD_EXCLUDE)}


def prepare_for_training(model, symmetric: Sequence[bool]) -> None:
    """Freeze the backbone, install RelateAnything's own objective for a small closed vocabulary.

    The released objective needs soft-supervision tables over its 19K-phrase corpus (synonym
    weights, spatial inverses). For a handful of distinct 3DSSG predicates they reduce to: every
    predicate is only its own positive, no down-weighted negatives, no forced inverses; `symmetric`
    weights the direction hinge (close by, connected to)."""
    from relsgg.training.losses import PredicateOntology
    V = len(symmetric)
    onto = PredicateOntology([str(i) for i in range(V)], pos_w=torch.eye(V, dtype=torch.float16),
                             neg_lw=torch.zeros(V, V, dtype=torch.float16),
                             sym=torch.tensor([float(s) for s in symmetric]),
                             inverse_mask=torch.zeros(V, V, dtype=torch.bool))
    model.install_losses(onto, n_neg=V, hard_frac=0.5)
    model.backbone.requires_grad_(False)
    model.vocab_head.is_reparameterized = False      # the gate trains: alpha computed live from W
