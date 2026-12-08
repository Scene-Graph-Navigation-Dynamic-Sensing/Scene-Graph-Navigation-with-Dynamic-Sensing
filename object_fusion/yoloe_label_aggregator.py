"""One name per object from YOLOE's per-frame labels, and a panoptic-style cleanup of YOLOE's per-frame masks.

Prompt-free YOLOE names every detection in every frame, and the name of one physical object changes from frame to
frame (blur, truncation at the image border, a cushion seen as "pillow" then "cushion" then "sofa"). A track (BoT-SORT
id) or a fused 3D object collects many of these, and one name has to be chosen. Strategies (STRATEGIES):

  frame         no aggregation: every detection keeps its own label (the per-frame baseline)
  best_conf     the label of the single most confident detection
  majority      most frequent label (dtd_pipeline / object_fusion/track_label_voter.py)
  conf_vote     labels voted with their confidence
  quality_vote  confidence x view quality: a view counts half when its mask touches the image border (the object is
                cut off) and less when the mask is small (< 1% of the frame), the views where names go wrong most
  soft_vote     sum of each detection's top-k vocabulary probabilities, so second choices count too
                ("couch" 0.4 / "sofa" 0.35 in one frame both add evidence)
  synset_vote   conf_vote after merging labels that are the same WordNet synset (sofa = couch, pillow != cushion);
                the winner is the synset's most-voted surface word
  embed_nn      the mean of the object's YOLOE embeddings, named by its nearest vocabulary word (cosine with YOLOE's
                own text embeddings of its 4,585 words): the "decode the fused embedding" route, as NOVIC does with CLIP

Panoptic-style resolution (`panoptic_resolve`): the Mask2Former panoptic front end was the cleanest in
results/frontend_tests (93% frame precision, no pixel claimed twice) because every pixel belongs to exactly one
segment and a segment that loses most of its pixels to others is dropped. The same rule can be applied to YOLOE's
own masks: drop place / surface labels, then paint masks in an order and keep a mask only if it still owns at least
`keep_frac` of its pixels. order="score" is Mask2Former's (most confident first); order="small" paints small masks
first, so a laptop keeps its pixels and the desk under it keeps the rest, while a box around several objects loses
most of its area and is dropped (the group / nested-mask failure of YOLOE).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np

STRATEGIES = ("frame", "best_conf", "majority", "conf_vote", "quality_vote", "soft_vote", "synset_vote", "embed_nn")


def view_quality(mask: np.ndarray, conf: float, small_frac: float = 0.01) -> float:
    h, w = mask.shape
    border = mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
    size = min(1.0, float(np.sqrt(mask.sum() / (small_frac * h * w))))
    return conf * (0.5 if border else 1.0) * size


def synset_key(label: str) -> str:
    from evaluation.naming_judge import noun_senses
    s = noun_senses(label)
    return s[0].name() if s else label.lower()


class LabelEvidence:
    """Per-detection naming evidence for one object (a track or a fused object)."""
    __slots__ = ("label", "cls", "conf", "quality", "topk", "embedding")

    def __init__(self, label, cls, conf, quality, topk, embedding):
        self.label, self.cls, self.conf, self.quality, self.topk, self.embedding = label, cls, conf, quality, topk, embedding

    @classmethod
    def from_detection(cls, d) -> "LabelEvidence":
        return cls(d.label, d.cls, d.conf, view_quality(d.mask, d.conf), d.topk, d.embedding)


def aggregate(ev: list[LabelEvidence], strategy: str, names: dict | None = None,
              vocab_text: np.ndarray | None = None, exclude: frozenset | set = frozenset()) -> str:
    """One label for an object from its detections' evidence (strategy != 'frame'). Labels in `exclude` cannot
    win (nested-name suppression: a parent may not take its child's name); a detection whose label is excluded
    falls back to its best other top-k word."""
    if exclude:
        ev = [_without(e, exclude, names) for e in ev]
        ev = [e for e in ev if e is not None]
        if strategy == "embed_nn" and ev:
            sims = vocab_text @ mean_embedding(ev)
            for i in np.argsort(-sims):
                if str(names[int(i)]) not in exclude:
                    return str(names[int(i)])
    if not ev:
        return ""
    if strategy == "best_conf":
        return max(ev, key=lambda e: e.conf).label
    if strategy == "majority":
        c = Counter(e.label for e in ev)
        best = max(c.values())
        # ties go to the label with the larger summed confidence
        return max((lab for lab, n in c.items() if n == best),
                   key=lambda lab: sum(e.conf for e in ev if e.label == lab))
    if strategy in ("conf_vote", "quality_vote"):
        v = defaultdict(float)
        for e in ev:
            v[e.label] += e.conf if strategy == "conf_vote" else e.quality
        return max(v.items(), key=lambda kv: kv[1])[0]
    if strategy == "soft_vote":
        v = defaultdict(float)
        for e in ev:
            for i, p in e.topk:
                v[i] += p
        return str(names[max(v.items(), key=lambda kv: kv[1])[0]])
    if strategy == "synset_vote":
        v, words = defaultdict(float), defaultdict(Counter)
        for e in ev:
            k = synset_key(e.label)
            v[k] += e.conf
            words[k][e.label] += e.conf
        k = max(v.items(), key=lambda kv: kv[1])[0]
        return words[k].most_common(1)[0][0]
    if strategy == "embed_nn":
        m = np.mean([e.embedding for e in ev], 0)
        return str(names[int(np.argmax(vocab_text @ (m / max(np.linalg.norm(m), 1e-8))))])
    raise ValueError(f"unknown strategy {strategy}")


def vote_shares(ev: list[LabelEvidence], strategy: str = "quality_vote", names: dict | None = None) -> dict[str, float]:
    """Each label's share of the object's votes under `strategy` (sums to 1): the name's confidence and its
    alternatives. soft_vote counts top-k probabilities; majority one vote per detection; conf_vote / best_conf
    confidence; every other strategy the view-quality vote."""
    v = defaultdict(float)
    for e in ev:
        if strategy == "soft_vote" and names is not None:
            for i, p in e.topk:
                v[str(names[i])] += p
        else:
            v[e.label] += 1.0 if strategy == "majority" else e.conf if strategy in ("conf_vote", "best_conf") else e.quality
    total = sum(v.values())
    return {k: x / total for k, x in v.items()} if total > 0 else {}


def _without(e: LabelEvidence, exclude, names) -> LabelEvidence | None:
    if e.label not in exclude:
        return LabelEvidence(e.label, e.cls, e.conf, e.quality, [(i, p) for i, p in e.topk if str(names[i]) not in exclude]
                             if names is not None else e.topk, e.embedding)
    alt = [(i, p) for i, p in e.topk if names is not None and str(names[i]) not in exclude]
    if not alt:
        return None
    i, p = alt[0]
    return LabelEvidence(str(names[i]), i, p, e.quality * p / max(e.conf, 1e-6), alt, e.embedding)


def mean_embedding(ev: list[LabelEvidence]) -> np.ndarray:
    m = np.mean([e.embedding for e in ev], 0)
    return m / max(np.linalg.norm(m), 1e-8)


# ─── panoptic-style per-frame resolution ─────────────────────────────────────────────────────────────────────────

def drop_labels(dets: list, nonobject: frozenset | set) -> tuple[list, int]:
    keep = [d for d in dets if d.label.lower().strip() not in nonobject]
    return keep, len(dets) - len(keep)


def panoptic_resolve(dets: list, order: str = "small", keep_frac: float = 0.5, min_pixels: int = 50) -> tuple[list, int]:
    """Each pixel to one detection; a detection keeps only the pixels it owns and is dropped when it owns less
    than keep_frac of its mask. Returns (new detections with owned masks, number dropped)."""
    if not dets:
        return [], 0
    areas = np.array([d.mask.sum() for d in dets])
    idx = np.argsort(areas) if order == "small" else np.argsort([-d.conf for d in dets])
    owner = np.zeros(dets[0].mask.shape, bool)
    out, dropped = {}, 0
    for i in idx:
        m = dets[i].mask & ~owner
        n = int(m.sum())
        if areas[i] == 0 or n < keep_frac * areas[i] or n < min_pixels:
            dropped += 1
            continue
        owner |= m
        ys, xs = np.nonzero(m)
        out[i] = replace(dets[i], mask=m, bbox=np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32))
    return [out[i] for i in sorted(out)], dropped
