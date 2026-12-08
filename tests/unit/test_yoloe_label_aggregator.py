import numpy as np
import pytest

from object_fusion.yoloe_label_aggregator import (LabelEvidence, aggregate, drop_labels, mean_embedding,
                                                  panoptic_resolve, view_quality)
from perception.detection.yoloe_pf_embedder import PFDetection

NAMES = {0: "sofa", 1: "couch", 2: "pillow", 3: "cushion"}


def ev(label, conf, topk=(), quality=None, emb=None):
    cls = {v: k for k, v in NAMES.items()}[label]
    return LabelEvidence(label, cls, conf, conf if quality is None else quality, list(topk),
                         np.eye(4, dtype=np.float32)[cls] if emb is None else emb)


def det(mask, conf=0.5, label="sofa"):
    ys, xs = np.nonzero(mask)
    return PFDetection(bbox=np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32), mask=mask,
                       conf=conf, label=label, cls=0, topk=[(0, conf)], embedding=np.ones(4, np.float32) / 2)


def box_mask(y0, y1, x0, x1, shape=(40, 40)):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return m


def test_majority_counts_votes_and_breaks_ties_by_confidence():
    e = [ev("pillow", 0.9), ev("cushion", 0.3), ev("cushion", 0.3), ev("pillow", 0.2), ev("sofa", 0.95)]
    assert aggregate(e, "majority") == "pillow"          # 2 vs 2, pillow's summed confidence is higher
    assert aggregate(e, "best_conf") == "sofa"


def test_conf_vote_lets_few_confident_views_beat_many_weak_ones():
    e = [ev("pillow", 0.9), ev("pillow", 0.8), ev("cushion", 0.2), ev("cushion", 0.2), ev("cushion", 0.2)]
    assert aggregate(e, "majority") == "cushion"
    assert aggregate(e, "conf_vote") == "pillow"


def test_quality_vote_uses_view_quality_not_confidence():
    e = [ev("pillow", 0.9, quality=0.1), ev("cushion", 0.4, quality=0.4)]
    assert aggregate(e, "conf_vote") == "pillow"
    assert aggregate(e, "quality_vote") == "cushion"


def test_soft_vote_counts_second_choices():
    # argmax says sofa twice / couch once, but couch is a strong runner-up every time
    e = [ev("sofa", 0.40, topk=[(0, 0.40), (1, 0.38)]), ev("sofa", 0.41, topk=[(0, 0.41), (1, 0.39)]),
         ev("couch", 0.60, topk=[(1, 0.60), (0, 0.10)])]
    assert aggregate(e, "majority") == "sofa"
    assert aggregate(e, "soft_vote", NAMES) == "couch"


def test_embed_nn_names_the_mean_embedding():
    vocab_text = np.eye(4, dtype=np.float32)
    e = [ev("sofa", 0.9, emb=np.array([0.6, 0.8, 0, 0], np.float32)),
         ev("sofa", 0.9, emb=np.array([0.6, 0.8, 0, 0], np.float32))]
    assert aggregate(e, "embed_nn", NAMES, vocab_text) == "couch"
    assert np.isclose(np.linalg.norm(mean_embedding(e)), 1.0)


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        aggregate([ev("sofa", 0.5)], "nope")


def test_view_quality_penalises_border_and_small_masks():
    inner = box_mask(10, 30, 10, 30)
    edge = box_mask(0, 20, 10, 30)
    tiny = box_mask(20, 21, 20, 21)
    assert view_quality(inner, 1.0) == pytest.approx(1.0)
    assert view_quality(edge, 1.0) == pytest.approx(0.5)
    assert view_quality(tiny, 1.0) < 0.3


def test_drop_labels_is_case_insensitive():
    keep, n = drop_labels([det(box_mask(0, 5, 0, 5), label="Wall"), det(box_mask(5, 9, 5, 9))], {"wall"})
    assert n == 1 and [d.label for d in keep] == ["sofa"]


def test_panoptic_small_first_keeps_object_on_furniture_and_trims_the_furniture():
    table = det(box_mask(5, 35, 5, 35), conf=0.9, label="table")
    laptop = det(box_mask(10, 18, 10, 18), conf=0.3, label="laptop")
    out, dropped = panoptic_resolve([table, laptop], order="small", keep_frac=0.5)
    assert dropped == 0 and [d.label for d in out] == ["table", "laptop"]
    assert not (out[0].mask & out[1].mask).any()                  # every pixel owned once
    assert out[1].mask.sum() == laptop.mask.sum()
    # score order (Mask2Former's) lets the confident table swallow the laptop
    out, dropped = panoptic_resolve([table, laptop], order="score", keep_frac=0.5)
    assert dropped == 1 and [d.label for d in out] == ["table"]


def test_panoptic_drops_group_mask_covering_detected_objects():
    a = det(box_mask(5, 20, 5, 20), label="pillow")
    b = det(box_mask(5, 20, 22, 37), label="pillow")
    group = det(box_mask(4, 21, 4, 38), conf=0.95, label="sofa")  # box around both pillows
    out, dropped = panoptic_resolve([a, b, group], order="small", keep_frac=0.5)
    assert dropped == 1 and [d.label for d in out] == ["pillow", "pillow"]


def test_panoptic_updates_box_to_owned_pixels():
    big = det(box_mask(0, 20, 0, 40), label="sofa")
    small = det(box_mask(0, 20, 0, 10), label="pillow")
    out, _ = panoptic_resolve([big, small], order="small", keep_frac=0.5)
    sofa = next(d for d in out if d.label == "sofa")
    assert sofa.bbox.tolist() == [10, 0, 40, 20]


def test_exclude_falls_back_to_next_topk_word():
    e = [ev("pillow", 0.6, topk=[(2, 0.6), (0, 0.3)]), ev("pillow", 0.5, topk=[(2, 0.5), (0, 0.2)]),
         ev("cushion", 0.2, topk=[(3, 0.2)])]
    assert aggregate(e, "majority", NAMES) == "pillow"
    assert aggregate(e, "majority", NAMES, exclude={"pillow"}) == "sofa"
    assert aggregate(e, "soft_vote", NAMES, exclude={"pillow"}) == "sofa"
    vocab_text = np.eye(4, dtype=np.float32)
    assert aggregate(e, "embed_nn", NAMES, vocab_text, exclude={"pillow"}) != "pillow"


def test_vote_shares_sum_to_one_and_rank_the_winner_first():
    from object_fusion.yoloe_label_aggregator import vote_shares
    e = [ev("pillow", 0.9, topk=[(2, 0.9), (3, 0.1)], quality=0.8), ev("cushion", 0.3, topk=[(3, 0.3)], quality=0.2)]
    for s in ("quality_vote", "conf_vote", "majority", "soft_vote"):
        sh = vote_shares(e, s, NAMES)
        assert abs(sum(sh.values()) - 1) < 1e-6
        assert max(sh, key=sh.get) == "pillow"
    assert vote_shares([], "quality_vote") == {}
