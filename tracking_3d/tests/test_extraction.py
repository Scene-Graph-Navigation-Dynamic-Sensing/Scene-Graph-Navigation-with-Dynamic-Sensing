"""Live feature extraction must reproduce the detection cache the evaluation used (first frames of one sequence).

Tokens, SigLIP embeddings, pooled feature maps, masks and depth match. Centroids match within 3 cm: the caches were
built with an earlier version of the 3D lifting (point subsampling), so the live geometry differs by 1-2 cm.

  python -m tracking_3d.tests.test_extraction [sequence] [n_frames]      (GPU; needs the cache and the sequence)
"""
import os
import sys

import numpy as np

CACHE = os.environ.get("TRACKING_3D_CACHE", "outputs/unified_sg/cache")


def check(name="living_room_s0_ep005", n_frames=20):
    from tracking_3d.config import FeatureConfig
    from tracking_3d.data.cache import CachedSequence, find
    from tracking_3d.data.sources import open_episode
    from tracking_3d.detection import SourceMasks
    from tracking_3d.features.extract import FeatureExtractor
    seq = CachedSequence(find(CACHE, name))
    ep = open_episode(name)
    cfg = FeatureConfig()
    fx, det = FeatureExtractor(cfg), SourceMasks(ep, cfg.min_mask_px)
    worst = dict(token=1.0, sig=1.0, centroid=0.0, fmap=1.0)
    for fi in range(min(n_frames, len(seq))):
        f = int(seq.frames[fi])
        rgb = ep.rgb(f)
        masks, ids, _ = det.masks(f, rgb)
        rec = fx(fi, rgb, ep.depth(f), ep.pose(f), ep.K, masks, ids)
        rows = seq.rows[fi]
        assert [d.gt_id for d in rec.detections] == seq.gt_id[rows].tolist(), f"frame {f}: other detections"
        for d, r in zip(rec.detections, rows):
            c = seq.detection(r)
            worst["token"] = min(worst["token"], float(d.token @ c.token))
            worst["sig"] = min(worst["sig"], float(d.sig @ c.sig / np.linalg.norm(c.sig)))
            worst["centroid"] = max(worst["centroid"], float(np.linalg.norm(d.centroid - c.centroid)))
            assert (d.mask_q == c.mask_q).all()
        a, b = rec.frame.fmap.astype(np.float32).ravel(), np.asarray(seq.fmap[fi], np.float32).ravel()
        worst["fmap"] = min(worst["fmap"], float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
        assert (rec.frame.depth_q == seq.depth_q[fi]).all()
    print(name, {k: round(v, 5) for k, v in worst.items()})
    assert worst["token"] > 0.999 and worst["sig"] > 0.999 and worst["centroid"] < 0.03 and worst["fmap"] > 0.999
    return worst


def test_extraction():
    check()


if __name__ == "__main__":
    check(*(sys.argv[1:2] or ["living_room_s0_ep005"]), *(int(x) for x in sys.argv[2:3]))
