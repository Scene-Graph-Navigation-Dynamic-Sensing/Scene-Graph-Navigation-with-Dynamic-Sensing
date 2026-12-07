"""Thing / stuff probe on YOLOE embeddings: the YOLO-only counterpart of scripts/train_stuff_probe.py (which used
NOVIC's CLIP node embeddings and was the best single check in the detection validation report, F1 0.554 -> 0.607).

Samples are per detection, not per node: every raw YOLOE-26x-seg-pf detection of a scene's 200 evaluation frames
is graded against the ray-cast GT instance map (scripts/eval_frontend_variants.py grade_frame) and kept as
stuff (>= 50% on wall / floor / ceiling, y = 1) or object (>= 50% on one countable object, y = 0); group, mixed and
unlabelled detections are left out. X = its 512-d YOLOE embedding (perception/detection/yoloe_pf_embedder.py).
Samples are cached per scene (data/cache/yoloe_probe_samples/<scene>.npz).

The probe for a scene is trained on the OTHER scenes only (--heldout), so it never scores a scene it saw. The
threshold is the lowest stuff probability that rejects at most --max_thing_reject of the training objects.

    HF_HUB_OFFLINE=1 python scripts/train_yoloe_stuff_probe.py --heldout room_0 --gpu 1
      -> configs/stuff_probe/yoloe_heldout_room_0.npz (w, b, threshold) + held-out metrics printed
    HF_HUB_OFFLINE=1 python scripts/train_yoloe_stuff_probe.py --gpu 1
      -> configs/stuff_probe/yoloe_all_replica.npz: all 8 scenes, for the pipeline on real videos
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

logger = logging.getLogger("yoloe_probe")
SCENES = ["office_0", "office_1", "office_2", "office_3", "office_4", "room_0", "room_1", "room_2"]
CACHE = REPO_ROOT / "data" / "cache" / "yoloe_probe_samples"


def scene_samples(scene: str, det, conf: float) -> tuple[np.ndarray, np.ndarray, list[str]]:
    path = CACHE / f"{scene}_c{conf:.2f}.npz"
    if path.exists():
        d = np.load(path, allow_pickle=True)
        return d["X"], d["y"], list(d["labels"])
    from evaluation.replica_gt import load_replica_gt
    from scripts.eval_frontend_variants import GT_ROOT, KIND, final_config, grade_frame, gt_id_maps, load_frames
    cfg = final_config()
    frames, K = load_frames(scene, cfg["detection"].get("enhance"))
    gt_ids = gt_id_maps(scene, frames, K)
    gt = load_replica_gt(GT_ROOT / scene)
    lut = np.zeros(int(max(max(gt.objects), gt_ids.max())) + 1, np.int64)
    for o, v in gt.objects.items():
        lut[o] = KIND[v["kind"]]
    X, y, labels = [], [], []
    for fi, f in enumerate(frames):
        dets = det.detect(f["rgb"])
        if not dets:
            continue
        fr = grade_frame({"masks": np.stack([d.mask for d in dets])}, gt_ids[fi].astype(np.int64), lut)
        for d, g in zip(dets, fr["grades"]):
            if g in ("object", "stuff"):
                X.append(d.embedding)
                y.append(int(g == "stuff"))
                labels.append(d.label)
    X, y = np.stack(X).astype(np.float32), np.array(y, np.int8)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, X=X, y=y, labels=np.array(labels, dtype=object))
    logger.info("%s: %d samples (%d stuff)", scene, len(y), int(y.sum()))
    return X, y, labels


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heldout", nargs="*", default=[], help="scene(s) left out of training (none: all 8 scenes, "
                                                            "the probe for real use)")
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--weights", default="/home/ravindu/SceneGraphNav/external/Scene-Graph-Generation/yoloe-26x-seg-pf.pt")
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--img_size", type=int, default=1024)
    ap.add_argument("--max_thing_reject", type=float, default=0.02)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    from object_fusion._dovsg_import import ensure_dovsg_importable
    from scripts.eval_frontend_variants import final_config
    ensure_dovsg_importable(final_config()["external"]["scene_graph_generation_root"])
    from perception.detection.yoloe_pf_embedder import YOLOEPromptFree
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    det = YOLOEPromptFree(args.weights, None, args.conf, 0.5, args.img_size, "cuda",
                          projection_cache=str(REPO_ROOT / "data" / "cache" / (Path(args.weights).stem + ".textproj.npz")))
    data = {s: scene_samples(s, det, args.conf) for s in SCENES}
    train = [s for s in SCENES if s not in args.heldout]
    X = np.concatenate([data[s][0] for s in train])
    y = np.concatenate([data[s][1] for s in train])
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(X, y)
    w, b = clf.coef_[0].astype(np.float32), float(clf.intercept_[0])
    p_train = 1 / (1 + np.exp(-(X @ w + b)))
    thr = float(np.quantile(p_train[y == 0], 1 - args.max_thing_reject))
    res = {"train_scenes": train, "heldout": args.heldout, "threshold": thr, "train_samples": int(len(y)),
           "train_stuff": int(y.sum()), "train_auc": float(roc_auc_score(y, p_train))}
    for s in args.heldout:
        Xh, yh, _ = data[s]
        ph = 1 / (1 + np.exp(-(Xh @ w + b)))
        res[s] = {"samples": int(len(yh)), "stuff": int(yh.sum()), "auc": float(roc_auc_score(yh, ph)),
                  "stuff_rejected": float((ph[yh == 1] > thr).mean()), "objects_rejected": float((ph[yh == 0] > thr).mean())}
    out = Path(args.out) if args.out else REPO_ROOT / "configs" / "stuff_probe" / (
        f"yoloe_heldout_{'_'.join(args.heldout)}.npz" if args.heldout else "yoloe_all_replica.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, w=w, b=np.float32(b), threshold=np.float32(thr))
    res["out"] = str(out)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
