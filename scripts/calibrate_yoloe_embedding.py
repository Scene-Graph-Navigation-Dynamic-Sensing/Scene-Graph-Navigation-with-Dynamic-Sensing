#!/usr/bin/env python3
"""YOLOE values for every threshold that was tuned on CLIP embeddings (semantic_decoding.embedding "yoloe").

YOLOE's 512-d detection embedding and CLIP DFN5B ViT-H's 1024-d crop embedding put cosines on different scales, so a
CLIP threshold means nothing for YOLOE. This script measures both on the SAME detections of the 8 Replica scenes
(the pipeline's yoloe_clean detector and BoT-SORT, 200 frames each, ground-truth object id per pixel ray-cast through
the semantic mesh) and carries each CLIP threshold over to the YOLOE value at the same operating point.

  collect (GPU, per scene)   per detection: YOLOE embedding, CLIP embedding of the pipeline's crop, track id, GT object
                             (dominant id under the mask, purity), GT class and kind, YOLOE label, 3D points; and the
                             text embeddings of YOLOE's vocabulary + the GT / search classes in both text towers
  analyze (CPU, all scenes)  pairs, operating points, report.md + thresholds.json

Pairs. Tracks of >= 3 detections whose detections agree on one countable GT object (purity >= 0.6) are "objects";
their embedding is the normalised mean of their detections' (what fusion keeps). Two objects within 0.3 m of each
other are a pair: positive when the same GT object (one object split into two tracks), negative otherwise (a
neighbour). geo = the larger share of one's points within 2 cm of the other's (online/observe.py _same).
Detection-to-object pairs (fusion's decision) pair a detection with a nearby object of ANOTHER track.

Operating point. For a CLIP threshold t on a score s (cosine, or 0.3 geo + 0.7 cosine as the rule computes it):
FPR = share of negatives with s >= t, TPR = share of positives. The YOLOE threshold is the one with the same FPR
("equal_fpr": the same rate of wrong merges / matches), unless CLIP's FPR rests on fewer than MIN_NEG_HITS negatives,
then the one with the same TPR ("equal_tpr").

Search (task_planning/object_search.py): target_probs()'s softmax temperature is fitted by maximum likelihood on
detections of countable objects against the scene's classes + EXTRA_CLASSES, for both spaces; YOLOE's logit_scale
is its fitted value times CLIP's 100 / CLIP's fitted value, so min_prob keeps its meaning. The instance margins
(0.03, 0.05) are carried over like the thresholds, on detections of the frames' second half against object means
from the first half (the memory).

Text (label_mapper synonym_similarity, merge_similarity_threshold): positives are two lemmas of one WordNet synset
among YOLOE's vocabulary nouns, negatives two random vocabulary nouns.

    CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 python scripts/calibrate_yoloe_embedding.py collect --scenes room_0 room_1
    python scripts/calibrate_yoloe_embedding.py analyze
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

logger = logging.getLogger("calibrate_yoloe")
OUT = REPO_ROOT / "results" / "yoloe_embedding_calibration"
SCENES = ["office_0", "office_1", "office_2", "office_3", "office_4", "room_0", "room_1", "room_2"]
MAX_POINTS = 400            # 3D points kept per detection
PURITY = 0.6
NEAR_M = 0.3
GEO_R = 0.02
MIN_NEG_HITS = 20

# (name, where, CLIP value, score kind, pair set)
THRESHOLDS = [
    ("object_fusion.sim_threshold", "fusion: detection joins an object", 0.55, "combined", "det_obj"),
    ("object_fusion.min_merge_cosine", "fusion: a merge also needs this cosine (merge_fixes)", 0.75, "cosine", "det_obj"),
    ("object_fusion.track_split_cosine", "fusion: a track splits below this (merge_fixes)", 0.6, "cosine", "det_obj"),
    ("object_fusion.fragment_embedding_similarity", "fusion: fragments merged", 0.75, "cosine", "obj_obj"),
    ("covis_update.obs_identity_threshold", "change detection: two window objects are one", 0.55, "combined", "obj_obj"),
    ("covis_update.obs_same_name_cosine", "change detection: same name, same place, this alike", 0.6, "cosine", "obj_obj"),
    ("covis_update.match_threshold", "change detection: a new object explains a memory object", 0.75, "combined", "obj_obj"),
    ("covis_update.explain_cosine", "change detection: touching and this alike explains", 0.85, "cosine", "obj_obj"),
    ("covis_update.delta", "change detection: absent object matched as moved", 0.75, "combined", "obj_obj"),
    ("covis_update.delta_weak", "change detection: weak object matched as moved", 0.8, "combined", "obj_obj"),
]


# ─── collect ────────────────────────────────────────────────────────────────────────────────────────────────────

def collect_scene(scene: str, cfg: dict, detector, clip, max_frames: int | None):
    from evaluation.replica_gt import load_replica_gt
    from scripts.eval_frontend_variants import GT_ROOT, gt_id_maps, load_frames
    from semantic_decoding.novic.crop_utils import extract_crop

    sem = cfg["semantic_decoding"]
    frames, K = load_frames(scene, cfg["detection"].get("enhance"))
    frames = frames[:max_frames] if max_frames else frames
    ids = gt_id_maps(scene, frames, K)
    gt = load_replica_gt(GT_ROOT / scene)
    detector.reset()
    rows = defaultdict(list)
    t_det = t_clip = 0.0
    for fi, f in enumerate(frames):
        t = time.time()
        dets = detector.track(f["rgb"])
        t_det += time.time() - t
        if not dets:
            continue
        crops = [extract_crop(f["rgb"], d.bbox, d.mask, mode=sem["crop_mode"], padding_px=sem["crop_padding_px"],
                              padding_frac=sem.get("crop_padding_frac")) for d in dets]
        t = time.time()
        ce = clip.embed_crops(crops)
        t_clip += time.time() - t
        gid = ids[fi]
        depth, c2w = f["depth"], f["c2w"]
        for d, c in zip(dets, ce):
            m = d.mask.astype(bool)
            under = gid[m]
            under = under[under > 0]
            if len(under):
                vals, cnt = np.unique(under, return_counts=True)
                oid, pur = int(vals[cnt.argmax()]), float(cnt.max() / m.sum())
            else:
                oid, pur = 0, 0.0
            v, u = np.nonzero(m & (depth > 0))
            if len(u) > MAX_POINTS:
                sel = np.random.default_rng(fi).choice(len(u), MAX_POINTS, replace=False)
                v, u = v[sel], u[sel]
            z = depth[v, u]
            cam = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
            pts = (cam @ c2w[:3, :3].T + c2w[:3, 3]).astype(np.float32)
            rows["frame"].append(fi)
            rows["track"].append(int(d.track_id))
            rows["gt"].append(oid)
            rows["purity"].append(pur)
            rows["kind"].append(gt.kind(oid) if oid else "none")
            rows["gt_class"].append(gt.label(oid) if oid else "")
            rows["label"].append(d.label)
            rows["conf"].append(float(d.conf))
            rows["yoloe"].append(np.asarray(d.embedding, np.float32))
            rows["clip"].append(np.asarray(c, np.float32))
            rows["points"].append(pts)
        if fi % 50 == 0:
            logger.info("%s frame %d/%d: %d detections so far", scene, fi + 1, len(frames), len(rows["frame"]))
    n = len(rows["frame"])
    offsets = np.cumsum([0] + [len(p) for p in rows["points"]])
    np.savez_compressed(
        OUT / "collect" / f"{scene}.npz",
        frame=np.array(rows["frame"]), track=np.array(rows["track"]), gt=np.array(rows["gt"]),
        purity=np.array(rows["purity"], np.float32), kind=np.array(rows["kind"]), gt_class=np.array(rows["gt_class"]),
        label=np.array(rows["label"]), conf=np.array(rows["conf"], np.float32),
        yoloe=np.stack(rows["yoloe"]), clip=np.stack(rows["clip"]),
        points=np.concatenate(rows["points"]) if n else np.zeros((0, 3), np.float32), offsets=offsets,
        classes=np.array(sorted(set(gt.vocabulary))))
    logger.info("%s: %d detections, %d frames; YOLOE + tracking %.1f s, CLIP %.1f s", scene, n, len(frames), t_det, t_clip)
    return {"scene": scene, "detections": n, "frames": len(frames), "yoloe_s": round(t_det, 1), "clip_s": round(t_clip, 1)}


def collect_text(cfg: dict, detector, clip):
    """Text embeddings, both towers: YOLOE's vocabulary, the GT classes and the search's extra classes."""
    from evaluation.replica_gt import load_replica_gt
    from scripts.eval_frontend_variants import GT_ROOT
    from semantic_decoding.yoloe_embedder import YOLOEEmbedder
    from task_planning.object_search import EXTRA_CLASSES

    words = [detector.names[i] for i in range(len(detector.names))]
    classes = set(EXTRA_CLASSES)
    for s in SCENES:
        classes |= set(load_replica_gt(GT_ROOT / s).vocabulary)
    words = sorted(set(words) | classes)
    ye = YOLOEEmbedder.from_config(cfg["semantic_decoding"], cfg["detection"])
    y = ye.embed_text(words)
    c = np.concatenate([np.asarray(clip.embed_text(words[i:i + 256]), np.float32) for i in range(0, len(words), 256)])
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    np.savez_compressed(OUT / "collect" / "text.npz", words=np.array(words), yoloe=y, clip=c)
    logger.info("text: %d words", len(words))


def cmd_collect(args):
    import yaml

    from scripts.run_static_scene_graph import build_detector
    from semantic_decoding.clip_embedder import CLIPEmbedder

    (OUT / "collect").mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(REPO_ROOT / args.config))
    detector = build_detector(cfg["detection"])
    sem = cfg["semantic_decoding"]
    clip = CLIPEmbedder(novic_dir=sem["novic_dir"], checkpoint_path=sem["novic_checkpoint"], device="cuda",
                        embedding_batch_size=32)
    stats = []
    for s in args.scenes:
        if (OUT / "collect" / f"{s}.npz").exists() and not args.force:
            logger.info("%s already collected", s)
            continue
        stats.append(collect_scene(s, cfg, detector, clip, args.max_frames))
    if args.text and (args.force or not (OUT / "collect" / "text.npz").exists()):
        collect_text(cfg, detector, clip)
    if stats:
        (OUT / "collect" / f"timing_{'_'.join(args.scenes)}.json").write_text(json.dumps(stats, indent=1))


# ─── analyze ────────────────────────────────────────────────────────────────────────────────────────────────────

def _unit(x):
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def load_scene(path: Path) -> dict:
    d = dict(np.load(path, allow_pickle=False))
    off = d.pop("offsets")
    pts = d.pop("points")
    d["pts"] = [pts[off[i]:off[i + 1]] for i in range(len(off) - 1)]
    d["scene"] = path.stem
    return d


def objects_of(d: dict, frames: np.ndarray | None = None) -> list[dict]:
    """Tracks of >= 3 detections agreeing on one countable GT object, as fused objects (mean embeddings)."""
    from scipy.spatial import cKDTree
    sel = np.ones(len(d["frame"]), bool) if frames is None else np.isin(d["frame"], frames)
    by_track = defaultdict(list)
    for i in np.nonzero(sel & (d["track"] >= 0))[0]:
        by_track[int(d["track"][i])].append(i)
    out = []
    for t, idx in by_track.items():
        if len(idx) < 3:
            continue
        idx = np.array(idx)
        good = (d["purity"][idx] >= 0.5) & (d["gt"][idx] > 0)
        if not good.any():
            continue
        g = Counter(d["gt"][idx][good].tolist()).most_common(1)[0]
        if g[1] / len(idx) < PURITY or d["kind"][idx][d["gt"][idx] == g[0]][0] != "countable":
            continue
        pts = np.concatenate([d["pts"][i] for i in idx])
        if len(pts) > 3000:
            pts = pts[np.random.default_rng(t).choice(len(pts), 3000, replace=False)]
        out.append({"track": t, "gt": g[0], "idx": idx, "pts": pts, "tree": cKDTree(pts), "centre": pts.mean(0),
                    "yoloe": _unit(_unit(d["yoloe"][idx]).mean(0)), "clip": _unit(_unit(d["clip"][idx]).mean(0)),
                    "gt_class": str(d["gt_class"][idx][d["gt"][idx] == g[0]][0])})
    return out


def _geo(a_pts, a_tree, b_pts, b_tree) -> float:
    ab = float(np.isfinite(b_tree.query(a_pts, distance_upper_bound=GEO_R)[0]).mean())
    ba = float(np.isfinite(a_tree.query(b_pts, distance_upper_bound=GEO_R)[0]).mean())
    return max(ab, ba)


def _near(a_tree, b_pts) -> bool:
    return bool(np.isfinite(a_tree.query(b_pts[:: max(1, len(b_pts) // 300)], distance_upper_bound=NEAR_M)[0]).any())


def pairs_obj_obj(objs: list[dict]) -> dict:
    out = defaultdict(list)
    for i in range(len(objs)):
        for j in range(i + 1, len(objs)):
            a, b = objs[i], objs[j]
            if np.linalg.norm(a["centre"] - b["centre"]) > 3.0 or not _near(a["tree"], b["pts"]):
                continue
            out["pos"].append(a["gt"] == b["gt"])
            out["geo"].append(_geo(a["pts"], a["tree"], b["pts"], b["tree"]))
            out["yoloe"].append(float(a["yoloe"] @ b["yoloe"]))
            out["clip"].append(float(a["clip"] @ b["clip"]))
    return {k: np.array(v) for k, v in out.items()}


def pairs_det_obj(d: dict, objs: list[dict], per_obj: int = 40, seed: int = 0) -> dict:
    """Detections of each object (a sample) against every other nearby object."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    out = defaultdict(list)
    for a in objs:
        sample = a["idx"] if len(a["idx"]) <= per_obj else rng.choice(a["idx"], per_obj, replace=False)
        for i in sample:
            p = d["pts"][i]
            if len(p) < 20:
                continue
            tree = cKDTree(p)
            for b in objs:
                if b is a or np.linalg.norm(a["centre"] - b["centre"]) > 3.0 or not _near(b["tree"], p):
                    continue
                out["pos"].append(a["gt"] == b["gt"])
                out["geo"].append(_geo(p, tree, b["pts"], b["tree"]))
                out["yoloe"].append(float(_unit(d["yoloe"][i]) @ b["yoloe"]))
                out["clip"].append(float(_unit(d["clip"][i]) @ b["clip"]))
    return {k: np.array(v) for k, v in out.items()}


def _cat(parts: list[dict]) -> dict:
    return {k: np.concatenate([p[k] for p in parts if k in p and len(p[k])]) for k in ("pos", "geo", "yoloe", "clip")}


def auc(pos, neg) -> float:
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / max(len(pos) * len(neg), 1))


def carry_over(clip_pos, clip_neg, y_pos, y_neg, t: float) -> dict:
    fpr = float((clip_neg >= t).mean())
    tpr = float((clip_pos >= t).mean())
    hits = int((clip_neg >= t).sum())
    t_fpr = float(np.quantile(y_neg, 1 - fpr)) if 0 < fpr < 1 else (float(y_neg.max()) + 1e-3 if fpr == 0 else float(y_neg.min()))
    t_tpr = float(np.quantile(y_pos, 1 - tpr)) if 0 < tpr < 1 else float(y_pos.min())
    rule = "equal_fpr" if hits >= MIN_NEG_HITS else "equal_tpr"
    ty = t_fpr if rule == "equal_fpr" else t_tpr
    return {"clip": t, "clip_fpr": round(fpr, 4), "clip_tpr": round(tpr, 4), "clip_neg_hits": hits,
            "yoloe_equal_fpr": round(t_fpr, 4), "yoloe_equal_tpr": round(t_tpr, 4), "rule": rule, "yoloe": round(ty, 3),
            "yoloe_fpr": round(float((y_neg >= ty).mean()), 4), "yoloe_tpr": round(float((y_pos >= ty).mean()), 4)}


def score_of(P: dict, space: str, kind: str) -> np.ndarray:
    return P[space] if kind == "cosine" else 0.3 * P["geo"] + 0.7 * P[space]


def fit_scale(sims: np.ndarray, target: np.ndarray) -> float:
    """Maximum-likelihood softmax scale for logits = s * cosine (1-D search, log-spaced)."""
    best = (np.inf, 1.0)
    for s in np.exp(np.linspace(np.log(5), np.log(500), 400)):
        z = s * sims
        z -= z.max(1, keepdims=True)
        nll = -(z[np.arange(len(z)), target] - np.log(np.exp(z).sum(1))).mean()
        if nll < best[0]:
            best = (nll, float(s))
    return best[1]


def search_calibration(scenes: list[dict], text: dict) -> dict:
    from task_planning.object_search import EXTRA_CLASSES, SEARCH_PARAMS, instance_margin, target_probs
    widx = {w: i for i, w in enumerate(text["words"].tolist())}
    S = {"yoloe": [], "clip": []}
    T = []
    hits = {"yoloe": Counter(), "clip": Counter()}
    margins = {"yoloe": {"pos": [], "neg": []}, "clip": {"pos": [], "neg": []}}
    for d in scenes:
        classes = sorted(set(d["classes"].tolist()) | set(EXTRA_CLASSES))
        classes = [c for c in classes if c in widx]
        ci = {c: k for k, c in enumerate(classes)}
        ok = np.array([(k == "countable" and p >= 0.5 and g in ci) for k, p, g in
                       zip(d["kind"], d["purity"], d["gt_class"])])
        idx = np.nonzero(ok)[0]
        if not len(idx):
            continue
        tgt = np.array([ci[g] for g in d["gt_class"][idx]])
        T.append(tgt)
        for sp in ("yoloe", "clip"):
            ct = text[sp][[widx[c] for c in classes]]
            S[sp].append((_unit(d[sp][idx]) @ ct.T, ct, idx))
        # instance margin: memory = objects of the first half, crops = detections of the second half
        n = int(d["frame"].max()) + 1
        mem = objects_of(d, np.arange(n // 2))
        if len(mem) < 3:
            continue
        test = np.nonzero((d["frame"] >= n // 2) & (d["purity"] >= 0.5) & (d["kind"] == "countable"))[0]
        mgt = np.array([o["gt"] for o in mem])
        for g in np.unique(mgt):
            is_t = mgt == g
            for sp in ("yoloe", "clip"):
                nodes = np.stack([o[sp] for o in mem])
                m = instance_margin(_unit(d[sp][test]), nodes, is_t)
                pos = d["gt"][test] == g
                margins[sp]["pos"].append(m[pos])
                margins[sp]["neg"].append(m[~pos])
    target = np.concatenate(T)
    out = {}
    # every scene has its own class list: one matrix, padded with cosine -10 (never the answer)
    for sp in ("yoloe", "clip"):
        width = max(s.shape[1] for s, _, _ in S[sp])
        mat = np.full((len(target), width), -10.0, np.float32)
        r = 0
        for s, _, _ in S[sp]:
            mat[r:r + len(s), :s.shape[1]] = s
            r += len(s)
        out[f"{sp}_scale_ml"] = round(fit_scale(mat, target), 2)
    scale_y = round(out["yoloe_scale_ml"] * SEARCH_PARAMS["clip"]["logit_scale"] / out["clip_scale_ml"], 1)
    out["yoloe_logit_scale"] = scale_y
    # name test with each space's scale: target wins with p >= min_prob
    for sp, sc in (("clip", SEARCH_PARAMS["clip"]["logit_scale"]), ("yoloe", scale_y)):
        r = 0
        for s, _, _ in S[sp]:
            tg = target[r:r + len(s)]
            r += len(s)
            for k in range(len(s)):
                logits = sc * s[k]
                p = np.exp(logits - logits.max())
                p /= p.sum()
                win = p.argmax() == tg[k]
                hits[sp]["n"] += 1
                hits[sp]["top1"] += int(win)
                hits[sp]["p>=0.5"] += int(win and p[tg[k]] >= 0.5)
                hits[sp]["p>=0.3"] += int(win and p[tg[k]] >= 0.3)
    out["name_test"] = {sp: {k: round(v / hits[sp]["n"], 4) for k, v in hits[sp].items() if k != "n"} | {"n": hits[sp]["n"]}
                        for sp in hits}
    mp = {sp: {k: np.concatenate(v) for k, v in margins[sp].items()} for sp in margins}
    out["instance_margin"] = {name: carry_over(mp["clip"]["pos"], mp["clip"]["neg"], mp["yoloe"]["pos"], mp["yoloe"]["neg"], t)
                              for name, t in (("min_margin", 0.03), ("strong_margin", 0.05))}
    out["instance_margin_auc"] = {sp: round(auc(mp[sp]["pos"], mp[sp]["neg"]), 4) for sp in mp}
    return out


def text_calibration(text: dict) -> dict:
    from nltk.corpus import wordnet as wn
    words = text["words"].tolist()
    widx = {w: i for i, w in enumerate(words)}
    pos = set()
    for w in words:
        for syn in wn.synsets(w.replace(" ", "_"), pos=wn.NOUN)[:1]:
            lem = {l.name().replace("_", " ").lower() for l in syn.lemmas()}
            for o in lem:
                if o != w and o in widx:
                    pos.add(tuple(sorted((widx[w], widx[o]))))
    pos = np.array(sorted(pos))
    rng = np.random.default_rng(0)
    neg = rng.integers(0, len(words), (20000, 2))
    neg = neg[neg[:, 0] != neg[:, 1]]
    out = {"synonym_pairs": int(len(pos)), "random_pairs": int(len(neg))}
    sims = {}
    for sp in ("yoloe", "clip"):
        E = text[sp]
        sims[sp] = (np.sum(E[pos[:, 0]] * E[pos[:, 1]], 1), np.sum(E[neg[:, 0]] * E[neg[:, 1]], 1))
        out[f"{sp}_auc"] = round(auc(*sims[sp]), 4)
    for name, t in (("label_mapper.synonym_similarity", 0.8), ("label_mapper.merge_similarity_threshold", 0.9)):
        out[name] = carry_over(sims["clip"][0], sims["clip"][1], sims["yoloe"][0], sims["yoloe"][1], t)
    return out


def track_probe_scores(scenes: list[dict], W, b) -> tuple[np.ndarray, np.ndarray]:
    """p(stuff) of a probe on the mean YOLOE embedding of every track (>= 3 detections) whose detections are mostly
    one kind: (object tracks, structural tracks)."""
    thing, stuff = [], []
    for d in scenes:
        by_track = defaultdict(list)
        for i in np.nonzero(d["track"] >= 0)[0]:
            by_track[int(d["track"][i])].append(i)
        for idx in by_track.values():
            if len(idx) < 3:
                continue
            idx = np.array(idx)
            kinds = Counter(d["kind"][idx][d["purity"][idx] >= 0.5].tolist())
            if not kinds:
                continue
            k = kinds.most_common(1)[0][0]
            p = 1 / (1 + np.exp(-(_unit(_unit(d["yoloe"][idx]).mean(0)) @ W + b)))
            (thing if k == "countable" else stuff if k == "structural" else []).append(float(p))
    return np.array(thing), np.array(stuff)


def probe_calibration(scenes: list[dict]) -> dict:
    """The detection-level YOLOE stuff probes as the track-level probe (object_fusion.track_validation.stuff_probe)
    on fused tracks' mean embeddings: the threshold rejecting <= 2% of the object tracks of the probe's training
    scenes (the CLIP track probe's rule). yoloe_all_replica.npz on all scenes; each yoloe_heldout_<s>.npz on the
    scenes other than s (its training scenes), for evaluations on s."""
    out = {}
    probes = {"all_replica": (REPO_ROOT / "configs" / "stuff_probe" / "yoloe_all_replica.npz", None)}
    for d in scenes:
        f = REPO_ROOT / "configs" / "stuff_probe" / f"yoloe_heldout_{d['scene']}.npz"
        if f.exists():
            probes[f"heldout_{d['scene']}"] = (f, d["scene"])
    for name, (f, held) in probes.items():
        w = np.load(f)
        train = [d for d in scenes if d["scene"] != held]
        thing, stuff = track_probe_scores(train, w["w"].astype(np.float32), float(w["b"]))
        thr = float(np.quantile(thing, 0.98))
        r = {"path": str(f.relative_to(REPO_ROOT)), "object_tracks": len(thing), "structural_tracks": len(stuff),
             "threshold": round(thr, 4), "objects_rejected": round(float((thing > thr).mean()), 4),
             "structural_rejected": round(float((stuff > thr).mean()), 4) if len(stuff) else None}
        if held is not None:                       # on the held-out scene itself, for the record
            t2, s2 = track_probe_scores([d for d in scenes if d["scene"] == held], w["w"].astype(np.float32), float(w["b"]))
            r["heldout_objects_rejected"] = round(float((t2 > thr).mean()), 4) if len(t2) else None
            r["heldout_structural_rejected"] = round(float((s2 > thr).mean()), 4) if len(s2) else None
        out[name] = r
    return out


def cmd_analyze(args):
    paths = [OUT / "collect" / f"{s}.npz" for s in args.scenes]
    scenes = [load_scene(p) for p in paths if p.exists()]
    logger.info("scenes: %s", [d["scene"] for d in scenes])
    objs = [objects_of(d) for d in scenes]
    P = {"obj_obj": _cat([pairs_obj_obj(o) for o in objs]),
         "det_obj": _cat([pairs_det_obj(d, o) for d, o in zip(scenes, objs)])}
    res = {"scenes": [d["scene"] for d in scenes], "detections": int(sum(len(d["frame"]) for d in scenes)),
           "objects": int(sum(len(o) for o in objs)), "pairs": {}, "thresholds": {}}
    for k, p in P.items():
        pos = p["pos"].astype(bool)
        res["pairs"][k] = {"positive": int(pos.sum()), "negative": int((~pos).sum())}
        for sp in ("yoloe", "clip"):
            res["pairs"][k][f"{sp}_auc_cosine"] = round(auc(p[sp][pos], p[sp][~pos]), 4)
            res["pairs"][k][f"{sp}_auc_combined"] = round(auc(score_of(p, sp, "combined")[pos],
                                                              score_of(p, sp, "combined")[~pos]), 4)
            res["pairs"][k][f"{sp}_cos_pos_median"] = round(float(np.median(p[sp][pos])), 3)
            res["pairs"][k][f"{sp}_cos_neg_median"] = round(float(np.median(p[sp][~pos])), 3)
    for name, where, t, kind, ps in THRESHOLDS:
        p = P[ps]
        pos = p["pos"].astype(bool)
        c, y = score_of(p, "clip", kind), score_of(p, "yoloe", kind)
        r = carry_over(c[pos], c[~pos], y[pos], y[~pos], t)
        r.update({"where": where, "score": kind, "pairs": ps})
        res["thresholds"][name] = r
    text = dict(np.load(OUT / "collect" / "text.npz"))
    res["search"] = search_calibration(scenes, text)
    res["text"] = text_calibration(text)
    res["stuff_probe"] = probe_calibration(scenes)
    timing = [json.loads(p.read_text()) for p in (OUT / "collect").glob("timing_*.json")]
    res["timing"] = [t for ts in timing for t in ts]
    (OUT / "thresholds.json").write_text(json.dumps(res, indent=1))
    (OUT / "report.md").write_text(render(res))
    print((OUT / "report.md").read_text())


def render(r: dict) -> str:
    L = ["# YOLOE values for CLIP-tuned thresholds", "",
         f"Replica {', '.join(r['scenes'])}: {r['detections']} detections, {r['objects']} tracked objects "
         "(scripts/calibrate_yoloe_embedding.py).", "", "## Separation of same vs different objects", "",
         "| pairs | + | − | AUC cosine YOLOE | AUC cosine CLIP | AUC 0.3 geo + 0.7 cos YOLOE | ... CLIP | median cos + / − YOLOE | ... CLIP |",
         "|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for k, p in r["pairs"].items():
        L.append(f"| {k} | {p['positive']} | {p['negative']} | {p['yoloe_auc_cosine']} | {p['clip_auc_cosine']} | "
                 f"{p['yoloe_auc_combined']} | {p['clip_auc_combined']} | {p['yoloe_cos_pos_median']} / "
                 f"{p['yoloe_cos_neg_median']} | {p['clip_cos_pos_median']} / {p['clip_cos_neg_median']} |")
    L += ["", "## Thresholds", "",
          "| setting | decision | score | CLIP | FPR / TPR | YOLOE (rule) | FPR / TPR |", "|---|---|---|---:|---|---:|---|"]
    rows = list(r["thresholds"].items()) + [(f"search.{k}", v | {"where": "search: instance test", "score": "margin"})
                                            for k, v in r["search"]["instance_margin"].items()] + \
        [(k, v | {"where": "naming: text vs text", "score": "text cosine"}) for k, v in r["text"].items()
         if isinstance(v, dict)]
    for k, t in rows:
        L.append(f"| `{k}` | {t['where']} | {t['score']} | {t['clip']} | {t['clip_fpr']:.3f} / {t['clip_tpr']:.3f} | "
                 f"**{t['yoloe']}** ({t['rule']}) | {t['yoloe_fpr']:.3f} / {t['yoloe_tpr']:.3f} |")
    s = r["search"]
    L += ["", "## Search name test", "",
          f"Maximum-likelihood softmax scale: YOLOE {s['yoloe_scale_ml']}, CLIP {s['clip_scale_ml']} → YOLOE "
          f"logit_scale **{s['yoloe_logit_scale']}** (CLIP keeps 100).", "",
          "| space | n | target ranked first | ... with p ≥ 0.5 | ... with p ≥ 0.3 |", "|---|---:|---:|---:|---:|"]
    for sp, h in s["name_test"].items():
        L.append(f"| {sp} | {h['n']} | {h['top1']:.3f} | {h['p>=0.5']:.3f} | {h['p>=0.3']:.3f} |")
    L += ["", f"Instance-margin AUC: YOLOE {s['instance_margin_auc']['yoloe']}, CLIP {s['instance_margin_auc']['clip']}.",
          "", "## Text", "",
          f"{r['text']['synonym_pairs']} WordNet synonym pairs vs {r['text']['random_pairs']} random pairs: AUC YOLOE "
          f"{r['text']['yoloe_auc']}, CLIP {r['text']['clip_auc']}.", "", "## Track-level stuff probe", ""]
    L += ["| probe | threshold | object tracks rejected | structural tracks rejected | on its held-out scene: objects / structural |",
          "|---|---:|---:|---:|---|"]
    for name, p in r["stuff_probe"].items():
        ho = (f"{p.get('heldout_objects_rejected')} / {p.get('heldout_structural_rejected')}"
              if "heldout_objects_rejected" in p else "-")
        L.append(f"| `{p['path']}` | **{p['threshold']}** | {p['objects_rejected']:.1%} of {p['object_tracks']} | "
                 f"{(p['structural_rejected'] or 0):.1%} of {p['structural_tracks']} | {ho} |")
    if r.get("timing"):
        L += ["", "## Time on these detections", "", "| scene | frames | detections | YOLOE + tracking s | CLIP s |",
              "|---|---:|---:|---:|---:|"]
        for t in r["timing"]:
            L.append(f"| {t['scene']} | {t['frames']} | {t['detections']} | {t['yoloe_s']} | {t['clip_s']} |")
    return "\n".join(L) + "\n"


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--scenes", nargs="+", default=SCENES)
    c.add_argument("--config", default="configs/pipeline.yaml")
    c.add_argument("--max_frames", type=int, default=None)
    c.add_argument("--text", action="store_true", help="also the text embeddings (once)")
    c.add_argument("--force", action="store_true")
    a = sub.add_parser("analyze")
    a.add_argument("--scenes", nargs="+", default=SCENES)
    args = ap.parse_args()
    (cmd_collect if args.cmd == "collect" else cmd_analyze)(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
