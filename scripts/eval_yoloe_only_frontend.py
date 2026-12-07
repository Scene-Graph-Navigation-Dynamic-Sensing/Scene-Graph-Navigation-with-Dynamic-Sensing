"""YOLOE-only perception on Replica: YOLOE-26x-seg-pf alone gives the masks, the names and the visual embeddings
(no Mask2Former, no NOVIC, no CLIP), BoT-SORT gives track ids, and per-object names are chosen from YOLOE's
per-frame labels by several aggregation strategies. Scored like the front-end test bench
(scripts/eval_frontend_variants.py, report: Desktop/FYP_Docs/detection_validation_report.pdf, part 2), on the same
200 frames per scene, so the rows are comparable with pf / panoptic there.

Detector: perception/detection/yoloe_pf_embedder.py (one forward pass -> mask, label, top-k vocabulary scores and
a 512-d YOLOE text-space embedding per detection; BGR input and retina masks).

Axes tested:

  mask variants (--variants, VARIANT_HELP), applied per frame before tracking. The report's checks, YOLO only:
    raw / tags          as YOLOE gives them / minus its place and surface labels
    val                 stuff_detect (border_stuff) + group_test + pixel ownership (the report's pf_val)
    self_stuff          pf_ade without Mask2Former: drop masks lying on YOLOE's own wall / floor / ceiling masks
    probe               thing / stuff probe on the YOLOE embedding, trained with this scene held out
    pano_*              panoptic resolution (one owner per pixel; a mask keeping < --keep_frac of itself is
                        dropped) after tags / val / probe / all of them
  trackers (--trackers), name=tracker_yaml[:reid]; ":reid" makes the YOLOE embeddings BoT-SORT's appearance features
  naming strategies (object_fusion/yoloe_label_aggregator.py STRATEGIES), per BoT-SORT track and per 3D object

Metrics:
  frame level     grade of every mask against the ray-cast GT instance map (object / stuff / group / mixed), frame
                  precision, objects found (mask IoU >= 0.5 in some frame), pixels claimed twice, nested pairs,
                  per-frame label naming (WordNet judge, exact + specific = acceptable)
  track naming    per strategy: acceptable share over object detections (each takes its track's name; "frame" = its
                  own label) and over object tracks (one vote per track)
  embeddings      YOLOE track embedding: Acc@1/5 against the scene's Replica classes (YOLOE text embeddings, the
                  ConceptGraphs-style closed-set check), and re-identification: cosine between tracks of the same GT
                  object vs different objects (ROC AUC)
  3D objects      pose-aware association with the YOLOE embeddings (ConceptGraphs-style, see eval_frontend_variants):
                  found / duplicates / non-objects / object precision / recall / F1 and naming per strategy; on the
                  first --assoc_modes mode also with the report's 3D checks: plane (structural slab), probe (stuff
                  probe on the object's mean YOLOE embedding), nested (parent named like its child is renamed)
  fusion embedding  on --clip_assoc_on combinations, the same 3D association is repeated with NOVIC's CLIP
                  embedding of each detection (padded box crop, as the pipeline embeds) and with both concatenated,
                  so CLIP vs YOLOE for fusion is compared on identical masks, tracks and names; the embedding table
                  gets CLIP rows (Acc@k with "an image of {}" prompts, re-identification AUC)
  legacy masks    raw masks pushed through the old letterbox resize (TrackedYOLOEDetector without retina masks),
                  to measure that bug on its own

    HF_HUB_OFFLINE=1 python scripts/eval_yoloe_only_frontend.py --scene room_0 --gpu 1
    python scripts/eval_yoloe_only_frontend.py --combine          # results/yoloe_only/comparison.md

Outputs, results/yoloe_only/<scene>/: report.json, report.md, tracks_<variant>_<tracker>.csv,
objects3d_<variant>_<tracker>_<mode>.csv, overlays_<variant>.jpg.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_frontend_variants import (GT_ROOT, KIND, CommitAssociation, PoseAwareAssociation,  # noqa: E402
                                            association_metrics, detection_points, embed_detections,
                                            final_config, grade_frame,
                                            gt_id_maps, load_frames, overlay, reference_3d, summarize)

logger = logging.getLogger("yoloe_only")
OUT_ROOT = REPO_ROOT / "results" / "yoloe_only"
DEFAULT_WEIGHTS = "/home/ravindu/SceneGraphNav/external/Scene-Graph-Generation/yoloe-26x-seg-pf.pt"
NONOBJECT_FILE = REPO_ROOT / "configs" / "vocab" / "yoloe_pf_scene_tags.txt"


# ─── variants ───────────────────────────────────────────────────────────────────────────────────────────────────

VARIANT_HELP = {
    "raw": "YOLOE's detections as they come",
    "tags": "raw minus YOLOE place / surface labels (wall, floor, room, ...)",
    "val": "tags + stuff_detect (border_stuff) + group_test + pixel ownership: the report's pf_val, YOLO only",
    "self_stuff": "tags, then drop masks lying >= --stuff_frac on YOLOE's OWN wall/floor/ceiling masks (pf_ade "
                  "without Mask2Former)",
    "probe": "tags + thing/stuff probe on the YOLOE embedding (scripts/train_yoloe_stuff_probe.py, scene held out)",
    "pano_small": "tags + panoptic resolution, small masks first",
    "pano_score": "tags + panoptic resolution, most confident first (Mask2Former's order)",
    "pano_val": "val + panoptic resolution (small first)",
    "pano_probe": "probe + panoptic resolution (small first)",
    "pano_all": "val + probe + self_stuff + panoptic resolution (small first)",
}


def make_variant(name: str, dets: list, ctx: dict) -> tuple[list, Counter]:
    """ctx: nonobject (label set), keep_frac, stuff_frac, probe (w, b, threshold) or None, val (validation cfg)."""
    from object_fusion.yoloe_label_aggregator import drop_labels, panoptic_resolve
    from perception.detection import detection_validation as dv
    c = Counter()
    if name == "raw":
        return list(dets), c
    keep, n = drop_labels(dets, ctx["nonobject"])
    c["label_dropped"] += n
    stuff_dets = [d for d in dets if d.label.lower().strip() in ctx["nonobject"] or dv.is_stuff_label(d.label)]
    if name == "tags":
        return keep, c
    steps = {"val": ["val"], "self_stuff": ["self_stuff"], "probe": ["probe"], "pano_small": ["pano"],
             "pano_score": ["pano_score"], "pano_val": ["val", "pano"], "pano_probe": ["probe", "pano"],
             "pano_all": ["val", "probe", "self_stuff", "pano"]}.get(name)
    if steps is None:
        raise SystemExit(f"unknown variant {name}")
    for step in steps:
        if not keep:
            break
        if step == "val":
            vc = ctx["val"]
            flags, _ = dv.group_flags([d.mask for d in keep], vc["min_children"], vc["child_coverage"],
                                      vc["fragment_min_frac"], vc["containment"])
            nk = []
            for d, f in zip(keep, flags):
                if dv.border_stuff(d.mask, vc["min_borders"], vc["min_area_frac"]):
                    c["border_stuff"] += 1
                elif f:
                    c["group_test"] += 1
                else:
                    nk.append(d)
            keep = nk
            if keep:
                owned, _ = dv.pixel_ownership([d.mask for d in keep], vc["own_containment"], vc["min_owned_frac"])
                c["ownership_trimmed"] += sum(int(o.sum() < d.mask.sum()) for o, d in zip(owned, keep))
                keep = [replace(d, mask=o) for d, o in zip(keep, owned)]
        elif step == "self_stuff":
            if stuff_dets:
                st = np.any(np.stack([d.mask for d in stuff_dets]), 0)
                nk = [d for d in keep if (d.mask & st).sum() < ctx["stuff_frac"] * max(d.mask.sum(), 1)]
                c["self_stuff"] += len(keep) - len(nk)
                keep = nk
        elif step == "probe":
            if ctx["probe"] is None:
                raise SystemExit(f"variant {name} needs --probe")
            w, b, thr = ctx["probe"]
            E = np.stack([d.embedding for d in keep])
            p = 1 / (1 + np.exp(-(E @ w + b)))
            c["probe"] += int((p > thr).sum())
            keep = [d for d, pp in zip(keep, p) if pp <= thr]
        else:
            keep, n = panoptic_resolve(keep, "score" if step == "pano_score" else "small", ctx["keep_frac"])
            c["panoptic_dropped"] += n
    return keep, c


def legacy_mask(m: np.ndarray, img_size: int, stride: int = 32) -> np.ndarray:
    """The mask TrackedYOLOEDetector would have produced: put in Ultralytics' minimal-padding letterbox frame, then
    resized straight to the image size (padding included)."""
    h, w = m.shape
    r = min(img_size / h, img_size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    ph, pw = math.ceil(nh / stride) * stride, math.ceil(nw / stride) * stride
    top, left = int(round((ph - nh) / 2 - 0.1)), int(round((pw - nw) / 2 - 0.1))
    canvas = np.zeros((ph, pw), np.uint8)
    canvas[top:top + nh, left:left + nw] = cv2.resize(m.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
    return cv2.resize(canvas, (w, h), interpolation=cv2.INTER_NEAREST) > 0


def to_frame_dets(dets: list, shape) -> dict:
    n = len(dets)
    return {"masks": np.stack([d.mask for d in dets]) if n else np.zeros((0, *shape), bool),
            "labels": [d.label for d in dets]}


# ─── metrics ────────────────────────────────────────────────────────────────────────────────────────────────────

def auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    if not len(pos) or not len(neg):
        return None
    s = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(s)) + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def track_table(records: list[dict], gt_label) -> dict[int, dict]:
    """track id -> {gt object (majority over its object-graded detections), purity, evidence, records}."""
    by = defaultdict(list)
    for r in records:
        if r["tid"] >= 0:
            by[r["tid"]].append(r)
    out = {}
    for t, rs in by.items():
        objs = Counter(r["dom"] for r in rs if r["grade"] == "object")
        o, n = objs.most_common(1)[0] if objs else (0, 0)
        out[t] = {"gt": o, "gt_label": gt_label(o) if o else "", "purity": n / len(rs), "n": len(rs),
                  "n_object": sum(objs.values()), "records": rs}
    return out


def naming_by_strategy(tracks: dict, records: list[dict], gt_label, names, vocab_text) -> tuple[dict, dict]:
    from evaluation.naming_judge import grade
    from object_fusion.yoloe_label_aggregator import STRATEGIES, aggregate
    res, chosen = {}, {}
    obj_recs = [r for r in records if r["grade"] == "object"]
    for s in STRATEGIES:
        det = Counter()
        trk = Counter()
        if s == "frame":
            for r in obj_recs:
                det[grade(r["ev"].label, gt_label(r["dom"]))] += 1
        else:
            lab = {t: aggregate([r["ev"] for r in T["records"]], s, names, vocab_text) for t, T in tracks.items()}
            chosen[s] = lab
            for r in obj_recs:
                if r["tid"] >= 0:
                    det[grade(lab[r["tid"]], gt_label(r["dom"]))] += 1
                else:                                                 # untracked: its own label
                    det[grade(r["ev"].label, gt_label(r["dom"]))] += 1
            for t, T in tracks.items():
                if T["gt"]:
                    trk[grade(lab[t], T["gt_label"])] += 1
        nd, nt = sum(det.values()), sum(trk.values())
        res[s] = {"det_scored": nd, "det_acceptable": (det["exact"] + det["specific"]) / max(nd, 1),
                  "det_exact": det["exact"] / max(nd, 1), "det_counts": dict(det),
                  "track_scored": nt, "track_acceptable": (trk["exact"] + trk["specific"]) / max(nt, 1) if nt else None,
                  "track_counts": dict(trk)}
    return res, chosen


def embedding_metrics(tracks: dict, class_names: list[str], class_text: np.ndarray, emb=lambda r: r["ev"].embedding
                      ) -> dict:
    """emb: the embedding of a detection record (YOLOE by default, r["clip"] for NOVIC's CLIP)."""
    def mean_embedding(rs):
        m = np.mean([emb(r) for r in rs], 0)
        return m / max(np.linalg.norm(m), 1e-8)
    index = {c: i for i, c in enumerate(class_names)}
    ranks, det_top1, rows = [], [], []
    for t, T in tracks.items():
        if not T["gt"] or T["gt_label"] not in index:
            continue
        objrec = [r for r in T["records"] if r["grade"] == "object" and r["dom"] == T["gt"]]
        if not objrec:
            continue
        e = mean_embedding(objrec)
        order = np.argsort(-(class_text @ e))
        ranks.append(int(np.where(order == index[T["gt_label"]])[0][0]) + 1)
        for r in objrec:
            det_top1.append(int(np.argmax(class_text @ (emb(r) / max(np.linalg.norm(emb(r)), 1e-8)))) == index[T["gt_label"]])
        if len(objrec) >= 2 and T["purity"] >= 0.8:
            rows.append((T["gt"], e))
    pos, neg = [], []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            (pos if rows[i][0] == rows[j][0] else neg).append(float(rows[i][1] @ rows[j][1]))
    ranks = np.array(ranks)
    return {"tracks_scored": int(len(ranks)),
            "track_acc@1": float((ranks <= 1).mean()) if len(ranks) else None,
            "track_acc@5": float((ranks <= 5).mean()) if len(ranks) else None,
            "detection_acc@1": float(np.mean(det_top1)) if det_top1 else None,
            "reid_pairs_same": len(pos), "reid_pairs_diff": len(neg),
            "reid_cos_same": float(np.mean(pos)) if pos else None, "reid_cos_diff": float(np.mean(neg)) if neg else None,
            "reid_auc": auc(np.array(pos), np.array(neg))}


def up_axis(gt) -> np.ndarray:
    """Unit normal of the GT floor (the mesh frame's up direction), for the plane and nested checks."""
    floor = np.isin(gt.object_id, [o for o, v in gt.objects.items() if v.get("class") == "floor"])
    P = gt.xyz[floor] if floor.sum() > 100 else gt.xyz
    _, vec = np.linalg.eigh(np.cov((P - P.mean(0)).T))
    u = vec[:, 0]
    rest = gt.xyz[~floor] if floor.sum() > 100 else gt.xyz
    return u if float(np.median((rest - P.mean(0)) @ u)) > 0 else -u


def is_plane(pts: np.ndarray, up: np.ndarray, max_thickness=0.03, min_extent=1.2, axis_tol=0.2) -> bool:
    """The full pipeline's structural_plane check (object_fusion/instance_fusion.py), on an object's voxels."""
    if len(pts) < 50:
        return False
    c = pts - pts.mean(0)
    ev, evec = np.linalg.eigh(np.cov(c.T))
    proj = c @ evec[:, 2]
    extent = float(np.percentile(proj, 97.5) - np.percentile(proj, 2.5))
    nz = abs(float(evec[:, 0] @ up))
    return float(np.sqrt(max(ev[0], 0))) < max_thickness and extent > min_extent and (nz > 1 - axis_tol or nz < axis_tol)


def nested_pairs(pts: list[np.ndarray], up: np.ndarray, min_size_ratio=1.5, on_top_tol=0.15) -> list[tuple[int, int]]:
    """(parent, child) pairs as object_fusion/postprocess.py suppress_nested_names defines them: the child is
    >= min_size_ratio smaller, its footprint centre lies in the parent's footprint, and it rests on the parent's
    top or lies >= 50% inside the parent's box."""
    a = np.eye(3)[int(np.argmin(np.abs(up)))]
    e1 = np.cross(up, a); e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    B = np.stack([e1, e2, up], 1)
    Q = [p @ B for p in pts]
    lo, hi = [q.min(0) for q in Q], [q.max(0) for q in Q]
    out = []
    for i in range(len(Q)):
        for j in range(len(Q)):
            if i == j or len(Q[i]) < min_size_ratio * len(Q[j]):
                continue
            cj = Q[j].mean(0)
            if not (lo[i][0] <= cj[0] <= hi[i][0] and lo[i][1] <= cj[1] <= hi[i][1]):
                continue
            on_top = abs(lo[j][2] - np.percentile(Q[i][:, 2], 95)) <= on_top_tol
            inside = np.all((Q[j] >= lo[i]) & (Q[j] <= hi[i]), 1).mean() >= 0.5
            if on_top or inside:
                out.append((i, j))
    return out


OBJECT_CHECKS = ("none", "plane", "probe", "nested", "all")


def score_3d(pa, obj_evidence: dict, gt, visible, names, vocab_text, up, probe=None, min_detections: int = 2
             ) -> tuple[dict, list]:
    """3D object metrics per object-check set (OBJECT_CHECKS): plane / probe reject objects before matching (as
    track_validation did at commit), nested renames a parent that took its child's name (as label_mapper's
    nested_name_suppression did). Returns ({check: metrics}, rows of the 'none' set)."""
    from evaluation.naming_judge import grade
    from evaluation.open_vocab import Node, match_nodes, node_metrics
    from object_fusion.yoloe_label_aggregator import STRATEGIES, aggregate, mean_embedding
    objs = [(i, o) for i, o in pa.objs.items() if o["n"] >= min_detections and len(o["keys"]) >= 10]
    plane = {i: is_plane(o["pts"], up) for i, o in objs}
    pstuff = {}
    if probe is not None:
        w, b, thr = probe
        for i, o in objs:
            e = mean_embedding(obj_evidence[i]) if obj_evidence.get(i) else o["emb"] / max(np.linalg.norm(o["emb"]), 1e-8)
            pstuff[i] = float(1 / (1 + np.exp(-(e @ w + b)))) > thr
    strategies = [x for x in STRATEGIES if x != "frame"]
    results, rows_out = {}, []
    for check in OBJECT_CHECKS:
        if check == "probe" and probe is None:
            continue
        keep = [(i, o) for i, o in objs
                if not (check in ("plane", "all") and plane[i]) and not (check in ("probe", "all") and pstuff.get(i))]
        nodes = [Node(node_id=f"obj_{i}", name="", novic_top_k=[], embedding=o["emb"], points=o["pts"]) for i, o in keep]
        match_nodes(nodes, gt.xyz, gt.object_id, gt.kind, gt.label)
        for n in nodes:
            if n.status == "pending":
                n.status = "wrong_name"
        m = node_metrics(nodes, sorted(visible), gt.label)
        sc = m["status_counts"]
        real = sc.get("wrong_name", 0)
        fake = sc.get("structural", 0) + sc.get("mixed", 0) + sc.get("phantom", 0)
        prec = m["valid_objects"] / max(real + fake, 1)
        rec = m["node_recall"] or 0
        pairs = nested_pairs([o["pts"] for _, o in keep], up) if check in ("nested", "all") else []
        naming, labels, renamed = {}, {}, {}
        for st in strategies:
            lab = [aggregate(obj_evidence.get(i, []), st, names, vocab_text) for i, _ in keep]
            k = 0
            for pi, ci in pairs:                                     # parent named like its child: next name
                if lab[pi] and lab[pi] == lab[ci]:
                    lab[pi] = aggregate(obj_evidence.get(keep[pi][0], []), st, names, vocab_text, exclude={lab[ci]})
                    k += 1
            renamed[st] = k
            labels[st] = lab
            g = Counter(grade(lab[x], n.gt_label) for x, n in enumerate(nodes) if n.status == "wrong_name")
            naming[st] = (g["exact"] + g["specific"]) / max(sum(g.values()), 1)
        results[check] = {
            "nodes": len(nodes), "non_objects": fake, "scored_nodes": real + fake, "structural": sc.get("structural", 0),
            "mixed": sc.get("mixed", 0), "phantom": sc.get("phantom", 0), "found": m["valid_objects"],
            "visible": m["gt_objects_visible"], "duplicates": m["n_dup"], "object_precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "naming_acceptable": naming,
            "rejected": len(objs) - len(keep), "nested_renamed": renamed, "missed": m["missed_objects"]}
        if check == "none":
            rows_out = [{"node_id": n.node_id, "status": n.status, "gt": n.gt_label, "purity": round(n.purity, 2),
                         "detections": o["n"], "voxels": len(o["keys"]), "plane": plane[i], "probe_stuff": pstuff.get(i),
                         **{f"name_{st}": labels[st][x] for st in strategies}}
                        for x, ((i, o), n) in enumerate(zip(keep, nodes))]
    return results, rows_out


# ─── main ───────────────────────────────────────────────────────────────────────────────────────────────────────

def run_scene(args):
    from evaluation.replica_gt import compute_visibility, load_replica_gt
    from object_fusion.yoloe_label_aggregator import LabelEvidence
    from perception.detection.detection_validation import nonobject_labels
    from perception.detection.yoloe_pf_embedder import YOLOEPromptFree, YOLOETracker

    cfg = final_config()
    out = OUT_ROOT / args.scene
    out.mkdir(parents=True, exist_ok=True)
    frames, K = load_frames(args.scene, cfg["detection"].get("enhance"))
    frames = frames[: args.max_frames] if args.max_frames else frames
    H, W = frames[0]["depth"].shape
    gt_ids = gt_id_maps(args.scene, frames, K)
    gt = load_replica_gt(GT_ROOT / args.scene)
    compute_visibility(gt, [(K, f["c2w"], f["depth"]) for f in frames], np.eye(4))
    visible = set(gt.countable_visible())
    kind_lut = np.zeros(int(max(max(gt.objects), gt_ids.max())) + 1, np.int64)
    for o, v in gt.objects.items():
        kind_lut[o] = KIND[v["kind"]]
    logger.info("%s: %d frames, %d countable objects visible", args.scene, len(frames), len(visible))

    det = YOLOEPromptFree(args.weights, args.text_weights, args.conf, cfg["detection"]["iou_thresh"], args.img_size,
                          "cuda", topk=args.topk,
                          projection_cache=str(REPO_ROOT / "data" / "cache" / (Path(args.weights).stem + ".textproj.npz")))
    names, vocab_text = det.names, det.vocab_text
    class_names = sorted(set(gt.vocabulary))
    class_text = det.text_embeddings(class_names)
    up = up_axis(gt)
    clip_on = {tuple(x.split(":", 1)) for x in args.clip_assoc_on} if set(args.fusion_embeddings) - {"yoloe"} else set()
    novic, clip_class_text = None, None
    if clip_on:
        from semantic_decoding.novic.novic_decoder import NOVICDecoder
        sem = cfg["semantic_decoding"]
        novic = NOVICDecoder(novic_dir=sem["novic_dir"], checkpoint_path=sem["novic_checkpoint"], gencfg=sem["gencfg"],
                             device="cuda", embedding_batch_size=16)
        if novic.is_stub:
            raise SystemExit("NOVIC failed to load (run with HF_HUB_OFFLINE=1)")
        ct = np.asarray(novic.embed_text([f"an image of {c}" for c in class_names]), np.float32)
        clip_class_text = ct / np.linalg.norm(ct, axis=1, keepdims=True)
    nonobject = nonobject_labels(str(NONOBJECT_FILE))
    probe = None
    if args.probe:
        pz = np.load(REPO_ROOT / args.probe if not Path(args.probe).is_absolute() else args.probe)
        probe = (pz["w"].astype(np.float32), float(pz["b"]), float(pz["threshold"]))
    else:
        args.variants = [v for v in args.variants if "probe" not in v and v != "pano_all"]
        args.assoc_on = [a for a in args.assoc_on if "probe" not in a and not a.startswith("pano_all")]
    vctx = {"nonobject": nonobject, "keep_frac": args.keep_frac, "stuff_frac": args.stuff_frac, "probe": probe,
            "val": {"min_borders": 2, "min_area_frac": 0.15, "min_children": 2, "child_coverage": 0.6,
                    "fragment_min_frac": 0.15, "containment": 0.85, "own_containment": 0.8, "min_owned_frac": 0.1}}
    trackers_spec = {}
    for spec in args.trackers:
        name, rest = spec.split("=", 1)
        yaml_path, *flags = rest.split(":")
        trackers_spec[name] = (str(REPO_ROOT / yaml_path) if (REPO_ROOT / yaml_path).exists() else yaml_path, "reid" in flags)
    combos = [(v, t) for v in args.variants for t in trackers_spec]
    assoc_on = {tuple(x.split(":", 1)) for x in args.assoc_on} & set(combos)
    clip_on &= set(combos)
    t_clip = 0.0
    trk = {c: YOLOETracker(trackers_spec[c[1]][0], reid=trackers_spec[c[1]][1]) for c in combos}
    recs = {c: [] for c in combos}                       # per detection: frame, tid, grade, dom, ev, box, keys
    per_frame = {c: [] for c in combos}
    labels = {c: [] for c in combos}
    ids = {c: [] for c in combos}
    packed = {c: [] for c in assoc_on}
    drops = {v: Counter() for v in args.variants}
    legacy_pf, untracked_pf, legacy_labels = [], [], []
    show = set(np.linspace(0, len(frames) - 1, 4).astype(int).tolist())
    tiles = defaultdict(list)
    t_track = Counter()
    for fi, f in enumerate(frames):
        raw = det.detect(f["rgb"])
        gtf = gt_ids[fi].astype(np.int64)
        # legacy letterbox-resize masks, raw detections, no tracking (frame-level effect of the bug only)
        if args.legacy_check:
            ld = {"masks": np.stack([legacy_mask(d.mask, args.img_size) for d in raw]) if raw else np.zeros((0, H, W), bool)}
            legacy_pf.append(grade_frame(ld, gtf, kind_lut))
            untracked_pf.append(grade_frame(to_frame_dets(raw, (H, W)), gtf, kind_lut))
            legacy_labels.append([d.label for d in raw])
        keys_cache = {}
        clip_cache = {}
        for v in args.variants:
            vd, c = make_variant(v, raw, vctx)
            drops[v].update(c)
            for tname in trackers_spec:
                combo = (v, tname)
                t0 = time.time()
                dets = trk[combo].update([replace(d) for d in vd], f["rgb"])
                t_track[combo] += time.time() - t0
                fr = grade_frame(to_frame_dets(dets, (H, W)), gtf, kind_lut)
                per_frame[combo].append(fr)
                labels[combo].append([d.label for d in dets])
                ids[combo].append(np.array([d.track_id for d in dets], int))
                if combo in clip_on and dets:
                    todo = [d for d in dets if id(d.mask) not in clip_cache]
                    if todo:
                        t0 = time.time()
                        ce = embed_detections(novic, f, {"masks": np.stack([d.mask for d in todo]),
                                                         "boxes": np.stack([d.bbox for d in todo])}, cfg)
                        t_clip += time.time() - t0
                        for d, e in zip(todo, ce):
                            clip_cache[id(d.mask)] = (d.mask, np.asarray(e, np.float32).ravel())
                if combo in assoc_on:
                    packed[combo].append((np.packbits(np.stack([d.mask for d in dets]), axis=-1) if dets else None,
                                          np.array([d.bbox for d in dets]).reshape(-1, 4)))
                for d, g, o in zip(dets, fr["grades"], fr["dom"]):
                    kk = None
                    if combo in assoc_on:
                        # one voxelisation per distinct mask array (trackers share their variant's masks); the
                        # cache holds the mask itself so its id cannot be reused within the frame
                        if id(d.mask) not in keys_cache:
                            keys_cache[id(d.mask)] = (d.mask, detection_points(d.mask, f["depth"], K, f["c2w"]))
                        kk = keys_cache[id(d.mask)][1]
                    recs[combo].append({"fi": fi, "tid": d.track_id, "grade": g, "dom": int(o),
                                        "ev": LabelEvidence.from_detection(d), "box": d.bbox, "keys": kk,
                                        "clip": clip_cache[id(d.mask)][1] if combo in clip_on else None})
                if fi in show and tname == args.trackers[0].split("=")[0]:
                    tiles[v].append((fi, dets, fr))
        if fi % 20 == 0:
            logger.info("frame %d/%d: %d raw detections, %.2f s/frame", fi, len(frames), len(raw),
                        det.stats.seconds / det.stats.frames)

    report = {"scene": args.scene, "frames": len(frames), "visible_objects": len(visible), "settings": vars(args),
              "detector": {"seconds_per_frame": det.stats.seconds / max(det.stats.frames, 1),
                           "detections_per_frame": det.stats.detections / max(det.stats.frames, 1),
                           "duplicate_anchor_rows": det.stats.duplicate_anchor_rows,
                           "clip_seconds_per_frame": t_clip / len(frames) if clip_on else None},
              "variant_drops": {v: dict(c) for v, c in drops.items()}, "combos": {}}
    if args.legacy_check:
        report["legacy_masks_raw_untracked"] = summarize(legacy_pf, legacy_labels, gt.label, visible)
        report["raw_untracked"] = summarize(untracked_pf, legacy_labels, gt.label, visible)
    for combo in combos:
        v, tname = combo
        key = f"{v}|{tname}"
        s = summarize(per_frame[combo], labels[combo], gt.label, visible)
        s["association_botsort"] = association_metrics(per_frame[combo], ids[combo])
        s["tracker_seconds_per_frame"] = t_track[combo] / len(frames)
        tracks = track_table(recs[combo], gt.label)
        s["tracks"] = {"total": len(tracks), "object_tracks": sum(1 for T in tracks.values() if T["gt"]),
                       "single_frame": sum(1 for T in tracks.values() if T["n"] == 1)}
        s["naming"], chosen = naming_by_strategy(tracks, recs[combo], gt.label, names, vocab_text)
        s["embedding"] = embedding_metrics(tracks, class_names, class_text)
        if combo in clip_on:
            s["embedding_clip"] = embedding_metrics(tracks, class_names, clip_class_text, emb=lambda r: r["clip"])
        with open(out / f"tracks_{v}_{tname}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            strat = list(chosen)
            w.writerow(["track_id", "detections", "object_detections", "purity", "gt"] + strat + ["frame_labels"])
            for t, T in sorted(tracks.items()):
                fl = Counter(r["ev"].label for r in T["records"]).most_common(6)
                w.writerow([t, T["n"], T["n_object"], round(T["purity"], 2), T["gt_label"]] +
                           [chosen[x][t] for x in strat] + ["; ".join(f"{a} x{b}" for a, b in fl)])
        if combo in assoc_on:
            s["association_3d"] = {}
            kinds = ["yoloe"] + ([k for k in args.fusion_embeddings if k != "yoloe"] if combo in clip_on else [])
            for ekind, mode in [(k, m) for k in kinds for m in args.assoc_modes]:
                if ekind == "yoloe":
                    E = lambda r: r["ev"].embedding  # noqa: E731
                elif ekind == "clip":
                    E = lambda r: r["clip"] / max(np.linalg.norm(r["clip"]), 1e-8)  # noqa: E731
                else:                                                   # concat: cosine = mean of the two cosines
                    E = lambda r: np.concatenate([r["ev"].embedding, r["clip"] / max(np.linalg.norm(r["clip"]), 1e-8)]) / np.sqrt(2)  # noqa: E731
                mkey = mode if ekind == "yoloe" else f"{mode}@{ekind}"
                kind, thr, *geo = mode.split(":")
                thr = float(thr)
                by_frame = defaultdict(list)
                for r in recs[combo]:
                    by_frame[r["fi"]].append(r)
                t0 = time.time()
                if kind == "commit":
                    pa = CommitAssociation(K, (H, W), thr, merge_cos=args.merge_cos)
                    handles = []
                    for fi, f in enumerate(frames):
                        rs = by_frame[fi]
                        handles.append(pa.step_tracks(fi, f["name"], [r["box"] for r in rs],
                                                      [E(r) for r in rs], [r["keys"] for r in rs],
                                                      [r["tid"] for r in rs]))
                    pa_ids = pa.finish(handles)
                else:
                    pa = PoseAwareAssociation(K, (H, W), thr, geo_mode=(geo[0] if geo else "max"), merge_cos=args.merge_cos)
                    pa_ids = []
                    for fi, f in enumerate(frames):
                        rs = by_frame[fi]
                        pk, boxes = packed[combo][fi]
                        masks = np.unpackbits(pk, axis=-1, count=W).astype(bool) if pk is not None else np.zeros((0, H, W), bool)
                        pa_ids.append(pa.step(fi, f["name"], masks, boxes, [E(r) for r in rs], K,
                                              f["c2w"], f["depth"], keys=[r["keys"] for r in rs]))
                    pa.merge()
                    pa_ids = [np.array([pa.resolve(i) if i >= 0 else -1 for i in x]) for x in pa_ids]
                evidence = defaultdict(list)
                for fi in range(len(frames)):
                    for r, oid in zip(by_frame[fi], pa_ids[fi]):
                        if oid >= 0:
                            evidence[int(oid)].append(r["ev"])
                checks3d, rows = score_3d(pa, evidence, gt, visible, names, vocab_text, up, probe)
                m3d = checks3d["none"]
                m3d["object_checks"] = {k: x for k, x in checks3d.items() if k != "none"}
                m3d["pose_aware_2d"] = association_metrics(per_frame[combo], pa_ids)
                m3d["seconds_per_frame"] = (time.time() - t0) / len(frames)
                m3d["fusion_embedding"] = ekind
                s["association_3d"][mkey] = m3d
                with open(out / f"objects3d_{v}_{tname}_{mkey.replace(':', '_').replace('@', '_')}.csv", "w", newline="") as fh:
                    if rows:
                        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                        w.writeheader()
                        w.writerows(rows)
                logger.info("%s %s: F1 %.3f (P %.3f R %.3f), %d nodes, naming %s", key, mkey, m3d["f1"],
                            m3d["object_precision"], m3d["recall"], m3d["nodes"],
                            {k: round(x, 3) for k, x in m3d["naming_acceptable"].items()})
        report["combos"][key] = s
        logger.info("%s: precision %.3f found %d/%d naming(frame) %.3f naming(best) %s", key, s["frame_precision"],
                    s["objects_found_iou50"], s["objects_visible"], s["naming"]["frame"]["det_acceptable"],
                    max(((k, round(x["det_acceptable"], 3)) for k, x in s["naming"].items()), key=lambda kv: kv[1]))
    for v, ts in tiles.items():
        img = []
        lab = {}
        tname = args.trackers[0].split("=")[0]
        if (v, tname) in combos:
            tracks = track_table(recs[(v, tname)], gt.label)
            from object_fusion.yoloe_label_aggregator import aggregate
            lab = {t: aggregate([r["ev"] for r in T["records"]], "soft_vote", names, vocab_text) for t, T in tracks.items()}
        for fi, dets, fr in ts:
            dd = {"masks": [d.mask for d in dets], "labels": [lab.get(d.track_id, d.label) for d in dets]}
            img.append(overlay(frames[fi], dd, fr))
        if len(img) == 4:
            grid = np.concatenate([np.concatenate(img[:2], 1), np.concatenate(img[2:4], 1)], 0)
            cv2.imwrite(str(out / f"overlays_{v}.jpg"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    ref = REPO_ROOT / "results" / "frontend_tests" / args.scene / "report.json"
    if ref.exists():
        r = json.loads(ref.read_text())
        report["frontend_reference"] = {"methods": {k: {kk: vv for kk, vv in m.items() if kk != "missed"}
                                                    for k, m in r["methods"].items()},
                                        "association": {k: a["pose_aware_3d"] for k, a in r.get("association", {}).items()}}
    final = REPO_ROOT / "results" / "replica_final" / args.scene / "metrics.json"
    if final.exists():
        report["full_pipeline_reference"] = reference_3d(final)
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float))
    (out / "report.md").write_text(render([report]))
    logger.info("wrote %s", out / "report.md")


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}"


def render(reports: list[dict]) -> str:
    from object_fusion.yoloe_label_aggregator import STRATEGIES
    scenes = [r["scene"] for r in reports]
    combos = list(dict.fromkeys(c for r in reports for c in r["combos"]))
    L = [f"# YOLOE-26x-seg-pf only — {', '.join(scenes)}", "",
         "One model for masks, names and embeddings (no Mask2Former / NOVIC / CLIP). Scored like "
         "scripts/eval_frontend_variants.py on the same frames. Counts summed over scenes, rates averaged.", "",
         "## Frame level", "",
         "| Variant \\| tracker | Dets/frame | **Frame precision** | Stuff/frame | Group/frame | **Found (IoU≥.5)** | Seen | "
         "Occ. recall | Pixels ×2 | Nested/frame | Label naming (per frame) |",
         "|" + "---|" * 11]

    def frow(label, R):
        av = lambda k: float(np.mean([x[k] for x in R if x.get(k) is not None]))  # noqa: E731
        sm = lambda k: sum(x[k] for x in R)  # noqa: E731
        nam = [x["label_naming"] for x in R if x.get("label_naming")]
        nm = (sum(x["acceptable"] * x["scored"] for x in nam) / sum(x["scored"] for x in nam)) if nam else None
        L.append(f"| {label} | {av('detections_per_frame'):.1f} | {pct(av('frame_precision'))} | {av('stuff_per_frame'):.2f} | "
                 f"{av('group_per_frame'):.2f} | {sm('objects_found_iou50')}/{sm('objects_visible')} | {sm('objects_seen')} | "
                 f"{pct(av('occurrence_recall_iou50'))} | {pct(av('pixels_claimed_twice'))} | "
                 f"{av('nested_pairs_per_frame'):.2f} | {pct(nm)} |")
    for c in combos:
        frow(c, [r["combos"][c] for r in reports if c in r["combos"]])
    unt = [r["raw_untracked"] for r in reports if "raw_untracked" in r]
    if unt:
        frow("raw, untracked (every detection, before BoT-SORT drops unconfirmed ones)", unt)
    leg = [r["legacy_masks_raw_untracked"] for r in reports if "legacy_masks_raw_untracked" in r]
    if leg:
        frow("raw, untracked, OLD letterbox mask resize (bug check)", leg)
    for m in ("pf_rgb", "panoptic"):
        R = [r["frontend_reference"]["methods"][m] for r in reports if m in r.get("frontend_reference", {}).get("methods", {})]
        if R:
            frow(f"reference: {m} (results/frontend_tests)", R)
    L += ["", "Variants: " + "; ".join(f"`{k}` = {v}" for k, v in VARIANT_HELP.items()
                                     if any(c.split("|")[0] == k for c in combos)) + ".", "",
          "Detections removed per variant (all frames): " + "; ".join(
              f"`{v}`: " + ", ".join(f"{k} {sum(r['variant_drops'].get(v, {}).get(k, 0) for r in reports)}"
                                     for k in sorted({k for r in reports for k in r["variant_drops"].get(v, {})}))
              for v in dict.fromkeys(c.split("|")[0] for c in combos) if v != "raw") + "."]
    L += ["", f"Detector: {np.mean([r['detector']['seconds_per_frame'] for r in reports]):.2f} s/frame "
          f"(forward + embedding extraction), {np.mean([r['detector']['detections_per_frame'] for r in reports]):.1f} "
          "raw detections/frame.", "",
          "## Naming: one name per track from YOLOE's per-frame labels", "",
          "Acceptable = WordNet judge exact + specific. *Detections*: every object-graded detection takes its track's "
          "name (`frame` = its own label). *Tracks*: one grade per track that lies on a countable object.", "",
          "| Variant \\| tracker | " + " | ".join(STRATEGIES) + " |", "|---|" + "---|" * len(STRATEGIES)]
    for c in combos:
        R = [r["combos"][c]["naming"] for r in reports if c in r["combos"]]

        def wavg(s, k, n):
            num = sum((x[s][k] or 0) * x[s][n] for x in R)
            den = sum(x[s][n] for x in R)
            return num / den if den else None
        L.append(f"| {c} (detections) | " + " | ".join(pct(wavg(s, "det_acceptable", "det_scored")) for s in STRATEGIES) + " |")
        L.append(f"| {c} (tracks) | " + " | ".join("–" if s == "frame" else pct(wavg(s, "track_acceptable", "track_scored"))
                                                   for s in STRATEGIES) + " |")
    L += ["", "## YOLOE embeddings", "",
          "Track embedding = mean of its object detections' YOLOE embeddings. Acc@k: rank of the GT class among the "
          "scene's Replica classes by cosine with YOLOE text embeddings. Re-ID: cosine between pure tracks (>= 2 "
          "detections, purity >= 0.8) of the same GT object vs of different objects.", "",
          "| Variant \\| tracker | BoT-SORT ids | Track purity | Ids/object | Tracks scored | Track Acc@1 | Track Acc@5 | "
          "Det Acc@1 | cos same | cos diff | Re-ID AUC |", "|" + "---|" * 11]
    for c in combos:
        R = [r["combos"][c] for r in reports if c in r["combos"]]
        E = [x["embedding"] for x in R]
        A = [x["association_botsort"] for x in R]
        mean = lambda k: float(np.mean([e[k] for e in E if e.get(k) is not None])) if any(e.get(k) is not None for e in E) else None  # noqa: E731
        EC = [x["embedding_clip"] for x in R if x.get("embedding_clip")]
        L.append(f"| {c} | {sum(a['ids'] for a in A)} | {pct(np.mean([a['track_purity'] for a in A]))} | "
                 f"{np.mean([a['ids_per_object'] or 0 for a in A]):.1f} | {sum(e['tracks_scored'] for e in E)} | "
                 f"{pct(mean('track_acc@1'))} | {pct(mean('track_acc@5'))} | {pct(mean('detection_acc@1'))} | "
                 f"{mean('reid_cos_same') or 0:.3f} | {mean('reid_cos_diff') or 0:.3f} | {mean('reid_auc') or 0:.3f} |")
        if EC:
            mc = lambda k: float(np.mean([e[k] for e in EC if e.get(k) is not None])) if any(e.get(k) is not None for e in EC) else None  # noqa: E731
            L.append(f"| {c} — **CLIP** (NOVIC DFN5B) | | | | {sum(e['tracks_scored'] for e in EC)} | "
                     f"{pct(mc('track_acc@1'))} | {pct(mc('track_acc@5'))} | {pct(mc('detection_acc@1'))} | "
                     f"{mc('reid_cos_same') or 0:.3f} | {mc('reid_cos_diff') or 0:.3f} | {mc('reid_auc') or 0:.3f} |")
    L += ["", "## 3D objects (pose-aware association on YOLOE embeddings)", "",
          "Scored like the full pipeline: object precision = found / (real + non-object nodes). Naming columns: "
          "acceptable share of real-object nodes per strategy.", "",
          "| Objects from | Nodes | Non-obj | **Obj. precision** | **Recall (found)** | **F1** | Dup | " +
          " | ".join(s for s in STRATEGIES if s != "frame") + " |", "|" + "---|" * (7 + len(STRATEGIES) - 1)]

    def row3(label, X, naming=True):
        found, vis = sum(x["found"] for x in X), sum(x["visible"] for x in X)
        p, rc = found / max(sum(x["scored_nodes"] for x in X), 1), found / max(vis, 1)
        cells = []
        for s in STRATEGIES:
            if s == "frame":
                continue
            v = [x["naming_acceptable"][s] for x in X if isinstance(x.get("naming_acceptable"), dict)]
            cells.append(pct(np.mean(v)) if v else "–")
        L.append(f"| {label} | {sum(x['nodes'] for x in X)} | {sum(x['non_objects'] for x in X)} | {pct(p)} | "
                 f"{pct(rc)} ({found}/{vis}) | {2 * p * rc / (p + rc) if p + rc else 0:.3f} | "
                 f"{sum(x['duplicates'] for x in X)} | " + " | ".join(cells) + " |")
    ref = [r["full_pipeline_reference"] for r in reports if "full_pipeline_reference" in r]
    if ref:
        nm = [x["naming_acceptable"] for x in ref if x.get("naming_acceptable") is not None]
        row3("reference: full pipeline (results/replica_final; NOVIC named %s)" % (pct(np.mean(nm)) if nm else "–"), ref)
    for k in ("panoptic", "pf_rgb"):
        X = [r["frontend_reference"]["association"][k] for r in reports
             if k in r.get("frontend_reference", {}).get("association", {})]
        if X:
            row3(f"reference: {k} + pose-aware, CLIP/NOVIC (results/frontend_tests)", X)
    for c in combos:
        modes = list(dict.fromkeys(m for r in reports if c in r["combos"] for m in r["combos"][c].get("association_3d", {})))
        for m in modes:
            row3(f"{c} @ {m}", [r["combos"][c]["association_3d"][m] for r in reports
                                if m in r["combos"].get(c, {}).get("association_3d", {})])
    # fusion embedding comparison: same masks, tracks and names, only the association embedding changes
    cmp_rows = []
    for c in combos:
        keys = list(dict.fromkeys(m for r in reports if c in r["combos"] for m in r["combos"][c].get("association_3d", {})))
        for m in [k for k in keys if "@" not in k]:
            cells = []
            for ek in ("yoloe", "clip", "concat"):
                mk = m if ek == "yoloe" else f"{m}@{ek}"
                X = [r["combos"][c]["association_3d"][mk] for r in reports if mk in r["combos"].get(c, {}).get("association_3d", {})]
                if not X:
                    cells.append("–")
                    continue
                found, vis = sum(x["found"] for x in X), sum(x["visible"] for x in X)
                p_, rc = found / max(sum(x["scored_nodes"] for x in X), 1), found / max(vis, 1)
                f1 = 2 * p_ * rc / (p_ + rc) if p_ + rc else 0
                cells.append(f"{f1:.3f} (P {pct(p_)} R {pct(rc)}, dup {sum(x['duplicates'] for x in X)})")
            if any(x != "–" for x in cells[1:]):
                cmp_rows.append(f"| {c} @ {m} | " + " | ".join(cells) + " |")
    if cmp_rows:
        L += ["", "### Fusion embedding: YOLOE vs CLIP", "",
              "Same masks, BoT-SORT tracks and YOLOE names; only the embedding the 3D association compares changes. "
              "CLIP = NOVIC's DFN5B ViT-H-14 on the padded box crop (what the pipeline embeds); concat = both. "
              "Cells: F1 (object precision, recall, duplicates).", "",
              "| Objects from | YOLOE embedding | CLIP embedding | concat |", "|---|---|---|---|"] + cmp_rows
    first_mode = {}
    for r in reports:
        for c, x in r["combos"].items():
            if x.get("association_3d"):
                first_mode.setdefault(c, list(x["association_3d"])[0])
    if first_mode:
        L += ["", "### Object checks on the 3D objects (the report's part-1 checks, YOLO only)", "",
              "plane = drop thin wall / floor slabs (structural_plane); probe = drop objects the YOLOE thing/stuff "
              "probe calls stuff (scene held out of training); nested = a parent named like the object on it takes "
              "its next name; all = the three together. Same association as the row it extends.", "",
              "| Objects from | Check | Rejected | Non-obj | **Obj. precision** | **Recall (found)** | **F1** | Dup | " +
              " | ".join(s for s in STRATEGIES if s != "frame") + " |", "|" + "---|" * (8 + len(STRATEGIES) - 1)]
        for c, mode in first_mode.items():
            X0 = [r["combos"][c]["association_3d"][mode] for r in reports if mode in r["combos"].get(c, {}).get("association_3d", {})]
            for chk in ("none",) + tuple(k for k in ("plane", "probe", "nested", "all") if any(k in x["object_checks"] for x in X0)):
                X = [x if chk == "none" else x["object_checks"][chk] for x in X0 if chk == "none" or chk in x["object_checks"]]
                found, vis = sum(x["found"] for x in X), sum(x["visible"] for x in X)
                p, rc = found / max(sum(x["scored_nodes"] for x in X), 1), found / max(vis, 1)
                cells = [pct(np.mean([x["naming_acceptable"][st] for x in X])) for st in STRATEGIES if st != "frame"]
                L.append(f"| {c} @ {mode} | {chk} | {sum(x.get('rejected', 0) for x in X)} | {sum(x['non_objects'] for x in X)} | "
                         f"{pct(p)} | {pct(rc)} ({found}/{vis}) | {2 * p * rc / (p + rc) if p + rc else 0:.3f} | "
                         f"{sum(x['duplicates'] for x in X)} | " + " | ".join(cells) + " |")
    L += ["", "Missed objects (never an object detection), first tracker:", ""]
    for r in reports:
        first = list(r["combos"])[0].split("|")[1]
        for c, s in r["combos"].items():
            if c.split("|")[1] == first:
                L.append(f"- {r['scene']} / {c}: {', '.join(s['missed']) or '–'}")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene")
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--text_weights", default=None, help="text-prompt YOLOE for the text encoder (default: *-seg.pt)")
    ap.add_argument("--conf", type=float, default=0.10, help="final configuration: 0.10 (configs/replica_variants/discovery.yaml)")
    ap.add_argument("--img_size", type=int, default=1024)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--variants", nargs="+", default=list(VARIANT_HELP),
                    help="; ".join(f"{k}: {v}" for k, v in VARIANT_HELP.items()))
    ap.add_argument("--probe", default=None, help="probe .npz from scripts/train_yoloe_stuff_probe.py (held-out scene); "
                                                  "without it the probe variants / checks are skipped")
    ap.add_argument("--stuff_frac", type=float, default=0.6, help="self_stuff: share of a mask on YOLOE stuff masks")
    ap.add_argument("--keep_frac", type=float, default=0.5, help="panoptic: a mask must keep this share of its pixels")
    ap.add_argument("--trackers", nargs="+", default=["botsort=botsort.yaml", "sparse=configs/trackers/botsort_sparse_frames.yaml"],
                    help="name=tracker_yaml[:reid]; the first one is used for the overlays")
    ap.add_argument("--assoc_on", nargs="*", default=["tags:botsort", "val:botsort", "pano_small:botsort",
                                                     "pano_small:sparse", "pano_val:botsort", "pano_probe:botsort",
                                                     "pano_all:botsort"],
                    help="variant:tracker combinations to build 3D objects from")
    ap.add_argument("--assoc_modes", nargs="+", default=["frame:1.2:max", "frame:1.4:max", "frame:1.2:3d", "commit:1.2"],
                    help="the first mode also gets the object-check table (plane / probe / nested)")
    ap.add_argument("--merge_cos", type=float, default=0.7)
    ap.add_argument("--fusion_embeddings", nargs="+", default=["yoloe", "clip", "concat"],
                    help="embeddings the 3D association is run with: yoloe, clip (NOVIC DFN5B ViT-H on the padded box "
                         "crop, as the pipeline embeds), concat (both, cosine = mean of the two)")
    ap.add_argument("--clip_assoc_on", nargs="*", default=["tags:botsort", "pano_small:botsort", "pano_all:botsort"],
                    help="variant:tracker combinations that also get the clip / concat association (needs NOVIC)")
    ap.add_argument("--no_legacy_check", dest="legacy_check", action="store_false")
    ap.add_argument("--max_frames", type=int, default=0)
    ap.add_argument("--combine", action="store_true", help="only write results/yoloe_only/comparison.md")
    ap.add_argument("--out_root", default=None)
    args = ap.parse_args()
    global OUT_ROOT
    if args.out_root:
        OUT_ROOT = REPO_ROOT / args.out_root
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    if args.combine:
        reports = [json.loads(p.read_text()) for p in sorted(OUT_ROOT.glob("*/report.json"))]
        (OUT_ROOT / "comparison.md").write_text(render(reports))
        print(render(reports))
        return 0
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    from object_fusion._dovsg_import import ensure_dovsg_importable
    ensure_dovsg_importable(final_config()["external"]["scene_graph_generation_root"])
    run_scene(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
