#!/usr/bin/env python3
"""
verify_target.py — Is the target in the frames the robot saw at the goal?
===========================================================================
Runs the prompt-free YOLOE detector on the frames, embeds each detection crop
with NOVIC's image encoder, and classifies it zero-shot against the target
name, the other classes of the scene graph and a list of common indoor things
(task_planning/object_search.py). Used by scripts/sim_go_to.sh --search.

With the recorder's depth/ and camera.json next to frames/ (and the sim pose
in frames.csv), it also writes to --out_json:
  target_xyz     where the target is, in the scene graph's map frame (found only)
  candidate_xyz  not found, but the target name alone matched (the crops did not
                 look like the remembered instance): where to look again, from a
                 better distance (scripts/sim_go_to.sh walks there and re-checks)
  seen_nodes     the scene-graph nodes the camera saw (searched, when not found)
--alignment is the map -> sim JSON of navigation/sim_alignment.py.

Exit code: 0 target found, 3 target not found, 1 error.

Usage:
    python scripts/verify_target.py --frames_dir <rec>/frames --target "mug" \\
        --scene_graph outputs/scene_graphs/<scene>.pkl [--alignment <map_to_sim.json>]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from object_fusion._dovsg_import import ensure_dovsg_importable
from task_planning.second_opinion import SecondOpinion, box_depth, object_window
from task_planning.object_search import (candidate_classes, drop_rejected, instance_margin, localize, localize_clusters,
                                         localize_views, near_regions, nearest_view, neighbour_frames, obstacle_points, search_params,
                                         target_found, target_probs, visible_nodes)

logger = logging.getLogger("verify_target")


def load_graph(scene_graph_pkl):
    """(node id -> lower-case class, node id -> centroid in the map frame,
    node id -> image embedding, embedding space "clip" / "yoloe", ids of the
    missing objects) of a saved scene graph (dovsg must be importable). A
    missing object (scene_graph/storage/missing_objects.py) has a class and an
    embedding but no centroid."""
    from scene_graph.storage.serializer import load_scene_graph
    d = load_scene_graph(scene_graph_pkl)
    node_class = {k: n.node_class.strip().lower() for k, n in d["scene_graph"].object_nodes.items()}
    centroids = {k: np.asarray(v, dtype=float) for k, v in (d.get("node_centroids") or {}).items()
                 if v is not None}
    embeddings = {k: np.asarray(v, dtype=np.float32) for k, v in (d.get("node_embeddings") or {}).items()
                  if v is not None}
    missing = {r["id"]: r for r in d.get("missing_objects") or []}
    for k, r in missing.items():
        node_class[k] = r["class"].strip().lower()
        if r["embedding"] is not None:
            embeddings[k] = np.asarray(r["embedding"], dtype=np.float32)
    return node_class, centroids, embeddings, d["embedding_space"], set(missing)


def load_views(rec_dir: Path, names: list[str]):
    """(K, image size, {frame name: (pose, depth in m)}) from a sim_camera_recorder
    run with --depth, or None when it has no depth."""
    import csv
    cam = rec_dir / "camera.json"
    if not cam.exists() or not (rec_dir / "depth").is_dir():
        return None
    c = json.loads(cam.read_text())
    rows = {f"{int(r['frame']):06d}.jpg": r for r in csv.DictReader(open(rec_dir / "frames.csv"))}
    views = {}
    for name in names:
        r, dp = rows.get(name), rec_dir / "depth" / name.replace(".jpg", ".png")
        if r is None or not dp.exists() or "z" not in r:
            continue
        depth = np.asarray(Image.open(dp), dtype=np.float32) / 1000.0
        pose = (float(r["x"]), float(r["y"]), float(r["yaw"]), float(r["z"]))
        if r.get("roll") and r.get("pitch"):
            pose += (float(r["roll"]), float(r["pitch"]))
        views[name] = (pose, depth)
    return (c["fx"], c["fy"], c["cx"], c["cy"]), (c["width"], c["height"]), views


def load_models(cfg: dict, space: str = "clip"):
    """(detector, embedder, crop mode) from the pipeline config for a graph
    of the given embedding space, or None when the NOVIC checkpoint does not
    load. "yoloe": prompt-free YOLOE whose detections carry their own
    embeddings, and YOLOE's text tower (no CLIP, no crops); "clip": YOLOE
    masks, NOVIC's CLIP on the crops."""
    det_cfg, sd_cfg = cfg["detection"], cfg["semantic_decoding"]
    if space == "yoloe":
        from perception.detection.yoloe_pf_embedder import YOLOEPromptFree
        from semantic_decoding.yoloe_embedder import YOLOEEmbedder
        c = det_cfg.get("yoloe_clean") or {}
        detector = YOLOEPromptFree(det_cfg["weights"], c.get("text_weights"), det_cfg.get("conf_thresh", 0.10),
                                   det_cfg.get("iou_thresh", 0.5), det_cfg.get("img_size", 1024),
                                   det_cfg.get("device", "cuda"),
                                   projection_cache=str(REPO_ROOT / "data" / "cache" /
                                                        (Path(det_cfg["weights"]).stem + ".textproj.npz")))
        return detector, YOLOEEmbedder.from_config(sd_cfg, det_cfg), None
    from perception.detection.yoloe_seg_detector import YOLOESegDetector
    from semantic_decoding.novic.novic_decoder import NOVICDecoder

    detector = YOLOESegDetector(
        weights_path=det_cfg["weights"],
        conf_thresh=det_cfg.get("conf_thresh", 0.25),
        iou_thresh=det_cfg.get("iou_thresh", 0.5),
        img_size=det_cfg.get("img_size", 640),
        device=det_cfg.get("device", "cuda"),
        fix_channel_order=det_cfg.get("fix_channel_order", True),
    )
    decoder = NOVICDecoder(
        novic_dir=sd_cfg["novic_dir"],
        checkpoint_path=sd_cfg["novic_checkpoint"],
        gencfg=sd_cfg["gencfg"],
        device=sd_cfg.get("device", "cuda"),
    )
    if decoder.is_stub:
        logger.error("NOVIC checkpoint not loaded; cannot verify the target.")
        return None
    return detector, decoder, sd_cfg.get("crop_mode", "bbox")


def on_object(depth: np.ndarray, box_mask) -> tuple:
    """(depth kept on the detection's mask only, its box), for localize(): behind a thin object the box holds
    mostly background (room_0, 2026-12-10: the vase 4.9 m away was placed on the wall, 1.35 m behind it)."""
    box, mask = box_mask
    if mask is None or mask.shape != depth.shape or not (depth[mask] > 0).any():
        return depth, box
    return np.where(mask, depth, 0), box


def backed_by_memory(probs, margins, dets: list, seen_at: list, K, min_prob: float, radius: float = 0.5):
    """probs with a detection within radius m (floor plane) of a place where the memory update saw the target
    (seen_at) raised to min_prob when it looks more like the target instance than like any other node, whatever
    its name scores: the update already named the object there. dets: (pose, depth, bbox) per detection.
    room_0, 2026-12-10: the vase on the floor, seen from 1 m, was a "toy" in 3 of 4 frames (margin +0.017 to
    +0.032), where the update had just added a vase; the white pot's margin is -0.088 or less."""
    probs = np.array(probs, dtype=np.float32)
    for i, (m, d) in enumerate(zip(margins, dets)):
        if m < 0 or probs[i] >= min_prob:
            continue
        p = localize([d], K)
        if p is not None and any(np.hypot(*(p[:2] - s[:2])) < radius for s in seen_at):
            probs[i] = min_prob
    return probs


def agreed(second, rgb, boxes: list, depth: np.ndarray, fx: float, wanted: list, min_prob: float) -> set:
    """Of the detections `wanted` (indices), those the second model also calls the target (second_opinion.py). One without
    depth has no size: it is judged by its box."""
    if not wanted:
        return set()
    size = (rgb.shape[1], rgb.shape[0])
    windows = [object_window(boxes[i][0], box_depth(depth, boxes[i]) or 1e6, fx, size, second.crop_m) for i in wanted]
    return {i for i, p in zip(wanted, second(rgb, windows)) if p >= min_prob}


def frame_target_probs(rgb: np.ndarray, class_text: list, detector, decoder, crop_mode: str | None,
                       memory=None, strong_margin: float | None = None, min_prob: float = 0.5,
                       logit_scale: float = 100.0, min_margin: float = 0.03, near: list | None = None,
                       margins: list | None = None, own_text: np.ndarray | None = None, own: list | None = None,
                       own_must_win: bool = True):
    """(target probability per kept crop, their (box, mask), number of detections,
    probabilities from the name alone) for one RGB frame.
    class_text: one (C, F) array per name of the target, that name first; a crop scores its best name.
    memory = (node embeddings (M, F), is-target (M,)): a crop that does not
    look like a remembered target instance gets probability 0, and one that
    looks like it by at least strong_margin counts as the target (at least
    min_prob) whatever its name scores: room_0's vase, seen from 1 m on the
    floor, was named "candle" (0.65) while it matched the remembered vase by
    +0.04..+0.08, and every crop named "vase" that was not it by -0.09 or less."""
    from semantic_decoding.novic.crop_utils import extract_crop

    # own_text: the target's name first, every other name after it (its aliases too); own gets each crop's
    # probability under it: the name alone, no look-alike test (--guessed)
    dets = detector.detect(rgb)
    if getattr(decoder, "space", None) == "yoloe":       # each detection's own YOLOE embedding
        kept = [(d.embedding, (d.bbox, d.mask)) for d in dets]
    else:
        kept = [(extract_crop(rgb, d.bbox, d.mask, mode=crop_mode), (d.bbox, d.mask)) for d in dets]
        kept = [(c, b) for c, b in kept if c.size]
    if not kept:
        return np.zeros(0, np.float32), [], len(dets), np.zeros(0, np.float32)
    emb = decoder.embed_crops([c for c, _ in kept])
    raw = np.max([target_probs(emb, t, logit_scale=logit_scale) for t in class_text], axis=0)
    if own is not None:
        own.extend(target_probs(emb, own_text, logit_scale=logit_scale, must_win=own_must_win))
    if near is not None:        # the target's best probability in this frame, also where another name won
        near.append(max(float(target_probs(emb, t, logit_scale=logit_scale, must_win=False).max()) for t in class_text))
    probs = raw
    if memory is not None:
        margin = instance_margin(emb, *memory)
        if margins is not None:
            margins.extend(margin)
        probs = np.where(margin >= min_margin, raw, 0.0)
        if strong_margin is not None and strong_margin >= 0:
            probs = np.where(margin >= strong_margin, np.maximum(probs, min_prob), probs)
        probs = probs.astype(np.float32)
    return probs, [(np.asarray(b, dtype=float), m) for _, (b, m) in kept], len(dets), raw


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames_dir", required=True, help="Directory of RGB .jpg frames seen at the goal")
    p.add_argument("--target", required=True, help="Class name of the object searched for, e.g. 'mug'")
    p.add_argument("--scene_graph", required=True,
                   help="Saved scene graph; its other class names are the alternatives a crop is scored against")
    p.add_argument("--config", default="configs/pipeline.yaml")
    p.add_argument("--alignment", default=None,
                   help="map -> sim JSON (navigation/sim_alignment.py); default: map frame = sim frame")
    p.add_argument("--max_frames", type=int, default=16, help="Frames used, spread evenly over the directory")
    p.add_argument("--min_prob", type=float, default=None,
                   help="default: the graph's embedding space's (task_planning/object_search.py SEARCH_PARAMS)")
    p.add_argument("--weak_prob", type=float, default=None,
                   help="not found, but a frame scored the target this high: its place is still written as "
                        "candidate_xyz, to look again from closer (a vase 3 m away scored 0.47 in room_0)")
    p.add_argument("--no_instance_match", action="store_true",
                   help="text match only: do not require crops to look like a remembered target instance")
    p.add_argument("--target_nodes", nargs="*", default=[],
                   help="the memory nodes that are the target (the planner's target_ids). Every other node, also of "
                        "the same class, is then a look-alike for the instance test: room_0 holds three vases. "
                        "Default: all nodes of the target's class")
    p.add_argument("--searched", nargs="*", default=[],
                   help="memory nodes the search has looked at: when every remembered target instance is among "
                        "them (its place was seen without it) the instance test is looser (moved_margin), since the "
                        "target has moved and may look different where it is now (room_0 test R1_vase, 2026-12-09: "
                        "the vase, moved to the floor, was rejected as 'instance mismatch'). Not off: the name alone "
                        "took the flower vase on the coffee table for it (M1_vase)")
    p.add_argument("--rejected", default="",
                   help="places (map frame, 'x,y,z;x,y,z') looked at from close by and found not to be the target: "
                        "a target seen there does not count")
    p.add_argument("--seen_at", default="",
                   help="places (map frame, 'x,y,z;x,y,z') where the memory update saw the target: a detection there "
                        "that matches the remembered instance counts whatever its name scores")
    p.add_argument("--check_place", default="",
                   help="a place (map frame, 'x,y,z'): writes place_in_view, whether the camera saw it")
    p.add_argument("--guessed", action="store_true",
                   help="no target node has the requested name (the planner only guessed at them, or found none). At one "
                        "of --regions the name alone then counts: the ceramic jar was refused at its real place for not "
                        "looking like vase_0 (H3 layout h3bL0, 2026-12-23)")
    p.add_argument("--regions", default="",
                   help="with --guessed: places (map frame, 'x,y,z;x,y,z') where something the detector did not name "
                        "appeared, not searched yet. A find away from all of them waits (deferred_xyz)")
    p.add_argument("--region_prob", type=float, default=None,
                   help="with --regions: at one of them the target's name counts from this probability, even when another "
                        "name scores higher (default: --min_prob, and it must win)")
    p.add_argument("--second_model", default="",
                   help="with --guessed: an open_clip model that must agree with every name match (hf-hub:apple/DFN5B-CLIP-ViT-H-14-378)")
    p.add_argument("--second_prob", type=float, default=0.5)
    p.add_argument("--second_crop_m", type=float, default=0.5, help="real size of the window the second model sees")
    p.add_argument("--accept_anywhere", action="store_true", help="the search's last place: no find waits")
    p.add_argument("--min_frames", type=int, default=2, help="Frames that must show the target")
    p.add_argument("--max_found_range", type=float, default=3.0,
                   help="seen only from further away than this (m): a candidate to look at from close by, not found")
    p.add_argument("--strong_margin", type=float, default=None,
                   help="A crop matching a remembered target instance by this much counts as the target whatever "
                        "its name scores (negative: off)")
    p.add_argument("--out_json", default=None, help="Write the per-frame scores here")
    p.add_argument("--obstacles_out", default=None,
                   help="Write the depth points seen (map frame, .npy) here, for run_navigation.py --extra_obstacles")
    return p


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = build_arg_parser().parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path
    cfg = yaml.safe_load(config_path.read_text())

    frames = sorted(Path(args.frames_dir).glob("*.jpg"))
    if not frames:
        logger.error(f"No .jpg frames in {args.frames_dir}")
        return 1
    loaded = load_views(Path(args.frames_dir).parent, [f.name for f in frames])
    K, size, views = loaded if loaded is not None else (None, None, {})
    if views:   # only frames with depth can place the target
        frames = [f for f in frames if f.name in views]
    all_frames = frames
    if len(frames) > args.max_frames:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, args.max_frames).round().astype(int)]

    ensure_dovsg_importable(cfg["external"]["scene_graph_generation_root"])
    node_class, centroids, embeddings, space, missing = load_graph(args.scene_graph)
    sp = search_params(space)
    for k in ("min_prob", "weak_prob", "strong_margin"):
        if getattr(args, k) is None:
            setattr(args, k, sp[k])
    logger.info(f"embedding space {space}: {sp}")
    classes = candidate_classes(args.target, set(node_class.values()))
    target = classes[0]
    memory = None
    ids = sorted(embeddings)
    chosen = {n for n in args.target_nodes if n in embeddings}
    is_target = np.array([i in chosen if chosen else node_class.get(i) == target for i in ids], dtype=bool)
    # the memory may know the target under another word (the "pot" is a "vase" there): a crop with that name
    # passes the name test too, and the instance test tells it from the others of that name
    aliases = sorted({node_class[n].strip().lower() for n in chosen} - {target})
    classes = [c for c in classes if c not in aliases]
    gone = is_target.any() and all(i in set(args.searched) | missing for i, t in zip(ids, is_target) if t)
    if gone:
        logger.info(f"every remembered target instance was searched without it or is missing: margin {sp['moved_margin']}")
    if not args.no_instance_match and is_target.any():
        memory = (np.stack([embeddings[i] for i in ids]), is_target)
        logger.info(f"instance match against {', '.join(i for i, t in zip(ids, is_target) if t)}")

    T = np.eye(4)   # map -> sim
    if args.alignment:
        T = np.asarray(json.loads(Path(args.alignment).read_text())["map_to_sim"], dtype=float)

    def places(text):       # map frame 'x,y,z;...' -> points in the sim frame
        return [T[:3, :3] @ np.array(r.split(","), dtype=float) + T[:3, 3] for r in text.split(";") if r]
    seen_at = places(args.seen_at)

    models = load_models(cfg, space)
    if models is None:
        return 1
    class_text = [models[1].embed_text([name] + classes[1:]) for name in [target] + aliases]

    regions = places(args.regions) if args.guessed else []
    own_text = models[1].embed_text([target] + classes[1:] + aliases) if regions else None
    own_hits, region_prob = [], args.min_prob if args.region_prob is None else args.region_prob
    per_frame, report, hits, raw_frames, raw_hits, weak_hits = [], [], [], [], [], []
    score_args = dict(memory=memory, strong_margin=args.strong_margin, min_prob=args.min_prob,
                      logit_scale=sp["logit_scale"], min_margin=sp["moved_margin" if gone else "min_margin"])
    second = SecondOpinion(args.second_model, [target] + classes[1:], args.second_crop_m) if args.second_model and args.guessed else None
    asked = refused = 0
    soft = {}
    for f in frames:
        rgb = np.asarray(Image.open(f).convert("RGB"))
        near, margins, own = [], [], [] if regions else None
        probs, boxes, n_det, raw = frame_target_probs(rgb, class_text, *models, near=near, margins=margins,
                                                      own_text=own_text, own=own,
                                                      own_must_win=args.region_prob is None, **score_args)
        if second is not None and f.name in views:
            wanted = [i for i in range(len(boxes)) if probs[i] >= args.min_prob or (own and own[i] >= region_prob)]
            yes = agreed(second, rgb, boxes, views[f.name][1], K[0], wanted, args.second_prob)
            asked, refused = asked + len(wanted), refused + len(wanted) - len(yes)
            probs = np.array([0.0 if i in wanted and i not in yes else p for i, p in enumerate(probs)], np.float32)
            own = own and [0.0 if i in wanted and i not in yes else p for i, p in enumerate(own)]
        if seen_at and margins and f.name in views:
            probs = backed_by_memory(probs, margins, [(views[f.name][0], *on_object(views[f.name][1], b)) for b in boxes],
                                     seen_at, K, args.min_prob)
        soft[f.name] = near[0] if near else 0.0
        per_frame.append(probs)
        raw_frames.append(raw)
        report.append({"frame": f.name, "detections": n_det,
                       "best_target_prob": float(probs.max()) if len(probs) else 0.0})
        if f.name in views:
            pose, depth = views[f.name]
            hits += [(f.name, pose, *on_object(depth, b)) for p, b in zip(probs, boxes) if p >= args.min_prob]
            own_hits += [(f.name, pose, *on_object(depth, b)) for p, b in zip(own or [], boxes) if p >= region_prob]
            raw_hits += [(pose, *on_object(depth, b)) for p, b in zip(raw, boxes) if p >= args.min_prob]
            weak_hits += [(pose, *on_object(depth, b)) for p, b in zip(probs, boxes) if p >= args.weak_prob]

    found = target_found(per_frame, min_prob=args.min_prob, min_frames=args.min_frames)
    # nothing certain, but the target came close in a frame: score the frames next to it, which the even
    # sampling skipped. Neighbours are nearly one view, so they only give places to look at from closer
    # (room_0 test U3_basket, 2026-12-09: "shoe" beat "basket" 0.57 to 0.26 in the one sampled frame, and
    # the frames 5 and 10 later, not sampled, gave the basket 0.8)
    near_hits = []
    if not found and views:
        by_name = {f.name: f for f in all_frames}
        for name in neighbour_frames([f.name for f in all_frames], soft):
            rgb = np.asarray(Image.open(by_name[name]).convert("RGB"))
            probs, boxes, _, _ = frame_target_probs(rgb, class_text, *models, **score_args)
            near_hits += [(views[name][0], *on_object(views[name][1], b)) for p, b in zip(probs, boxes) if p >= args.min_prob]
    summary = {"target": target, "found": found, "frames": report, "classes": len(classes),
               "instance_match": memory is not None,
               "min_prob": args.min_prob, "min_frames": args.min_frames}
    if second is not None:
        summary["second_opinion"] = {"model": args.second_model, "asked": asked, "refused": refused}
    if loaded is not None and args.obstacles_out:
        Ti = np.linalg.inv(T)
        obs = obstacle_points(list(views.values()), K) @ Ti[:3, :3].T + Ti[:3, 3]
        np.save(args.obstacles_out, obs.astype(np.float32))
        summary["obstacle_points"] = int(len(obs))
    if loaded is not None:
        sim_centroids = {k: (T[:3, :3] @ c + T[:3, 3]) for k, c in centroids.items()}
        summary["seen_nodes"] = sorted(visible_nodes(sim_centroids, list(views.values()), K, size))
        Ti = np.linalg.inv(T)
        one_view = []
        rejected = places(args.rejected)
        if args.check_place:    # its own point only, hidden does not count: a place not seen is not ruled out
            summary["place_in_view"] = bool(visible_nodes({"p": places(args.check_place)[0]}, list(views.values()), K, size,
                                                          near=0.0, ring_min=0))
        # a target the memory only guesses at: at a place where something appeared its name is enough, and so is the
        # guessed node itself (the usual test: name or alias, and its look), which was then the right guess
        at_region = []
        for some in (own_hits, hits) if regions else ():
            at_region = at_region or [g for g in drop_rejected(near_regions(localize_views(some, K), regions), rejected)
                                      if g[1] >= args.min_frames]
            if at_region:
                found = summary["found"] = True
                hits = some
                break
        if at_region:
            summary["found_why"] = "seen where something appeared since the last visit"
        if found:
            # min_frames frames must see the target at one place, not each a different look-alike
            groups = at_region or localize_views(hits, K)
            kept = drop_rejected(groups, rejected)
            if groups and not kept:
                found = summary["found"] = False
                summary["not_found_why"] = "seen only at places already rejected from close by"
            groups = kept
            if groups and groups[0][1] >= args.min_frames and regions and not at_region and not args.accept_anywhere:
                # the bird figurine was "found" 5.6 m from it with its own region still to be looked at (h3bL0)
                found = summary["found"] = False
                summary["deferred_xyz"] = [round(float(x), 3) for x in Ti[:3, :3] @ groups[0][0] + Ti[:3, 3]]
                summary["not_found_why"] = "seen away from every place where something appeared: those first"
            elif groups and groups[0][1] >= args.min_frames and (
                    dist := nearest_view(groups[0][0], hits, K=K)) > args.max_found_range:
                # the robot has to walk there anyway: look again from close by before calling it found
                found = summary["found"] = False
                summary["not_found_why"] = f"seen from {dist:.1f} m only"
                one_view = [(p, n, f"seen in {n} frames from {dist:.1f} m") for p, n in groups]
            elif groups and groups[0][1] >= args.min_frames:
                summary["target_xyz"] = [round(float(x), 3) for x in Ti[:3, :3] @ groups[0][0] + Ti[:3, 3]]
                summary["target_frames"] = groups[0][1]
            elif groups:
                found = summary["found"] = False
                summary["not_found_why"] = f"no place seen in {args.min_frames} frames: {[n for _, n in groups]}"
                one_view = [(p, n, f"seen in {n} frame(s) only") for p, n in groups]
        if not found:
            summary.pop("found_why", None)
            # every place the target may be, best first: name matches that failed the instance check
            # (min_frames frames), then weak detections; the search tries the first not yet rejected
            # (in room_0 a rejected look-alike hid the real vase when only one was kept)
            cands = list(one_view)
            if memory is not None and target_found(raw_frames, min_prob=args.min_prob, min_frames=args.min_frames):
                cands += [(p, n, "name match, instance mismatch") for p, n in localize_clusters(raw_hits, K)]
            cands += [(p, n, f"weak: {n} detection(s) >= {args.weak_prob}") for p, n in localize_clusters(weak_hits, K)]
            cands += [(p, n, f"near miss: {n} neighbouring frame(s)") for p, n in localize_clusters(near_hits, K)]
            if regions and not args.accept_anywhere:    # look again only where something appeared; no time for the rest yet
                cands = [c for c in cands if near_regions([c[:2]], regions)]
            seen = []
            summary["candidates"] = []
            for p_sim, n, why in cands:
                if any(np.hypot(*(p_sim[:2] - q[:2])) < 0.5 for q in seen):
                    continue
                seen.append(p_sim)
                summary["candidates"].append({"xyz": [round(float(x), 3) for x in Ti[:3, :3] @ p_sim + Ti[:3, 3]],
                                              "detections": n, "why": why})
            if summary["candidates"]:
                summary["candidate_xyz"] = summary["candidates"][0]["xyz"]
                summary["candidate_why"] = summary["candidates"][0]["why"]
    print(json.dumps(summary, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, indent=2))
    return 0 if found else 3


if __name__ == "__main__":
    sys.exit(main())
