#!/usr/bin/env python3
"""
verify_target.py — Is the target in the frames the robot saw at the goal?
===========================================================================
Runs the prompt-free YOLOE detector on the frames, embeds each detection crop
with NOVIC's image encoder, and classifies it zero-shot against the target
name and the other classes of the scene graph
(task_planning/object_search.py). Used by scripts/sim_go_to.sh --search.

Exit code: 0 target found, 3 target not found, 1 error.

Usage:
    python scripts/verify_target.py --frames_dir <dir of .jpg> --target "mug" \\
        --scene_graph outputs/scene_graphs/<scene>.pkl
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
from task_planning.object_search import target_found, target_probs

logger = logging.getLogger("verify_target")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames_dir", required=True, help="Directory of RGB .jpg frames seen at the goal")
    p.add_argument("--target", required=True, help="Class name of the object searched for, e.g. 'mug'")
    p.add_argument("--scene_graph", required=True,
                   help="Saved scene graph; its other class names are the alternatives a crop is scored against")
    p.add_argument("--config", default="configs/pipeline.yaml")
    p.add_argument("--max_frames", type=int, default=10, help="Frames used, spread evenly over the directory")
    p.add_argument("--min_prob", type=float, default=0.5)
    p.add_argument("--min_frames", type=int, default=2, help="Frames that must show the target")
    p.add_argument("--out_json", default=None, help="Write the per-frame scores here")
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
    if len(frames) > args.max_frames:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, args.max_frames).round().astype(int)]

    ensure_dovsg_importable(cfg["external"]["scene_graph_generation_root"])
    from scene_graph.storage.serializer import load_scene_graph
    scene_graph = load_scene_graph(args.scene_graph)["scene_graph"]
    target = args.target.strip().lower()
    others = sorted({n.node_class.strip().lower() for n in scene_graph.object_nodes.values()} - {target})
    classes = [target] + others

    from perception.detection.yoloe_seg_detector import YOLOESegDetector
    from semantic_decoding.novic.crop_utils import extract_crop
    from semantic_decoding.novic.novic_decoder import NOVICDecoder

    det_cfg, sd_cfg = cfg["detection"], cfg["semantic_decoding"]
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
        return 1
    class_text = decoder.embed_text(classes)

    per_frame, report = [], []
    for f in frames:
        rgb = np.asarray(Image.open(f).convert("RGB"))
        dets = detector.detect(rgb)
        crops = [extract_crop(rgb, d.bbox, d.mask, mode=sd_cfg.get("crop_mode", "bbox")) for d in dets]
        crops = [c for c in crops if c.size]
        probs = target_probs(decoder.embed_crops(crops), class_text) if crops else np.zeros(0, np.float32)
        per_frame.append(probs)
        report.append({"frame": f.name, "detections": len(dets),
                       "best_target_prob": float(probs.max()) if len(probs) else 0.0})

    found = target_found(per_frame, min_prob=args.min_prob, min_frames=args.min_frames)
    summary = {"target": target, "found": found, "frames": report,
               "min_prob": args.min_prob, "min_frames": args.min_frames}
    print(json.dumps(summary, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, indent=2))
    return 0 if found else 3


if __name__ == "__main__":
    sys.exit(main())
