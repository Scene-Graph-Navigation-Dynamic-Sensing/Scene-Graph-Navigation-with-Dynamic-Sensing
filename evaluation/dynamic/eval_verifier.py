#!/usr/bin/env python3
"""Would the robot recognise the target when it looks at it? On a trial's new-visit frames (raw/: rgb, depth, poses in
the sim frame) with the objects' true positions (layout.json), per target and verifier:
  seen     frames in which the target's true place is in view, unhidden, within --max_range
  hit      ... and a detection of the target lies within --radius of it
  false    frames with a detection of the target further than 2 x --radius from every object that counts as it
YOLOE: the search's own test (verify_target.frame_target_probs, name only: no memory of an unrecognised target).
Grounding DINO: asked for the phrase. Every detection is kept in --out (json), so thresholds are compared afterwards.

    python evaluation/dynamic/eval_verifier.py --trial <h3L1> --scene_graph outputs/scene_graphs/h3L1_upd.pkl --out v.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
TARGETS = {"basket": ["basket_75"], "ceramic jar": ["pot_43"], "bird figurine": ["candle_79"], "vase": ["vase_45"],
           "chair": ["chair_73", "chair_74"], "stool": ["stool_39", "stool_41"]}


def lift(box, depth, K, pose):
    """World xyz of a box: the median depth of its middle half."""
    x1, y1, x2, y2 = box
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    crop = depth[max(int(cy - h / 4), 0):int(cy + h / 4) + 1, max(int(cx - w / 4), 0):int(cx + w / 4) + 1]
    crop = crop[crop > 0.1]
    if not crop.size:
        return None
    z = float(np.median(crop))
    p = np.array([(cx - K[0, 2]) / K[0, 0] * z, (cy - K[1, 2]) / K[1, 1] * z, z])
    return pose[:3, :3] @ p + pose[:3, 3], z


def in_view(xy, depth, K, pose, max_range, heights=(0.1, 0.2, 0.3, 0.5)):
    """The column above xy shows in the image with the measured depth at its distance."""
    h, w = depth.shape
    for zz in heights:
        c = pose[:3, :3].T @ (np.array([*xy, zz]) - pose[:3, 3])
        if not 0.4 < c[2] < max_range:
            continue
        u, v = K[0, 0] * c[0] / c[2] + K[0, 2], K[1, 1] * c[1] / c[2] + K[1, 2]
        if 8 <= u < w - 8 and 8 <= v < h - 8 and abs(depth[int(v), int(u)] - c[2]) < 0.3:
            return True
    return False


def table(rows, targets, truth, thr, radius):
    lines = ["| target | seen | " + " | ".join(f"{m} hit | {m} false" for m in thr) + " |",
             "|---|---:|" + "---:|" * (2 * len(thr))]
    for t in targets:
        sel = [r for r in rows if r["target"] == t]
        seen = [r for r in sel if r["seen"]]
        own = [np.array(truth[o]) for o in TARGETS[t]]
        near = lambda d: min(np.linalg.norm(np.array(d["xyz"][:2]) - o) for o in own)
        cells = []
        for m, th in thr.items():
            ok = lambda r: [d for d in r[m.split("@")[0]] if d["score"] >= th]
            hit = sum(any(near(d) <= radius for d in ok(r)) for r in seen)
            false = sum(any(near(d) > 2 * radius for d in ok(r)) for r in sel)
            cells.append(f"{hit}/{len(seen)} | {false}/{len(sel)}")
        lines.append(f"| {t} | {len(seen)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trial", type=Path, required=True)
    ap.add_argument("--scene_graph", required=True)
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--max_range", type=float, default=3.0)
    ap.add_argument("--radius", type=float, default=0.35)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    from object_fusion._dovsg_import import ensure_dovsg_importable
    from perception.detection.grounding_dino import GroundingDINO
    from scripts.verify_target import frame_target_probs, load_graph, load_models
    from task_planning.object_search import candidate_classes, search_params

    cfg = yaml.safe_load((REPO / args.config).read_text())
    ensure_dovsg_importable(cfg["external"]["scene_graph_generation_root"])
    truth = json.loads((args.trial / "layout.json").read_text())["truth"]
    raw = args.trial / "raw"
    cam = yaml.safe_load((raw / "camera.yaml").read_text())
    K = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1]])
    node_class, _, _, space, _ = load_graph(args.scene_graph)
    models, sp, gd = load_models(cfg, space), search_params(space), GroundingDINO()
    text = {t: [models[1].embed_text(candidate_classes(t, set(node_class.values())))] for t in TARGETS}
    rows = []
    for f in sorted((raw / "rgb").glob("*.jpg"))[::args.every]:
        rgb = np.asarray(Image.open(f).convert("RGB"))
        depth = np.asarray(Image.open(raw / "depth" / f"{f.stem}.png")).astype(np.float32) / 1000.0
        pose = np.loadtxt(raw / "poses" / f"{f.stem}.txt").reshape(4, 4)
        k = K.copy(); k[:2] *= rgb.shape[1] / cam["width"]
        if depth.shape != rgb.shape[:2]:
            depth = np.asarray(Image.fromarray(depth).resize(rgb.shape[1::-1], Image.NEAREST))
        place = lambda pairs: [{"score": round(float(s), 3), "xyz": np.round(q[0], 3).tolist(), "range": round(q[1], 2)}
                               for b, s in pairs if (q := lift(b, depth, k, pose)) is not None]
        for t, ids in TARGETS.items():
            probs, boxes, _, _ = frame_target_probs(rgb, text[t], *models, logit_scale=sp["logit_scale"])
            b2, s2 = gd.detect(rgb, t)
            rows.append({"frame": f.stem, "target": t, "seen": any(in_view(truth[i], depth, k, pose, args.max_range) for i in ids),
                         "yoloe": place([(b[0], p) for b, p in zip(boxes, probs) if p >= 0.2]), "gdino": place(zip(b2, s2))})
    args.out.write_text(json.dumps({"truth": truth, "rows": rows}))
    print(table(rows, TARGETS, truth, {"yoloe": 0.5, "yoloe@w": 0.3, "gdino": 0.3, "gdino@m": 0.4, "gdino@h": 0.5}, args.radius))


if __name__ == "__main__":
    main()
