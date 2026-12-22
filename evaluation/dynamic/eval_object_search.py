#!/usr/bin/env python3
"""Offline check of the object search on an Infinigen dynamic episode.

The search (task_planning/object_search.py) has two decisions to make when the
robot reaches a place: "the target is not here" at the place the memory
predicted, and "the target is here" at the place it was moved to. This script
tests both with the episode's ground truth, without the simulator.

Cases: every move / remove event whose object the camera saw at its old
place before the event. For each case, frames after the event (every
--stride'th frame of the episode) are picked from the ground truth:

  from frames   the object's old centroid projects into the image at <= 4 m,
                and the depth there reaches the centroid (the view is not
                blocked). The object must NOT be found here.
  to frames     the object itself covers >= 400 pixels of the instance mask
                (moves only). The object must be found here.

Each frame set goes through the same check as scripts/verify_target.py
(prompt-free YOLOE crops, NOVIC zero-shot against the target and the memory
graph's classes, found when >= min_frames frames show it).

    python evaluation/dynamic/eval_object_search.py --episode <E> \\
        --scene_graph outputs/scene_graphs/<n>_memory.pkl --out <WORK>/<ep>_search.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from task_planning.object_search import search_params, target_found

logger = logging.getLogger("eval_object_search")

MIN_PIXELS = 400        # the episode's own "identified" rule (dynamic_scenes README)
MAX_RANGE_M = 4.0
DEPTH_SLACK_M = 0.15    # the depth at the old centroid may be this much short of it


def gt_name(cls: str) -> str:
    return cls.replace("_", " ").strip().lower()


def load_states(ep: Path) -> list[dict]:
    return json.loads((ep / "scene_graphs" / "timeline.json").read_text())["states"]


def state_nodes(ep: Path, k: int) -> dict[int, dict]:
    d = json.loads((ep / "scene_graphs" / f"state_{k:02d}.json").read_text())
    return {n["id"]: n for n in d["nodes"] if isinstance(n["id"], int)}


def pixel_counts(ep: Path, frames: list[int], ids: set[int]) -> dict[int, dict[int, int]]:
    """{frame: {object id: pixels}} for the given ids, one read per frame."""
    out = {}
    for f in frames:
        inst = cv2.imread(str(ep / "instance" / f"{f:06d}.png"), cv2.IMREAD_UNCHANGED)
        u, n = np.unique(inst, return_counts=True)
        out[f] = {int(i): int(c) for i, c in zip(u, n) if int(i) in ids}
    return out


def sees_place(ep: Path, frame: int, point: np.ndarray, K: dict) -> bool:
    """The camera at `frame` looks at `point` (world, metres) with nothing in between."""
    c2w = np.loadtxt(ep / "poses" / f"{frame:06d}.txt")
    p = np.linalg.inv(c2w) @ np.append(point, 1.0)
    z = p[2]
    if not 0.3 < z <= MAX_RANGE_M:
        return False
    u, v = K["fx"] * p[0] / z + K["cx"], K["fy"] * p[1] / z + K["cy"]
    mu, mv = 0.1 * K["width"], 0.1 * K["height"]
    if not (mu <= u < K["width"] - mu and mv <= v < K["height"] - mv):
        return False
    depth = np.load(ep / "depth" / f"{frame:06d}.npy")
    d = depth[int(v), int(u)]
    return d == 0 or d >= z - DEPTH_SLACK_M


def spread(frames: list[int], k: int) -> list[int]:
    if len(frames) <= k:
        return frames
    return [frames[i] for i in np.linspace(0, len(frames) - 1, k).round().astype(int)]


def build_cases(ep: Path, frames: list[int], max_frames: int) -> list[dict]:
    K = yaml.safe_load((ep / "camera.yaml").read_text())
    states = load_states(ep)
    events = json.loads((ep / "events.json").read_text())["events"]
    ids = {o for e in events if e["type"] in ("move", "remove") for o in e["objects"]}
    px = pixel_counts(ep, frames, ids)

    def visible(f: int, oid: int) -> bool:
        return px[f].get(oid, 0) >= MIN_PIXELS

    cases = []
    for e in events:
        if e["type"] not in ("move", "remove"):
            continue
        k_after = next(s["state"] for s in states if s["start_frame"] == e["frame"])
        before, after = state_nodes(ep, k_after - 1), state_nodes(ep, k_after)
        for oid in e["objects"]:
            if not any(visible(f, oid) for f in frames if f < e["frame"]):
                continue   # never seen at the old place: nothing to remember
            after_frames = [f for f in frames if f > e["frame"]]
            old = np.asarray(before[oid]["centroid"], dtype=float)
            from_frames = [f for f in after_frames if sees_place(ep, f, old, K)
                           and not visible(f, oid)]
            to_frames = []
            if e["type"] == "move":
                to_frames = [f for f in after_frames if visible(f, oid)]
            cases.append({
                "object": oid, "class": gt_name(before[oid]["class"]), "type": e["type"],
                "event_frame": e["frame"], "description": e["description"],
                "old_centroid": old.round(3).tolist(),
                "new_centroid": (np.asarray(after[oid]["centroid"]).round(3).tolist() if oid in after else None),
                "from_frames": spread(from_frames, max_frames), "to_frames": spread(to_frames, max_frames),
            })
    return cases


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", required=True)
    ap.add_argument("--stride", type=int, default=2, help="every n-th episode frame is a candidate view")
    ap.add_argument("--scene_graph", required=True, help="memory scene graph .pkl (alternative classes)")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--max_frames", type=int, default=10)
    ap.add_argument("--min_prob", type=float, default=0.5)
    ap.add_argument("--min_frames", type=int, default=2)
    ap.add_argument("--out", required=True, help="results .json (a .md table is written next to it)")
    args = ap.parse_args()

    ep = Path(args.episode)
    n = len(list((ep / "rgb").glob("*.png")))
    cases = build_cases(ep, list(range(0, n, args.stride)), args.max_frames)
    logger.info(f"{len(cases)} cases")

    cfg = yaml.safe_load((REPO_ROOT / args.config if not Path(args.config).is_absolute()
                          else Path(args.config)).read_text())
    from object_fusion._dovsg_import import ensure_dovsg_importable
    ensure_dovsg_importable(cfg["external"]["scene_graph_generation_root"])
    from scripts.verify_target import frame_target_probs, load_graph, load_models

    node_class, _, _, space, _ = load_graph(args.scene_graph)
    graph_classes = set(node_class.values())
    sp = search_params(space)
    models = load_models(cfg, space)
    if models is None:
        return 1

    def check(frames: list[int], class_text) -> dict:
        per_frame = []
        for f in frames:
            rgb = cv2.cvtColor(cv2.imread(str(ep / "rgb" / f"{f:06d}.png")), cv2.COLOR_BGR2RGB)
            per_frame.append(frame_target_probs(rgb, [class_text], *models, logit_scale=sp["logit_scale"])[0])
        return {"n_frames": len(frames),
                "found": target_found(per_frame, args.min_prob, args.min_frames) if frames else None,
                "best_prob": [round(float(p.max()), 3) if len(p) else 0.0 for p in per_frame]}

    for c in cases:
        classes = [c["class"]] + sorted(graph_classes - {c["class"]})
        class_text = models[1].embed_text(classes)
        c["at_from"] = check(c["from_frames"], class_text)
        c["at_to"] = check(c["to_frames"], class_text)
        logger.info(f"{c['class']}_{c['object']} ({c['type']}): from found={c['at_from']['found']} "
                    f"to found={c['at_to']['found']}")

    tested_from = [c for c in cases if c["at_from"]["found"] is not None]
    tested_to = [c for c in cases if c["at_to"]["found"] is not None]
    summary = {
        "episode": ep.name, "min_prob": args.min_prob, "min_frames": args.min_frames,
        "cases": len(cases),
        "old_place_correct_absent": sum(not c["at_from"]["found"] for c in tested_from), "old_place_tested": len(tested_from),
        "new_place_found": sum(bool(c["at_to"]["found"]) for c in tested_to), "new_place_tested": len(tested_to),
    }
    out = Path(args.out)
    out.write_text(json.dumps({"summary": summary, "cases": cases}, indent=1))

    def cell(r):
        return "-" if r["found"] is None else f"{'found' if r['found'] else 'not found'} ({r['n_frames']} fr)"
    lines = [f"# Object search check: {ep.name}", "",
             f"Old place correctly absent: {summary['old_place_correct_absent']}/{summary['old_place_tested']}; "
             f"new place found: {summary['new_place_found']}/{summary['new_place_tested']} "
             f"(min_prob {args.min_prob}, min_frames {args.min_frames})", "",
             "| object | change | at old place (want: not found) | at new place (want: found) |",
             "|---|---|---|---|"]
    for c in cases:
        lines.append(f"| {c['class']}_{c['object']} | {c['description']} | {cell(c['at_from'])} | {cell(c['at_to'])} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
