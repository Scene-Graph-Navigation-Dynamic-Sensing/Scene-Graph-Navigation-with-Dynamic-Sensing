"""Convert part of an Infinigen dynamic episode into a data/raw dataset folder.

The episodes (datasets/infinigen_rooms/tools/dynamic, rendered to
/mnt/ravindu/rvk_HDD/Ravindu/dynamic_scenes/ROOM_epNNN/) walk a camera around
a room twice while objects are moved, taken away or carried with their
support. Every frame has a path-traced RGB image, planar z-depth in metres,
a camera-to-world pose in OpenCV axes and a ground-truth instance mask, and
every change has a scene graph before and after it.

For the between-visit update (memory, then a new visit) two slices are
written: the memory visit (by default the first pass) and the new visit (by
default the frames after the last change, so the room no longer changes while
it is filmed). Each slice becomes the layout data/raw/README.md describes:

    <out>/rgb/{i:06d}.jpg      every --stride'th frame of the slice, renumbered from 0
    <out>/depth/{i:06d}.png    uint16 millimetres (camera.yaml depth_scale: 1000)
    <out>/poses/{i:06d}.txt    4x4 camera-to-world, OpenCV axes
    <out>/camera.yaml
    <out>/source.json          episode, source frames, and the ground-truth state each frame belongs to

The pipeline then runs with the dataset's own depth and poses:

    python scripts/run_static_scene_graph.py --config <cfg> --source <out> \\
        --depth_backend reference --pose_backend reference --scene_name <name>

Usage:
    python scripts/prepare_infinigen_episode.py --episode <E> --slice memory --out <dir>
    python scripts/prepare_infinigen_episode.py --episode <E> --slice new --out <dir>
    python scripts/prepare_infinigen_episode.py --episode <E> --frames 0:450 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger("prepare_infinigen")


def episode_slices(ep: Path) -> dict:
    """Frame ranges [start, end): memory = the first pass, new = after the last change."""
    path = json.loads((ep / "camera_path.json").read_text())
    passes = [f.get("pass", 0) for f in path["frames"]]
    first_pass_end = next((i for i, p in enumerate(passes) if p != passes[0]), len(passes))
    events = json.loads((ep / "events.json").read_text())["events"]
    moves = [e["frame"] for e in events if e["type"] != "light"]
    return {"memory": (0, first_pass_end), "new": ((max(moves) + 1) if moves else first_pass_end, len(passes))}


def state_of(ep: Path) -> list[int]:
    """The ground-truth scene-graph state of every frame (scene_graphs/timeline.json)."""
    t = json.loads((ep / "scene_graphs" / "timeline.json").read_text())
    out = [0] * t["frames"]
    for s in t["states"]:
        for f in range(s["start_frame"], s["end_frame"]):
            out[f] = s["state"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", type=Path, required=True)
    ap.add_argument("--slice", choices=["memory", "new"], help="the memory visit or the new visit")
    ap.add_argument("--frames", help="start:end instead of --slice")
    ap.add_argument("--stride", type=int, default=2, help="keep every n-th frame (episodes are 15 fps)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    ep = args.episode
    if args.frames:
        start, end = (int(v) for v in args.frames.split(":"))
    elif args.slice:
        start, end = episode_slices(ep)[args.slice]
    else:
        ap.error("give --slice or --frames")
    states = state_of(ep)
    cam = {}
    for line in (ep / "camera.yaml").read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            cam[k.strip()] = v.strip()

    for d in ("rgb", "depth", "poses"):
        (args.out / d).mkdir(parents=True, exist_ok=True)
    kept = []
    for i, f in enumerate(range(start, end, args.stride)):
        rgb = cv2.imread(str(ep / "rgb" / f"{f:06d}.png"), cv2.IMREAD_COLOR)
        depth = np.load(ep / "depth" / f"{f:06d}.npy").astype(np.float64)
        if rgb is None:
            raise FileNotFoundError(ep / "rgb" / f"{f:06d}.png")
        mm = np.clip(np.nan_to_num(depth, nan=0.0, posinf=0.0) * 1000.0, 0, 65535).astype(np.uint16)
        cv2.imwrite(str(args.out / "rgb" / f"{i:06d}.jpg"), rgb, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(args.out / "depth" / f"{i:06d}.png"), mm)
        pose = np.loadtxt(ep / "poses" / f"{f:06d}.txt").reshape(4, 4)
        np.savetxt(args.out / "poses" / f"{i:06d}.txt", pose)
        kept.append(f)
    (args.out / "camera.yaml").write_text(
        f"# Infinigen episode {ep.name}, frames {start}:{end} stride {args.stride}\n"
        + "".join(f"{k}: {cam[k]}\n" for k in ("fx", "fy", "cx", "cy", "width", "height")) + "depth_scale: 1000\n")
    (args.out / "source.json").write_text(json.dumps(
        {"episode": str(ep), "slice": args.slice, "frames": kept, "states": sorted({states[f] for f in kept}),
         "state_per_frame": [states[f] for f in kept]}, indent=1))
    logger.info(f"{len(kept)} frames ({start}:{end}, stride {args.stride}) of {ep.name} -> {args.out}; "
                f"ground-truth states {sorted({states[f] for f in kept})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
