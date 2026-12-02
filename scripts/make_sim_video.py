#!/usr/bin/env python3
"""Side-by-side video of a simulated run: the Go2's onboard camera on the left,
and on the right a top-down map with the A* plan and the robot's live position
and trail.

Input is a recording made by sim_camera_recorder.py during the run, plus the
plan and alignment sim_go_to.sh used. Playback runs at sim real time (frame
rate = frames / sim seconds, clamped to 5-30 fps); --speed changes that.

    python scripts/make_sim_video.py --recording <dir> --plan <plan.json> \\
        --alignment <scene>_map_to_sim.json --scene_graph <scene>.pkl \\
        --title "go to the stool" --out results/sim_runs/<run>/run.mp4
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from navigation.sim_alignment import apply  # noqa: E402
from plot_sim_run import plan_occupancy  # noqa: E402

CAM_H = 540                 # camera panel height; the map panel is square at this height
TRAIL = (40, 40, 220)       # BGR
PLAN = (200, 120, 30)


def render_map_background(grid, origin, res, plan, size, goal_label=""):
    """Map panel as a BGR image plus a function map (x, y) -> pixel (u, v)."""
    ox, oy = origin
    wps = np.asarray([w[:2] for w in plan["waypoints"]])
    goal = np.asarray(plan["goal_xyz"][:2])
    dpi = 100
    fig = plt.figure(figsize=(size / dpi, size / dpi), dpi=dpi)
    ax = fig.add_axes([0.11, 0.08, 0.86, 0.84])
    extent = (ox - res / 2, ox + (grid.shape[1] - 0.5) * res, oy - res / 2, oy + (grid.shape[0] - 0.5) * res)
    ax.imshow(grid, origin="lower", extent=extent, cmap="Greys", vmin=0, vmax=1.6, interpolation="nearest")
    ax.plot(wps[:, 0], wps[:, 1], "o--", c="tab:blue", ms=4, lw=1.2, label="A* plan")
    ax.plot(*goal, "*", c="gold", mec="k", ms=16, label=goal_label or plan.get("receptacle_id") or "goal")
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7)
    ax.set_xlabel("x (m)", fontsize=8)
    ax.set_ylabel("y (m)", fontsize=8)
    ax.set_title("top-down map (grey = obstacle + robot margin)", fontsize=8)
    ax.legend(loc="upper right", fontsize=7)
    fig.canvas.draw()
    img = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy(), cv2.COLOR_RGB2BGR)
    to_disp = ax.transData
    h = img.shape[0]

    def to_px(xy):
        d = to_disp.transform(np.atleast_2d(xy))
        return np.stack([d[:, 0], h - d[:, 1]], 1).round().astype(int)

    plt.close(fig)
    return img, to_px


def put_text(img, text, org, scale=0.6, color=(255, 255, 255)):
    """Text on a translucent dark box, readable on any background."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    x0, y0, x1, y1 = max(x - 6, 0), max(y - h - 6, 0), min(x + w + 6, img.shape[1]), min(y + base + 4, img.shape[0])
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.45).astype(np.uint8)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recording", required=True, help="sim_camera_recorder.py output dir")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--alignment", required=True, help="<scene>_map_to_sim.json")
    ap.add_argument("--scene_graph", required=True)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/pipeline.yaml"))
    ap.add_argument("--title", default="")
    ap.add_argument("--goal_label", default="", help="legend name of the goal (default: the plan's receptacle_id)")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed relative to sim time")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rec = Path(args.recording)
    with open(rec / "frames.csv") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print(f"no frames in {rec}")
        return 1
    stamps = np.array([float(r["stamp"]) for r in rows])
    sim_xy = np.array([[float(r["x"]), float(r["y"]), 0.0] for r in rows])
    sim_to_map = np.asarray(json.loads(Path(args.alignment).read_text())["transform"], dtype=float)
    xy = apply(sim_to_map, sim_xy)[:, :2]
    yaw_offset = np.arctan2(sim_to_map[1, 0], sim_to_map[0, 0])
    yaws = np.array([float(r["yaw"]) for r in rows]) + yaw_offset

    plan = json.loads(Path(args.plan).read_text())
    grid, origin, res = plan_occupancy(args.scene_graph, plan, args.config)
    bg, to_px = render_map_background(grid, origin, res, plan, CAM_H, args.goal_label)
    px = to_px(xy)

    duration = max(stamps[-1] - stamps[0], 1e-3)
    fps = float(np.clip(len(rows) / duration * args.speed, 5, 30))
    cam_w = int(round(CAM_H * 16 / 9))
    W, H = cam_w + bg.shape[1], CAM_H
    W += W % 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = out.with_suffix(".raw.mp4")
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    canvas = None
    for i, r in enumerate(rows):
        cam = cv2.imread(str(rec / "frames" / f"{int(r['frame']):06d}.jpg"))
        if cam is None:
            continue
        cam = cv2.resize(cam, (cam_w, CAM_H), interpolation=cv2.INTER_AREA)
        put_text(cam, f'"{args.title}"' if args.title else "Go2 onboard camera", (16, 32), 0.8)
        put_text(cam, f"sim t = {stamps[i] - stamps[0]:5.1f} s   Go2 onboard camera (ZED 2i)", (16, CAM_H - 18), 0.55)

        m = bg.copy()
        if i > 0:
            cv2.polylines(m, [px[: i + 1].reshape(-1, 1, 2)], False, TRAIL, 2, cv2.LINE_AA)
        u, v = px[i]
        tip = (int(u + 18 * np.cos(yaws[i])), int(v - 18 * np.sin(yaws[i])))
        cv2.circle(m, (int(u), int(v)), 7, TRAIL, -1, cv2.LINE_AA)
        cv2.arrowedLine(m, (int(u), int(v)), tip, (0, 0, 0), 2, cv2.LINE_AA, tipLength=0.4)
        dist = float(np.linalg.norm(xy[i] - np.asarray(plan["goal_xyz"][:2])))
        put_text(m, f"to goal: {dist:4.2f} m", (int(m.shape[1] * 0.13), m.shape[0] - 52), 0.5)

        canvas = np.zeros((H, W, 3), np.uint8)
        canvas[:, :cam_w] = cam
        canvas[:, cam_w:cam_w + m.shape[1]] = m
        vw.write(canvas)
    for _ in range(int(fps * 2)):            # hold the last frame for 2 s
        vw.write(canvas)
    vw.release()

    if shutil.which("ffmpeg"):               # h264 plays everywhere; mp4v does not
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(out)], check=True)
        raw.unlink()
    else:
        raw.rename(out)
    print(f"video: {out}  ({len(rows)} frames, {duration:.1f} sim s, {fps:.1f} fps, {W}x{H})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
