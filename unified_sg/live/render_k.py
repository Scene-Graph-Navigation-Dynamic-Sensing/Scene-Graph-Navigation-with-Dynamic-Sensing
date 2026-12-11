"""How the vertex model's shape changes with the vertex count: K = 32 / 64 / 128, rendered as lit surfaces.

gallery.jpg : per object, its fused points, then its surface at K=32, 64, 128 (three directions each)
k_video.mp4 : (videos only) per frame: the camera frame, then one 3D panel per K showing the chosen objects' surfaces as
              they form (slowly orbiting), so the K's can be compared side by side over time
mode gt: ground-truth assignment (shape only, no tracking errors); rule: the rule tracker.

python -m unified_sg.live.render_k --episode video:test2@yoloe_sam2 --mode rule --classes chair,laptop,bottle,monitor,bag,book
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from unified_sg import primitives as pr
from unified_sg import vertex_model as vm
from unified_sg.live.render_primitives import points_panel
from unified_sg.live.render_shapes import draw_objects, group_of, look_at, surface
from unified_sg.live.run_video import colour

KS = (32, 64, 128)
LIGHT = np.array([0.3, -0.5, -0.8]) / np.linalg.norm([0.3, -0.5, -0.8])


def surf_panel(V, sp, col, c, r, size=220):
    F = surface(V, sp)
    tiles = []
    for k in range(3):
        a = k * 2 * np.pi / 3 + 0.4
        w2c = look_at(c + r * np.array([np.cos(a), np.sin(a), 0.55]), c)
        K = np.array([[size, 0, size / 2], [0, size, size / 2], [0, 0, 1.0]])
        tiles.append(draw_objects(np.zeros((size, size, 3), np.uint8), [(0, V, F, col, "", True)], w2c, K, LIGHT,
                                  labels=False))
    return np.hstack(tiles)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--mode", default="rule", choices=["gt", "rule"])
    ap.add_argument("--classes", default="chair,laptop,bottle,monitor,bag,book")
    ap.add_argument("--out", required=True)
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args()
    from unified_sg.tracker import PRESENCE, EpisodeCache, run
    from unified_sg.train_track import cache_path
    ep = EpisodeCache(cache_path("outputs/unified_sg/cache", a.episode, "dinov3-vits16plus_672"))
    classes = a.classes.split(",")
    runs = {}
    for K in KS:
        snaps = [] if a.video else None
        if a.mode == "gt":
            pred, mem, _ = run(ep, "gt", n_vert=K, snapshots=snaps)
        else:
            pred, mem, _ = run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=PRESENCE, same_place=True,
                               n_vert=K, snapshots=snaps)
        runs[K] = (pred, {n.tid: n for n in mem.nodes}, snaps)
    # objects: one per class (most observed), as detection rows
    pred32 = runs[32][0]
    picks = []
    for cl in classes:
        if a.mode == "gt":
            cands = [int(o) for o in set(ep.obj[ep.cls == cl].tolist())]
            if cands:
                o = max(cands, key=lambda o: (ep.obj == o).sum()); picks.append((cl, np.nonzero(ep.obj == o)[0]))
        else:
            cands = [t for t in set(pred32.tolist())
                     if Counter(group_of(str(ep.cls[r])) for r in np.nonzero(pred32 == t)[0]).most_common(1)[0][0] == cl]
            if cands:
                t = max(cands, key=lambda t: (pred32 == t).sum()); picks.append((cl, np.nonzero(pred32 == t)[0]))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    for i, (cl, rs) in enumerate(picks):
        buf = np.zeros((0, 3))
        for r in rs:
            P = ep.keys["dense"][r]; buf = pr.thin(np.concatenate([buf, P[vm.dense_points(P)]]), rng=rng)
        c = np.median(buf, 0); rr = max(np.percentile(np.linalg.norm(buf - c, axis=1), 95) * 2.6, 0.15)
        tiles = [points_panel(buf, c, rr)]; labs = [f"{cl}: fused points"]
        for K in KS:
            p, nodes, _ = runs[K]
            t = int(np.bincount(p[rs]).argmax())
            n = nodes.get(t)
            tiles.append(surf_panel(n.V, n.sp, colour(i * 7 + 3), c, rr) if n is not None else np.zeros((220, 660, 3), np.uint8))
            labs.append(f"K = {K}" + ("" if n is not None else " (node gone)"))
        row = []
        for tile, lab in zip(tiles, labs):
            cv2.putText(tile, lab, (6, 18), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            row += [tile, np.full((220, 6, 3), 70, np.uint8)]
        rows += [np.hstack(row), np.full((4, sum(x.shape[1] for x in row), 3), 50, np.uint8)]
    cv2.imwrite(str(out / "gallery.jpg"), np.vstack(rows))
    print("gallery", out / "gallery.jpg", flush=True)
    if not a.video:
        return
    from unified_sg.data.sources import open_episode
    epv = open_episode(a.episode)
    W, H = int(epv.W * 0.75), int(epv.H * 0.75)
    # tracks per K that hold the picked objects' detections
    tracks = {K: [(i, int(np.bincount(runs[K][0][rs]).argmax())) for i, (cl, rs) in enumerate(picks)] for K in KS}
    last = runs[128][2][-1]
    pts = np.concatenate([last[t][0] for _, t in tracks[128] if t in last])
    c = np.median(pts, 0); span = max(np.percentile(np.linalg.norm(pts - c, axis=1), 60) * 1.5, 0.5)
    Kv = np.array([[W * 1.6, 0, W / 2], [0, W * 1.6, H / 2], [0, 0, 1]])
    fps = epv.meta["fps"] / epv.meta.get("frame_step", 1)
    vw = cv2.VideoWriter(str(out / "k_video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (4 * W, H + 30))
    n = len(ep.frames)
    for fi in range(n):
        frame = cv2.resize(cv2.cvtColor(epv.rgb(int(ep.frames[fi])), cv2.COLOR_RGB2BGR), (W, H))
        ang = 2 * np.pi * fi / n * 0.75
        w2c = look_at(c + span * np.array([np.cos(ang), np.sin(ang), 0.6]), c)
        tiles = [frame]
        for K in KS:
            snap = runs[K][2][fi]
            objs = []
            for i, t in tracks[K]:
                if t in snap and snap[t][1] != 2:
                    V = snap[t][0]
                    objs.append((t, V, surface(V, vm.spacing(V)), colour(i * 7 + 3), f"{picks[i][0]}", snap[t][2]))
            img = draw_objects(np.zeros((H, W, 3), np.uint8), objs, w2c, Kv, LIGHT)
            cv2.rectangle(img, (0, 0), (W, 22), (40, 40, 40), -1)
            cv2.putText(img, f"K = {K} vertices per object", (6, 16), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(img)
        bar = np.zeros((30, 4 * W, 3), np.uint8)
        cv2.putText(bar, f"frame {fi}/{n}   the same objects with 32, 64 and 128 vertices", (8, 20), 0, 0.5,
                    (220, 220, 220), 1, cv2.LINE_AA)
        vw.write(np.vstack([bar, np.hstack(tiles)]))
    vw.release()
    print("video", out / "k_video.mp4", flush=True)


if __name__ == "__main__":
    main()
