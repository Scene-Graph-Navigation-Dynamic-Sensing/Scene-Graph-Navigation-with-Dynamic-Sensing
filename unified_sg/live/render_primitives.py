"""Superquadric vs up-to-4-boxes shapes on a video, with fit timing.

For each tracked object of the chosen classes, a bounded buffer of its surface points (cleaned view points, thinned to
1 cm, at most 3000) grows as it is seen; the shapes are refitted when the buffer has grown by 15 % (superquadric warm-
started from its last fit). Video panels: [superquadric on the frame | superquadric 3D | boxes on the frame | boxes 3D];
gallery: every object's fused points next to its final superquadric and boxes; timing.json.

python -m unified_sg.live.render_primitives --video test2@yoloe_sam2 --tag primitives
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from unified_sg import primitives as pr
from unified_sg import vertex_model as vm
from unified_sg.live.render_shapes import MIN_HITS, draw_objects, group_of, look_at, project
from unified_sg.live.run_video import colour

REFIT_GROWTH = 0.15
PARTS = False


def points_panel(P, c, r, size=220):
    tiles = []
    for k in range(3):
        a = k * 2 * np.pi / 3 + 0.4
        w2c = look_at(c + r * np.array([np.cos(a), np.sin(a), 0.55]), c)
        K = np.array([[size, 0, size / 2], [0, size, size / 2], [0, 0, 1.0]])
        uv, z = project(P, w2c, K)
        img = np.zeros((size, size, 3), np.uint8)
        zz = (z - z.min()) / max(np.ptp(z), 1e-6)
        for i in np.argsort(-z):
            if z[i] > 0.05:
                cv2.circle(img, (int(uv[i, 0]), int(uv[i, 1])), 1, (int(255 * (1 - zz[i])), int(180 * (1 - zz[i]) + 60), 255), -1)
        tiles.append(img)
    return np.hstack(tiles)


def shape_panel(V, F, col, c, r, size=220):
    tiles = []
    for k in range(3):
        a = k * 2 * np.pi / 3 + 0.4
        w2c = look_at(c + r * np.array([np.cos(a), np.sin(a), 0.55]), c)
        K = np.array([[size, 0, size / 2], [0, size, size / 2], [0, 0, 1.0]])
        tiles.append(draw_objects(np.zeros((size, size, 3), np.uint8), [(0, V, F, col, "", True)], w2c, K,
                                  np.array([0.3, -0.5, -0.8]) / np.linalg.norm([0.3, -0.5, -0.8]), labels=False))
    return np.hstack(tiles)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="test2@yoloe_sam2")
    ap.add_argument("--tag", default="primitives")
    ap.add_argument("--scale", type=float, default=0.75)
    ap.add_argument("--parts", action="store_true", help="surface parts: superquadric and box per part")
    a = ap.parse_args()
    global PARTS
    PARTS = a.parts
    from unified_sg.data.sources import open_episode
    from unified_sg.tracker import PRESENCE, EpisodeCache, run
    from unified_sg.train_track import cache_path
    ep = EpisodeCache(cache_path("outputs/unified_sg/cache", f"video:{a.video}", "dinov3-vits16plus_672"))
    epv = open_episode(f"video:{a.video}")
    pred, mem, _ = run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=PRESENCE, same_place=True)
    groups = {}
    for t in set(pred.tolist()):
        rows = np.nonzero(pred == t)[0]
        g = Counter(group_of(str(ep.cls[r])) for r in rows).most_common(1)[0][0]
        if g is not None and len(rows) >= MIN_HITS:
            groups[t] = g
    rng = np.random.default_rng(0)
    buf, nfit, sq, bx = {}, {}, {}, {}
    T = {"superquadric": [], "boxes": [], "buffer": []}
    nbox = {}
    W, H = int(epv.W * a.scale), int(epv.H * a.scale)
    K = epv.K.copy(); K[:2] *= a.scale
    n = len(ep.frames)
    states = []                                    # per frame: {tid: (sq params, boxes, now)}
    import time
    for fi in range(n):
        now = set()
        for r in ep.rows[fi]:
            t = int(pred[r])
            if t not in groups:
                continue
            now.add(t)
            t0 = time.perf_counter()
            P = ep.keys["dense"][r]
            P = P[vm.dense_points(P)]
            buf[t] = pr.thin(np.concatenate([buf[t], P]) if t in buf else P, rng=rng)
            T["buffer"].append(time.perf_counter() - t0)
        for t in now:
            if len(buf[t]) < 80 or (t in nfit and len(buf[t]) < (1 + REFIT_GROWTH) * nfit[t]):
                continue
            nfit[t] = len(buf[t])
            if PARTS:                                  # surface parts: superquadric per part (sq) and box per part (bx)
                b, ps, _, dt = pr.fit_parts(buf[t], rng=rng)
                sq[t] = ps; bx[t] = b; T["superquadric"].append(dt); T["boxes"].append(0.0); nbox[t] = len(b)
            else:
                p, dt = pr.fit_superquadric(buf[t], init=sq.get(t), rng=rng)
                sq[t] = p; T["superquadric"].append(dt)
                b, dt = pr.fit_boxes(buf[t], rng=rng)
                bx[t] = b; T["boxes"].append(dt); nbox[t] = len(b)
        states.append({t: ((list(sq[t]) if PARTS else sq[t].copy()), list(bx[t]), t in now) for t in sq})
    # ---- video
    last = states[-1]
    pts = np.concatenate([buf[t] for t in last]) if last else ep.poses[:, :3, 3]
    c = np.median(pts, 0); span = max(np.percentile(np.linalg.norm(pts - c, axis=1), 50) * 1.6, 0.5)
    Kv = np.array([[W * 1.6, 0, W / 2], [0, W * 1.6, H / 2], [0, 0, 1]])
    out_dir = Path(f"outputs/unified_sg/video/{a.video.split('@')[0]}/{a.tag}"); out_dir.mkdir(parents=True, exist_ok=True)
    fps = epv.meta["fps"] / epv.meta.get("frame_step", 1)
    vw = cv2.VideoWriter(str(out_dir / "primitives.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (4 * W, H + 30))
    light_v = np.array([0.3, -0.5, -0.8]); light_v /= np.linalg.norm(light_v)
    for fi in range(n):
        rgb = cv2.resize(cv2.cvtColor(epv.rgb(int(ep.frames[fi])), cv2.COLOR_RGB2BGR), (W, H))
        w2c = np.linalg.inv(ep.poses[fi])
        ang = 2 * np.pi * fi / max(n, 1) * 0.75
        w2c_v = look_at(c + span * np.array([np.cos(ang), np.sin(ang), 0.6]), c)
        tiles = []
        for name in ("superquadric", "boxes"):
            objs_now, objs_all = [], []
            for t, (p, b, isnow) in states[fi].items():
                V, F = (pr.parts_mesh(p) if PARTS else pr.sq_mesh(p)) if name == "superquadric" else pr.boxes_mesh(b)
                o = (t, V, F, colour(t), f"{groups[t]} {len(V)}", isnow)
                objs_all.append(o)
                if isnow:
                    objs_now.append(o)
            ov = draw_objects((rgb * 0.75).astype(np.uint8), objs_now, w2c, K, np.array([0, 0, -1.0]), alpha=0.6, glow=False)
            view = draw_objects(np.zeros((H, W, 3), np.uint8), objs_all, w2c_v, Kv, light_v)
            for img, txt in [(ov, name if name == "boxes" else "superquadric (tapered)"),
                             (view, f"3D: {len(objs_all)} objects")]:
                cv2.rectangle(img, (0, 0), (W, 20), (0, 0, 0), -1)
                cv2.putText(img, txt, (5, 14), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            tiles += [ov, view]
        bar = np.zeros((30, 4 * W, 3), np.uint8)
        cv2.putText(bar, f"frame {fi}/{n}   " + ("surface parts (<= 4): left pair superquadric per part, right pair box per part, 8 vertices per part" if PARTS else "left pair: one tapered superquadric (32 vertices)   right pair: up to 4 boxes (8 corners each)"),
                    (8, 20), 0, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
        vw.write(np.vstack([bar, np.hstack(tiles)]))
    vw.release()
    # ---- gallery
    rows = []
    for t in sorted(last):
        P = buf[t]; cc = np.median(P, 0); r = max(np.percentile(np.linalg.norm(P - cc, axis=1), 95) * 2.6, 0.15)
        Vs, Fs = pr.parts_mesh(sq[t]) if PARTS else pr.sq_mesh(sq[t]); Vb, Fb = pr.boxes_mesh(bx[t])
        row = np.hstack([points_panel(P, cc, r), np.full((220, 6, 3), 70, np.uint8), shape_panel(Vs, Fs, colour(t), cc, r),
                         np.full((220, 6, 3), 70, np.uint8), shape_panel(Vb, Fb, colour(t), cc, r)])
        cv2.putText(row, f"#{t} {groups[t]}: fused points ({len(P)})", (6, 16), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        txt = f"superquadric per part ({len(sq[t])} parts)" if PARTS else "superquadric e1 {:.2f} e2 {:.2f} taper {:.2f},{:.2f}".format(*sq[t][3:7])
        cv2.putText(row, txt, (666 + 6, 16), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(row, f"{len(bx[t])} box(es), {8 * len(bx[t])} vertices", (2 * 666 + 12, 16), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(row); rows.append(np.full((4, row.shape[1], 3), 50, np.uint8))
    cv2.imwrite(str(out_dir / "gallery.jpg"), np.vstack(rows))
    ms = lambda v: dict(fits=len(v), mean_ms=round(1e3 * float(np.mean(v)), 2), median_ms=round(1e3 * float(np.median(v)), 2),
                        p95_ms=round(1e3 * float(np.percentile(v, 95)), 2), max_ms=round(1e3 * float(np.max(v)), 2)) if v else {}
    timing = {k: ms(v) for k, v in T.items()}
    timing["objects"] = dict(Counter(groups[t] for t in last))
    timing["boxes_per_object"] = dict(Counter(nbox.values()))
    timing["frames"] = n
    timing["fits_per_frame"] = round((len(T["superquadric"])) / n, 2)
    json.dump(timing, open(out_dir / "timing.json", "w"), indent=1)
    print(json.dumps(timing, indent=1), flush=True)


if __name__ == "__main__":
    main()
