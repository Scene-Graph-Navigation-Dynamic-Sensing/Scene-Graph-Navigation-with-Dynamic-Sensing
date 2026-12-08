"""Superquadric and box fits on ground-truth data (perfect depth and poses, ground-truth object ids, no tracker):
is the shape fitting or the phone input the limit? One object per chosen class (the most observed), its points from all
its detections (cleaned, thinned to a 3000-point buffer), fitted once at the end. Gallery + timing.
python -m unified_sg.checks.primitives_gt house_s7003_ep000 out.jpg laptop,monitor,chair,sofa,bottle,cup,books,lamp
"""
import json
import sys

import cv2
import numpy as np

from unified_sg import primitives as pr
from unified_sg import vertex_model as vm
from unified_sg.live.render_primitives import points_panel, shape_panel
from unified_sg.live.run_video import colour
from unified_sg.tracker import EpisodeCache
from unified_sg.train_track import cache_path

name, out, classes = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
ep = EpisodeCache(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))
rng = np.random.default_rng(0)
rows, timing = [], {}


def seg_panel(P, lab, pal, c, r, size=220):
    from unified_sg.live.render_shapes import look_at, project
    tiles = []
    for k in range(3):
        a = k * 2 * np.pi / 3 + 0.4
        w2c = look_at(c + r * np.array([np.cos(a), np.sin(a), 0.55]), c)
        K = np.array([[size, 0, size / 2], [0, size, size / 2], [0, 0, 1.0]])
        uv, z = project(P, w2c, K)
        img = np.zeros((size, size, 3), np.uint8)
        for i in np.argsort(-z):
            if z[i] > 0.05:
                cv2.circle(img, (int(uv[i, 0]), int(uv[i, 1])), 1, tuple(int(v) for v in pal[lab[i] % len(pal)]), -1)
        tiles.append(img)
    return np.hstack(tiles)
for cl in classes:
    objs = [o for o in set(ep.obj[ep.cls == cl].tolist())]
    if not objs:
        print("no", cl); continue
    o = max(objs, key=lambda o: (ep.obj == o).sum())
    rs = np.nonzero(ep.obj == o)[0]
    buf = np.zeros((0, 3), np.float32)
    for r in rs:
        P = ep.keys["dense"][r]
        buf = pr.thin(np.concatenate([buf, P[vm.dense_points(P)]]), rng=rng)
    p, t_sq = pr.fit_superquadric(buf, rng=rng)
    b, t_bx = pr.fit_boxes(buf, rng=rng)
    pb, psq, plab, t_parts = pr.fit_parts(buf, rng=rng)
    timing[cl] = dict(detections=len(rs), points=len(buf), superquadric_ms=round(1e3 * t_sq, 1), boxes_ms=round(1e3 * t_bx, 1),
                      n_boxes=len(b), parts=len(pb), parts_ms=round(1e3 * t_parts, 1))
    Vs, Fs = pr.sq_mesh(p); Vb, Fb = pr.boxes_mesh(b)
    Vpb, Fpb = pr.boxes_mesh(pb); Vps, Fps = pr.parts_mesh(psq)
    pal = np.array([(80, 80, 255), (80, 255, 80), (255, 160, 60), (255, 80, 255)])
    cc = np.median(buf, 0); r = max(np.percentile(np.linalg.norm(buf - cc, axis=1), 95) * 2.6, 0.15)
    row = np.hstack([points_panel(buf, cc, r), np.full((220, 6, 3), 70, np.uint8), shape_panel(Vs, Fs, colour(int(o)), cc, r),
                     np.full((220, 6, 3), 70, np.uint8), shape_panel(Vb, Fb, colour(int(o)), cc, r),
                     np.full((220, 6, 3), 70, np.uint8), seg_panel(buf, plab, pal, cc, r),
                     np.full((220, 6, 3), 70, np.uint8), shape_panel(Vpb, Fpb, colour(int(o)), cc, r),
                     np.full((220, 6, 3), 70, np.uint8), shape_panel(Vps, Fps, colour(int(o)), cc, r)])
    cv2.putText(row, f"{cl} (id {o}): {len(rs)} views, {len(buf)} points", (6, 16), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(row, f"superquadric e1 {p[3]:.2f} e2 {p[4]:.2f} taper {p[5]:.2f},{p[6]:.2f}", (672, 16), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(row, f"{len(b)} box(es), {8 * len(b)} vertices", (1344, 16), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(row, f"surface parts: {len(pb)}", (2016, 16), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(row, f"box per part ({8 * len(pb)} vertices)", (2688, 16), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(row, f"superquadric per part ({8 * len(psq)} vertices)", (3360, 16), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    rows += [row, np.full((4, row.shape[1], 3), 50, np.uint8)]
cv2.imwrite(out, np.vstack(rows))
print(json.dumps(timing, indent=1))
