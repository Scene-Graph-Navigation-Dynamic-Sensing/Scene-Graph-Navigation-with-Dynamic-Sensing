"""Where does an object's shape get lost? For chosen tracks: (a) one frame's lifted points (eroded mask, and the cache's
256 "dense" points of the full mask), (b) all its frames' points fused in the world frame, (c) the final vertex model.
Each rendered from three directions (point colour = depth along the view) into one image per track."""
import sys
from collections import Counter

import cv2
import numpy as np

from unified_sg.data.sources import open_episode
from unified_sg.geometry import backproject
from unified_sg.live.render_shapes import group_of, look_at, project
from unified_sg.tracker import PRESENCE, EpisodeCache, run
from unified_sg.train_track import cache_path

name, out, want = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
ep = EpisodeCache(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))
src = open_episode(name)
pred, mem, _ = run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=PRESENCE, same_place=True, n_vert=32)
nodes = {n.tid: n for n in mem.nodes}
pred2, mem2, _ = run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=PRESENCE, same_place=True, n_vert=32, shape_v2=True)
nodes2 = {n.tid: n for n in mem2.nodes}


def panel(P, c, r, title, size=260, col=None):
    tiles = []
    for k in range(3):
        a = k * 2 * np.pi / 3 + 0.4
        w2c = look_at(c + r * np.array([np.cos(a), np.sin(a), 0.5]), c)
        K = np.array([[size * 1.0, 0, size / 2], [0, size * 1.0, size / 2], [0, 0, 1]])
        uv, z = project(P, w2c, K)
        img = np.zeros((size, size, 3), np.uint8)
        o = np.argsort(-z)
        zz = (z - z.min()) / max(np.ptp(z), 1e-6)
        for i in o:
            if z[i] > 0.05:
                cc = col if col is not None else (int(255 * (1 - zz[i])), int(180 * (1 - zz[i]) + 60), 255)
                cv2.circle(img, (int(uv[i, 0]), int(uv[i, 1])), 2 if len(P) > 500 else 4, cc, -1, cv2.LINE_AA)
        tiles.append(img)
    t = np.hstack(tiles)
    cv2.putText(t, title, (6, 18), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return t


rows = []
for g in want:
    cands = [t for t in set(pred.tolist()) if t in nodes and Counter(group_of(str(ep.cls[r])) for r in np.nonzero(pred == t)[0]).most_common(1)[0][0] == g]
    if not cands:
        continue
    t = max(cands, key=lambda t: (pred == t).sum())
    rs = np.nonzero(pred == t)[0]
    r0 = rs[np.argmax(ep.keys["n_px"][rs])]                       # the biggest view
    fi = int(ep.det_frame[r0]); f = int(ep.frames[fi])
    ids, masks = src.object_masks(f)
    m = masks[list(ids).index(int(ep.obj[r0]))]
    D = src.depth(f); T = ep.poses[fi]
    er = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    raw_full = backproject(D, src.K, T, m); raw_er = backproject(D, src.K, T, er)
    fused = np.concatenate([ep.keys["dense"][r] for r in rs])
    V = nodes[t].V
    c = np.median(raw_er, 0); r = max(np.percentile(np.linalg.norm(raw_er - c, axis=1), 90) * 3.0, 0.2)
    sub = lambda P, n: P[np.random.default_rng(0).choice(len(P), min(n, len(P)), replace=False)]
    crop_y, crop_x = np.nonzero(m)
    img = cv2.cvtColor(src.rgb(f), cv2.COLOR_RGB2BGR).copy()
    img[m] = (0.5 * img[m] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
    y0, y1, x0, x1 = max(crop_y.min() - 20, 0), crop_y.max() + 20, max(crop_x.min() - 20, 0), crop_x.max() + 20
    crop = cv2.resize(img[y0:y1, x0:x1], (260, 260))
    cv2.putText(crop, f"#{t} {g}: frame {fi}, {len(rs)} detections", (4, 16), 0, 0.45, (255, 255, 255), 1)
    blocks = [np.hstack([crop, panel(sub(raw_full, 3000), c, r, "(a) one frame, full mask (as the cache uses)")]),
              np.hstack([np.zeros((260, 260, 3), np.uint8), panel(sub(raw_er, 3000), c, r, "(a') one frame, eroded mask")]),
              np.hstack([np.zeros((260, 260, 3), np.uint8), panel(sub(fused, 6000), c, r, f"(b) all {len(rs)} views fused (256 pts each)")]),
              np.hstack([np.zeros((260, 260, 3), np.uint8), panel(V, c, r, "(c) final 32 vertices, v1", col=(80, 255, 80))])]
    # the same object in the v2 run: the track holding most of these detections
    t2 = int(np.bincount(pred2[rs]).argmax())
    if t2 in nodes2:
        V2 = nodes2[t2].V
        blocks.append(np.hstack([np.zeros((260, 260, 3), np.uint8), panel(V2, c, r, "(c') final 32 vertices, v2", col=(255, 220, 80))]))
        print(f"     v2 vertex extent {(np.percentile(V2, 95, 0) - np.percentile(V2, 5, 0)).round(3)}")
        for lab, VV in [("v1", V), ("v2", V2)]:
            dv = np.linalg.norm(VV[:, None] - fused[None], axis=-1).min(1)
            print(f"     {lab}: vertex distance to the fused surface median {1000*np.median(dv):.0f} mm, p90 {1000*np.percentile(dv,90):.0f} mm")
    rows.append(np.vstack(blocks + [np.full((6, blocks[0].shape[1], 3), 80, np.uint8)]))
    # numbers
    ext = lambda P: (np.percentile(P, 95, 0) - np.percentile(P, 5, 0)).round(3)
    print(f"#{t} {g}: one-frame extent (eroded) {ext(raw_er)} m; full-mask extent {ext(raw_full)}; fused extent {ext(fused)}; vertex extent {ext(V)}")
    d = np.linalg.norm(raw_full - np.median(raw_full, 0), axis=1)
    print(f"     full-mask points farther than 2x median radius from the object centre: {(d > 2 * np.median(d)).mean():.2f}")
cv2.imwrite(out, np.vstack(rows))
