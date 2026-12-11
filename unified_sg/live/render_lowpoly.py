"""Low-poly shapes of ground-truth objects (64-vertex budget), rendered flat-shaded grey on black.

Per object (a row): fused points | carved solid (full-resolution marching cubes, reference) | box assembly (<= 8 boxes
= 64 vertices) | marching cubes + QEM decimation (<= 64 vertices) | hybrid (parts as tilted boxes / convex shells,
<= 64 vertices) | the tracker's vertex model K=64 (current).
Two 3/4 views each, from the side the cameras saw. Writes gallery.jpg and stats.json (timing, vertex counts, surface
error vs the fused points in cm: points->mesh / mesh->points).

python -m unified_sg.live.render_lowpoly --episode house_s7003_ep000 --objects 481,182,488 --out dir
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from unified_sg import lowpoly as lp
from unified_sg import primitives as pr
from unified_sg import vertex_model as vm
from unified_sg.live.render_shapes import look_at, surface

SIZE = 300
GREY = np.array([228, 228, 228], float)


def render_flat(V, F, w2c, K, size=SIZE, ss=2):
    """Z-buffer rasteriser (ss x supersampled), flat two-sided shading: key light from the camera's upper left + fill."""
    S = size * ss
    img = np.zeros((S, S, 3), np.float32)
    if len(F) == 0:
        return np.zeros((size, size, 3), np.uint8)
    zb = np.full((S, S), np.inf)
    Vc = V.astype(np.float64) @ w2c[:3, :3].T + w2c[:3, 3]
    z = Vc[:, 2]
    uv = (Vc[:, :2] / np.maximum(z[:, None], 1e-3) * K[0, 0] + K[:2, 2]) * ss
    A, B, C = Vc[F[:, 0]], Vc[F[:, 1]], Vc[F[:, 2]]
    nrm = np.cross(B - A, C - A); nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    view = -(A + B + C) / 3; view /= np.linalg.norm(view, axis=1, keepdims=True)
    nrm *= np.sign((nrm * view).sum(1) + 1e-12)[:, None]
    key = np.array([-0.45, -0.65, -0.6]); key /= np.linalg.norm(key)
    fill = np.array([0.6, 0.2, -0.75]); fill /= np.linalg.norm(fill)
    shade = 0.16 + 0.62 * np.clip(nrm @ key, 0, 1) + 0.22 * np.clip(nrm @ fill, 0, 1)
    for i in range(len(F)):
        if z[F[i]].min() <= 0.05:
            continue
        p = uv[F[i]]
        x0, y0 = np.maximum(np.floor(p.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int), S - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        (ax, ay), (bx, by), (cx, cy) = p
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-9:
            continue
        w0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / den
        w1 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / den
        w2 = 1 - w0 - w1
        m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not m.any():
            continue
        zz = 1.0 / (w0 / z[F[i, 0]] + w1 / z[F[i, 1]] + w2 / z[F[i, 2]])   # perspective-correct depth
        sub = zb[y0:y1 + 1, x0:x1 + 1]
        m &= zz < sub
        sub[m] = zz[m]
        img[y0:y1 + 1, x0:x1 + 1][m] = GREY * shade[i]
    return cv2.resize(np.clip(img, 0, 255).astype(np.uint8), (size, size), interpolation=cv2.INTER_AREA)


def render_points(P, w2c, K, size=SIZE):
    img = np.zeros((size, size, 3), np.uint8)
    Pc = P @ w2c[:3, :3].T + w2c[:3, 3]
    z = Pc[:, 2]; ok = z > 0.05
    uv = Pc[ok, :2] / z[ok, None] * K[0, 0] + K[:2, 2]
    zz = (z[ok] - z[ok].min()) / max(np.ptp(z[ok]), 1e-6)
    for i in np.argsort(-z[ok]):
        g = int(235 - 150 * zz[i])
        cv2.circle(img, (int(uv[i, 0]), int(uv[i, 1])), 1, (g, g, g), -1)
    return img


def views(c, r, front):
    """Two 3/4 views: front-left and front-right, 30 degrees up."""
    a0 = np.arctan2(front[1], front[0])
    out = []
    for da in (-0.75, 0.75):
        a = a0 + da
        eye = c + r * np.array([np.cos(a) * 0.87, np.sin(a) * 0.87, 0.5])
        out.append(look_at(eye, c))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", default="house_s7003_ep000")
    ap.add_argument("--objects", required=True, help="ground-truth object ids")
    ap.add_argument("--max_v", type=int, default=64)
    ap.add_argument("--res", type=int, default=48)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from unified_sg.tracker import EpisodeCache, run
    from unified_sg.train_track import cache_path
    ep = EpisodeCache(cache_path("outputs/unified_sg/cache", a.episode, "dinov3-vits16plus_672"))
    _, mem, _ = run(ep, "gt", n_vert=a.max_v)
    from unified_sg.data.dynamic_scenes import DEFAULT_ROOT, Episode
    events = ep.events if ep.events is not None else Episode(f"{DEFAULT_ROOT}/{a.episode}").events
    nodes = {}
    for n in mem.nodes:
        nodes.setdefault(n.gt, n)
    rng = np.random.default_rng(0)
    Kr = np.array([[SIZE * 1.05, 0, SIZE / 2], [0, SIZE * 1.05, SIZE / 2], [0, 0, 1.0]])
    rows, stats = [], {}
    for o in [int(x) for x in a.objects.split(",")]:
        rs = np.nonzero(ep.obj == o)[0]
        if not len(rs):
            continue
        mv = [e["frame"] for e in events if e["type"] in ("move", "carry") and o in map(int, e["objects"])]
        if mv:                                   # views before the object's first move only (one location)
            rs = rs[ep.frames[ep.det_frame[rs]] < min(mv)]
        cl = str(ep.cls[rs[0]])
        buf = np.zeros((0, 3))
        for r in rs:
            P = ep.keys["dense"][r]; buf = pr.thin(np.concatenate([buf, P[vm.dense_points(P)]]), rng=rng)
        fis = sorted(set(int(ep.det_frame[r]) for r in rs))
        cams = [(ep.poses[fi].astype(np.float64), ep.K, ep.depth_q[fi], ep.Q) for fi in fis]
        fidx = {fi: k for k, fi in enumerate(fis)}
        per_view = []
        for r in rs:                                   # per view, as the tracker feeds the solid
            P = ep.keys["dense"][r]
            per_view.append((P[vm.dense_points(P)], cams[fidx[int(ep.det_frame[r])]]))
        solid, t_carve = lp.carve(buf, cams, res=a.res, views=per_view)
        boxes, t_box = lp.box_cover(solid, kmax=a.max_v // 8)
        Vb, Fb = lp.boxes_mesh(boxes)
        Vq, Fq, t_qem = lp.qem_mesh(solid, a.max_v)
        pieces, hst, t_hyb = lp.fit_hybrid(solid, a.max_v)
        Vh, Fh = lp.pieces_mesh(pieces)
        Vs, Fs, _ = lp.qem_mesh(solid, 100000)                       # full-resolution solid (no decimation)
        n = nodes.get(o)
        Vv, Fv = (n.V, surface(n.V, n.sp)) if n is not None else (np.zeros((0, 3)), np.zeros((0, 3), int))
        cov = lp.box_coverage(solid, boxes)
        stats[f"{cl} {o}"] = dict(
            frames=len(fis), voxel_cm=round(100 * solid.s, 2), grid=list(solid.occ.shape),
            carve_ms_per_frame=round(1e3 * t_carve / len(fis), 2), box_ms=round(1e3 * t_box, 1),
            qem_ms=round(1e3 * t_qem, 1), hybrid_ms=round(1e3 * t_hyb, 1), hybrid=hst, boxes=len(boxes), box_vertices=len(Vb), qem_vertices=len(Vq),
            box_recall_precision=[round(x, 3) for x in cov],
            err_cm=dict(boxes=[round(x, 2) for x in lp.chamfer_cm(Vb, Fb, buf)],
                        qem=[round(x, 2) for x in lp.chamfer_cm(Vq, Fq, buf)],
                        hybrid=[round(x, 2) for x in lp.chamfer_cm(Vh, Fh, buf)],
                        vertex_model=[round(x, 2) for x in lp.chamfer_cm(Vv.astype(np.float64), Fv, buf)],
                        solid=[round(x, 2) for x in lp.chamfer_cm(Vs, Fs, buf)]))
        print(cl, o, json.dumps(stats[f"{cl} {o}"]), flush=True)
        c = (buf.min(0) + buf.max(0)) / 2
        rr = max(np.linalg.norm(buf.max(0) - buf.min(0)) * 1.25, 0.25)
        camc = np.mean([ep.poses[fi][:3, 3] for fi in fis], 0)
        front = camc - c
        vs = views(c, rr, front)
        cols = [("fused points", lambda w: render_points(buf, w, Kr)),
                (f"carved solid ({len(Vs)} v)", lambda w: render_flat(Vs, Fs, w, Kr)),
                (f"boxes: {len(boxes)} = {len(Vb)} v", lambda w: render_flat(Vb, Fb, w, Kr)),
                (f"mesh + QEM: {len(Vq)} v", lambda w: render_flat(Vq, Fq, w, Kr)),
                (f"hybrid: {len(pieces)} parts = {len(Vh)} v", lambda w: render_flat(Vh, Fh, w, Kr)),
                (f"vertex model K={len(Vv)} (current)", lambda w: render_flat(Vv, Fv, w, Kr))]
        row = []
        for lab, fn in cols:
            tile = np.hstack([fn(w) for w in vs])
            cv2.putText(tile, lab, (8, 22), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            if lab == "fused points":
                cv2.putText(tile, f"{cl} ({o})", (8, SIZE - 12), 0, 0.6, (120, 200, 255), 1, cv2.LINE_AA)
            row += [tile, np.full((SIZE, 6, 3), 60, np.uint8)]
        row = np.hstack(row)
        rows += [row, np.full((6, row.shape[1], 3), 60, np.uint8)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "gallery.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    json.dump(stats, open(out / "stats.json", "w"), indent=1)
    print("gallery", out / "gallery.jpg", flush=True)


if __name__ == "__main__":
    main()
