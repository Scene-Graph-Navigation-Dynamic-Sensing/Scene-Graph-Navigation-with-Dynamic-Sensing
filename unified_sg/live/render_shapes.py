"""Shape video: how the vertex models of chosen object classes form over a video, as lit surfaces.

Each object's vertices are closed into a surface (an alpha shape: Delaunay tetrahedra whose circumradius is under
ALPHA x the model's vertex spacing, boundary faces kept; the convex hull when that leaves too little), faces shaded by
their angle to the light, in the track's colour, with edges and vertices drawn on top.

Per frame, one row per vertex setting (fixed K = 32, adaptive K by size):
  [video frame with the surfaces overlaid | 3D view on black, slowly orbiting the chosen objects]
At the end, a gallery image: every chosen object's final surface from three directions, both settings.

python -m unified_sg.live.render_shapes --video test2@yoloe_sam2 --tag shapes
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import ConvexHull, Delaunay, QhullError

from unified_sg.live.run_video import colour

GROUPS = {"book": {"book", "books", "coloring book", "notebook", "album cover"},
          "bottle": {"bottle", "water bottle", "bottle cap"},
          "bag": {"bag", "handbag", "backpack", "clutch", "clutch bag", "purse", "shoulder bag", "school bag", "briefcase"},
          "chair": {"chair", "office chair", "swivel chair", "armchair"},
          "monitor": {"monitor", "computer monitor", "computer", "ktv", "television", "tv", "screen", "crt screen",
                      "display", "computer screen"},
          "laptop": {"laptop", "notebook computer", "laptop keyboard"}}
ALPHA = 2.5
MIN_HITS = 3


def group_of(label: str):
    return next((g for g, s in GROUPS.items() if label in s), None)


def surface(V: np.ndarray, sp: float):
    """Triangles [F, 3] (vertex indices) closing the vertex set."""
    hull = None
    try:
        hull = ConvexHull(V, qhull_options="QJ")
    except (QhullError, ValueError):
        return np.zeros((0, 3), int)
    try:
        tet = Delaunay(V, qhull_options="QJ").simplices
        P = V[tet]                                                          # [T, 4, 3]
        a = P[:, 1:] - P[:, :1]
        A = 2 * a
        b = (a ** 2).sum(-1)
        ok = np.abs(np.linalg.det(A)) > 1e-12
        cen = np.zeros((len(tet), 3))
        cen[ok] = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
        R = np.where(ok, np.linalg.norm(cen, axis=1), np.inf)
        keep = tet[R < ALPHA * sp]
        if len(keep):
            faces = np.concatenate([keep[:, [0, 1, 2]], keep[:, [0, 1, 3]], keep[:, [0, 2, 3]], keep[:, [1, 2, 3]]])
            key = np.sort(faces, 1)
            u, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
            bnd = u[cnt == 1]
            if len(bnd) >= 0.5 * len(hull.simplices):
                return bnd
    except (QhullError, ValueError, np.linalg.LinAlgError):
        pass
    return hull.simplices


def project(P, w2c, K):
    p = P @ w2c[:3, :3].T + w2c[:3, 3]
    z = p[:, 2]
    uv = np.stack([K[0, 0] * p[:, 0] / np.maximum(z, 1e-3) + K[0, 2], K[1, 1] * p[:, 1] / np.maximum(z, 1e-3) + K[1, 2]], 1)
    return uv, z


def look_at(eye, target, up=np.array([0, 0, 1.0])):
    f = target - eye; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= max(np.linalg.norm(r), 1e-9)
    u = np.cross(r, f)
    R = np.stack([r, -u, f])
    w2c = np.eye(4); w2c[:3, :3] = R; w2c[:3, 3] = -R @ eye
    return w2c


def draw_objects(img, objs, w2c, K, light_cam, alpha=1.0, glow=True, labels=True):
    """objs: list of (tid, V, faces, colour, label, bright). Painter's algorithm over all faces of all objects."""
    polys = []
    for tid, V, F, col, lab, bright in objs:
        if len(F) == 0:
            continue
        uv, z = project(V, w2c, K)
        cen = V.mean(0)
        for f in F:
            if (z[f] <= 0.05).any():
                continue
            a, b, c = V[f]
            n = np.cross(b - a, c - a); nn = np.linalg.norm(n)
            if nn < 1e-12:
                continue
            n /= nn
            if np.dot(n, (a + b + c) / 3 - cen) < 0:
                n = -n                                                      # outward
            nc = w2c[:3, :3] @ n
            shade = 0.30 + 0.70 * abs(float(np.dot(nc, light_cam)))
            polys.append((float(z[f].mean()), uv[f], np.array(col, np.float32) * shade * (1.0 if bright else 0.55)))
    polys.sort(key=lambda x: -x[0])
    layer = img.copy()
    for _, pts, col in polys:
        cv2.fillConvexPoly(layer, np.int32(pts), tuple(int(v) for v in col), cv2.LINE_AA)
    out = cv2.addWeighted(layer, alpha, img, 1 - alpha, 0) if alpha < 1 else layer
    for _, pts, col in polys:
        edge = tuple(int(min(255, v * 1.35 + 40)) for v in col)
        cv2.polylines(out, [np.int32(pts)], True, edge, 1, cv2.LINE_AA)
    for tid, V, F, col, lab, bright in objs:
        uv, z = project(V, w2c, K)
        for (x, y), zz in zip(uv, z):
            if zz > 0.05:
                if glow:
                    cv2.circle(out, (int(x), int(y)), 4, tuple(int(v * 0.5) for v in col), -1, cv2.LINE_AA)
                cv2.circle(out, (int(x), int(y)), 2, (255, 255, 255), -1, cv2.LINE_AA)
        if labels and (z > 0.05).any():
            m = z > 0.05
            x, y = np.int32(uv[m].mean(0))
            cv2.putText(out, lab, (x - 20, y), 0, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, lab, (x - 20, y), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return out


SHAPE_V2 = False


def track(ep, n_vert):
    from unified_sg.tracker import PRESENCE, run
    snaps = []
    pred, mem, _ = run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=PRESENCE, same_place=True,
                       n_vert=n_vert, snapshots=snaps, shape_v2=SHAPE_V2)
    groups = {}
    for t in set(pred.tolist()):
        rows = np.nonzero(pred == t)[0]
        g = Counter(group_of(str(ep.cls[r])) for r in rows).most_common(1)[0][0]
        if g is not None and len(rows) >= MIN_HITS:
            groups[t] = g
    sp = {n.tid: n.sp for n in mem.nodes}
    return snaps, groups, sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="test2@yoloe_sam2")
    ap.add_argument("--tag", default="shapes")
    ap.add_argument("--scale", type=float, default=0.75)
    ap.add_argument("--shape_v2", action="store_true", help="vertex model v2 (registration, local-mean refine)")
    a = ap.parse_args()
    global SHAPE_V2
    SHAPE_V2 = a.shape_v2
    from unified_sg import vertex_model as vm
    from unified_sg.data.sources import open_episode
    from unified_sg.tracker import EpisodeCache
    from unified_sg.train_track import cache_path
    ep = EpisodeCache(cache_path("outputs/unified_sg/cache", f"video:{a.video}", "dinov3-vits16plus_672"))
    epv = open_episode(f"video:{a.video}")
    runs = {"fixed K=32": track(ep, 32), "adaptive K (16/32/64 by size)": track(ep, "adaptive")}
    W, H = int(epv.W * a.scale), int(epv.H * a.scale)
    K = epv.K.copy(); K[:2] *= a.scale
    # 3D view: orbit around the chosen objects (last snapshot of the adaptive run)
    last = runs["adaptive K (16/32/64 by size)"][0][-1]; gr = runs["adaptive K (16/32/64 by size)"][1]
    pts = np.concatenate([last[t][0] for t in last if t in gr] or [ep.poses[:, :3, 3]])
    c = np.median(pts, 0); span = max(np.percentile(np.linalg.norm(pts - c, axis=1), 50) * 1.6, 0.5)
    Kv = np.array([[W * 1.6, 0, W / 2], [0, W * 1.6, H / 2], [0, 0, 1]])
    out_dir = Path(f"outputs/unified_sg/video/{a.video.split('@')[0]}/{a.tag}"); out_dir.mkdir(parents=True, exist_ok=True)
    fps = epv.meta["fps"] / epv.meta.get("frame_step", 1)
    vw = cv2.VideoWriter(str(out_dir / "shapes.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (4 * W, H + 30))
    face_cache = {}

    def objects(snap, groups, sp, fi, frame_view):
        objs = []
        for t, (V, state, now, hits) in snap.items():
            if t not in groups or state == 2 or (frame_view and not now and hits < MIN_HITS):
                continue
            key = (id(snap), t)
            F = surface(V, sp.get(t, vm.spacing(V)))
            objs.append((t, V, F, colour(t), f"{groups[t]} {len(V)}", now))
        return objs

    n = len(ep.frames)
    for fi in range(n):
        rgb = cv2.cvtColor(epv.rgb(int(ep.frames[fi])), cv2.COLOR_RGB2BGR)
        rgb = cv2.resize(rgb, (W, H))
        w2c = np.linalg.inv(ep.poses[fi])
        ang = 2 * np.pi * fi / max(n, 1) * 0.75
        eye = c + span * np.array([np.cos(ang), np.sin(ang), 0.6])
        w2c_v = look_at(eye, c)
        light_v = np.array([0.3, -0.5, -0.8]); light_v /= np.linalg.norm(light_v)
        tiles = []
        for name, (snaps, groups, sp) in runs.items():
            objs = objects(snaps[fi], groups, sp, fi, True)
            ov = draw_objects((rgb * 0.75).astype(np.uint8), [o for o in objs if o[5]], w2c, K,
                              np.array([0, 0, -1.0]), alpha=0.65, glow=False)
            view = draw_objects(np.zeros((H, W, 3), np.uint8), objects(snaps[fi], groups, sp, fi, False), w2c_v, Kv, light_v)
            for img, txt in [(ov, name), (view, f"3D: {sum(1 for o in objs)} objects, {sum(len(o[1]) for o in objs)} vertices")]:
                cv2.rectangle(img, (0, 0), (W, 20), (0, 0, 0), -1)
                cv2.putText(img, txt, (5, 14), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            tiles += [ov, view]
        bar = np.zeros((30, 4 * W, 3), np.uint8)
        cv2.putText(bar, f"frame {fi}/{n}   book, bottle, bag, chair, monitor, laptop   left pair: fixed 32 vertices   right pair: adaptive",
                    (8, 20), 0, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
        vw.write(np.vstack([bar, np.hstack(tiles)]))
    vw.release()
    # gallery: final shapes, three views each, both settings
    rows = []
    for name, (snaps, groups, sp) in runs.items():
        snap = snaps[-1]
        tids = sorted(t for t in snap if t in groups)
        tiles = []
        for t in tids:
            V = snap[t][0]; F = surface(V, sp.get(t, vm.spacing(V))); cc = V.mean(0)
            r = max(np.linalg.norm(V - cc, axis=1).max() * 2.8, 0.15)
            Kg = np.array([[220, 0, 110], [0, 220, 110], [0, 0, 1.0]])
            views = []
            for k in range(3):
                ang = k * 2 * np.pi / 3 + 0.4
                img = draw_objects(np.zeros((220, 220, 3), np.uint8), [(t, V, F, colour(t), "", True)],
                                   look_at(cc + r * np.array([np.cos(ang), np.sin(ang), 0.55]), cc), Kg,
                                   np.array([0.3, -0.5, -0.8]) / np.linalg.norm([0.3, -0.5, -0.8]), labels=False)
                views.append(img)
            tile = np.hstack(views)
            cv2.putText(tile, f"#{t} {groups[t]}  K={len(V)}  faces={len(F)}", (6, 16), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        head = np.zeros((34, 660, 3), np.uint8)
        cv2.putText(head, name, (8, 24), 0, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        rows.append(np.vstack([head] + tiles) if tiles else head)
    h = max(r.shape[0] for r in rows)
    rows = [np.vstack([r, np.zeros((h - r.shape[0], r.shape[1], 3), np.uint8)]) for r in rows]
    cv2.imwrite(str(out_dir / "gallery.jpg"), np.hstack([rows[0], np.full((h, 12, 3), 60, np.uint8), rows[1]]))
    for name, (snaps, groups, sp) in runs.items():
        print(name, "objects:", Counter(groups.values()), flush=True)
    print("wrote", out_dir, flush=True)


if __name__ == "__main__":
    main()
