"""Fused points and vertex models at K = 32 / 64 / 128 for chosen objects of one episode.
Columns: fused points (raw) | fused points with each view registered to the buffer first (rigid ICP, bounded) |
vertex model K=32 | K=64 | K=128 (the tracker's own vertices, v1 update).
mode gt: ground-truth assignment (isolates shape quality from tracking); rule: the rule tracker (videos).
python -m unified_sg.checks.vertex_density <episode> <out.jpg> <gt|rule> class1,class2,...
"""
import json
import sys
import time
from collections import Counter

import cv2
import numpy as np
from scipy.spatial import cKDTree

from unified_sg import primitives as pr
from unified_sg import vertex_model as vm
from unified_sg.live.render_primitives import points_panel
from unified_sg.live.render_shapes import group_of
from unified_sg.tracker import PRESENCE, EpisodeCache, run
from unified_sg.train_track import cache_path

MAX_T, MAX_DEG = 0.10, 10.0


def icp(P, Q, tree, iters=10, trim=0.8):
    """Rigid transform (R, t) putting view points P on buffer Q (point-to-point, trimmed), bounded to MAX_T / MAX_DEG."""
    R, t = np.eye(3), np.zeros(3)
    for _ in range(iters):
        X = P @ R.T + t
        d, j = tree.query(X)
        keep = d <= np.quantile(d, trim)
        A, B = X[keep], Q[j[keep]]
        ca, cb = A.mean(0), B.mean(0)
        U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        dR = Vt.T @ D @ U.T
        R, t = dR @ R, dR @ t + cb - dR @ ca
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    if ang > MAX_DEG or np.linalg.norm(t) > MAX_T:
        return np.eye(3), np.zeros(3), False
    return R, t, True


def vpanel(V, c, r):
    return points_panel(np.repeat(V, 1, 0), c, r)


def main():
    name, out, mode, classes = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")
    ep = EpisodeCache(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))
    runs, times = {}, {}
    for K in (32, 64, 128):
        t0 = time.perf_counter()
        if mode == "gt":
            pred, mem, _ = run(ep, "gt", n_vert=K)
        else:
            pred, mem, _ = run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=PRESENCE, same_place=True, n_vert=K)
        times[K] = 1e3 * (time.perf_counter() - t0) / len(ep.frames)
        runs[K] = (pred, {n.tid: n for n in mem.nodes})
    pred32 = runs[32][0]
    rng = np.random.default_rng(0)
    rows, stats = [], {}
    for cl in classes:
        if mode == "gt":
            cands = [int(o) for o in set(ep.obj[ep.cls == cl].tolist())]
            pick = max(cands, key=lambda o: (ep.obj == o).sum()) if cands else None
            rs = np.nonzero(ep.obj == pick)[0] if pick is not None else []
        else:
            cands = [t for t in set(pred32.tolist()) if Counter(group_of(str(ep.cls[r])) for r in np.nonzero(pred32 == t)[0]).most_common(1)[0][0] == cl]
            pick = max(cands, key=lambda t: (pred32 == t).sum()) if cands else None
            rs = np.nonzero(pred32 == pick)[0] if pick is not None else []
        if pick is None or len(rs) < 3:
            continue
        raw = np.zeros((0, 3)); reg = np.zeros((0, 3)); n_ok = 0
        for r in rs:
            P = ep.keys["dense"][r]; P = P[vm.dense_points(P)]
            raw = pr.thin(np.concatenate([raw, P]), rng=rng)
            if len(reg) >= 200:
                R, t, ok = icp(P, reg, cKDTree(reg)); n_ok += ok
                P = P @ R.T + t
            reg = pr.thin(np.concatenate([reg, P]), rng=rng)
        c = np.median(raw, 0); rr = max(np.percentile(np.linalg.norm(raw - c, axis=1), 95) * 2.6, 0.15)
        tiles = [points_panel(raw, c, rr), points_panel(reg, c, rr)]
        labels = [f"fused raw ({len(raw)} pts)", f"fused, views registered ({n_ok}/{len(rs)} ICP ok)"]
        st = {}
        for K in (32, 64, 128):
            p, nodes = runs[K]
            t = int(np.bincount(p[rs]).argmax())                 # the node holding most of these detections
            V = nodes[t].V if t in nodes else np.zeros((0, 3))
            tiles.append(vpanel(V, c, rr) if len(V) else np.zeros((220, 660, 3), np.uint8))
            d = np.linalg.norm(V[:, None] - reg[None], axis=-1).min(1) if len(V) else np.array([np.nan])
            cover = np.linalg.norm(reg[:, None] - V[None], axis=-1).min(1) if len(V) else np.array([np.nan])
            labels.append(f"vertices K={K}")
            st[K] = dict(vertex_to_surface_mm=round(1e3 * float(np.median(d)), 1), surface_to_vertex_mm=round(1e3 * float(np.median(cover)), 1))
        stats[cl] = st
        row = []
        for tile, lab in zip(tiles, labels):
            cv2.putText(tile, lab, (6, 16), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            row += [tile, np.full((220, 6, 3), 70, np.uint8)]
        row = np.hstack(row)
        cv2.putText(row, cl, (6, 210), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        rows += [row, np.full((4, row.shape[1], 3), 50, np.uint8)]
    cv2.imwrite(out, np.vstack(rows))
    print(json.dumps({"tracker_ms_per_frame": {k: round(v, 1) for k, v in times.items()}, "per_object": stats}, indent=1))


if __name__ == "__main__":
    main()
