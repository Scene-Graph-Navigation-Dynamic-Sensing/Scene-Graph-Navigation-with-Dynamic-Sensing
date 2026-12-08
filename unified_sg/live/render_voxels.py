"""Adaptive voxels (at most M per object) for chosen objects: gallery of fused points | voxels M=64 | 128 | 256, timing.
python -m unified_sg.live.render_voxels --episode house_s7003_ep000 --mode gt --classes chair,sofa,... --out dir
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from unified_sg import primitives as pr
from unified_sg import vertex_model as vm
from unified_sg.live.render_primitives import points_panel
from unified_sg.live.render_shapes import draw_objects, group_of, look_at
from unified_sg.live.run_video import colour
from unified_sg.voxels import AdaptiveVoxels, cube_mesh

MS = (64, 128, 256)
LIGHT = np.array([0.3, -0.5, -0.8]) / np.linalg.norm([0.3, -0.5, -0.8])


def vox_panel(av, col, c, r, size=220):
    V, F = cube_mesh(av.keys, av.s)
    tiles = []
    for k in range(3):
        a = k * 2 * np.pi / 3 + 0.4
        w2c = look_at(c + r * np.array([np.cos(a), np.sin(a), 0.55]), c)
        K = np.array([[size, 0, size / 2], [0, size, size / 2], [0, 0, 1.0]])
        img = draw_objects(np.zeros((size, size, 3), np.uint8), [(0, V, F, col, "", True)], w2c, K, LIGHT,
                           glow=False, labels=False) if len(F) else np.zeros((size, size, 3), np.uint8)
        tiles.append(img)
    return np.hstack(tiles)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--mode", default="rule")
    ap.add_argument("--classes", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from unified_sg.tracker import PRESENCE, EpisodeCache, run
    from unified_sg.train_track import cache_path
    ep = EpisodeCache(cache_path("outputs/unified_sg/cache", a.episode, "dinov3-vits16plus_672"))
    if a.mode != "gt":
        pred, _, _ = run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=PRESENCE, same_place=True)
    rng = np.random.default_rng(0)
    rows, timing = [], {}
    for i, cl in enumerate(a.classes.split(",")):
        if a.mode == "gt":
            c_ = [int(o) for o in set(ep.obj[ep.cls == cl].tolist())]
            if not c_:
                continue
            o = max(c_, key=lambda o: (ep.obj == o).sum()); rs = np.nonzero(ep.obj == o)[0]
        else:
            c_ = [t for t in set(pred.tolist()) if Counter(group_of(str(ep.cls[r])) for r in np.nonzero(pred == t)[0]).most_common(1)[0][0] == cl]
            if not c_:
                continue
            t = max(c_, key=lambda t: (pred == t).sum()); rs = np.nonzero(pred == t)[0]
        buf = np.zeros((0, 3)); avs = {M: AdaptiveVoxels(M) for M in MS}; tm = {M: [] for M in MS}
        for r in rs:
            P = ep.keys["dense"][r]; P = P[vm.dense_points(P)]
            buf = pr.thin(np.concatenate([buf, P]), rng=rng)
            for M in MS:
                t0 = time.perf_counter(); avs[M].add(P); tm[M].append(time.perf_counter() - t0)
        c = np.median(buf, 0); rr = max(np.percentile(np.linalg.norm(buf - c, axis=1), 95) * 2.6, 0.15)
        tiles = [points_panel(buf, c, rr)]; labs = [f"{cl}: fused points"]
        for M in MS:
            tiles.append(vox_panel(avs[M], colour(i * 7 + 3), c, rr))
            labs.append(f"M = {M}: {len(avs[M].keys)} voxels of {100 * avs[M].s:.1f} cm")
        timing[cl] = {M: dict(add_ms=round(1e3 * float(np.mean(tm[M])), 2), voxel_cm=round(100 * avs[M].s, 2)) for M in MS}
        row = []
        for tile, lab in zip(tiles, labs):
            cv2.putText(tile, lab, (6, 18), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            row += [tile, np.full((220, 6, 3), 70, np.uint8)]
        row = np.hstack(row)
        rows += [row, np.full((4, row.shape[1], 3), 50, np.uint8)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "voxels.jpg"), np.vstack(rows))
    json.dump(timing, open(out / "voxel_timing.json", "w"), indent=1)
    print(json.dumps(timing))


if __name__ == "__main__":
    main()
