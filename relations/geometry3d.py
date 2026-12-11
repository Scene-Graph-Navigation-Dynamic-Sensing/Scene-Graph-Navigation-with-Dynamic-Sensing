#!/usr/bin/env python3
"""3D cues of every ordered object pair of a scan, from the objects' surface points (stage 2).

The frame is gravity-aligned with the floor at z = 0 (points.npz from prepare_3rscan.py; at test
time on our own data, the tracker's voxel points in the same frame). Distances are in metres. The
values depend only on the two objects, not on the camera, so every frame of a pair gets the same.

  0  gap           subject bottom (5th-percentile z) - object top (95th)    ~0: resting on it
  1  dbase         subject bottom - object bottom
  2  dtop          subject top - object top
  3  fp_s          footprint overlap / subject footprint (5 cm ground cells)
  4  fp_o          footprint overlap / object footprint
  5  inside        share of subject points inside the object's box (2 cm margin)
  6  dmin          closest point distance (subject points to object points)
  7  contact       share of subject points within 3 cm of the object
  8  contact_bot   share of the subject's contact points in its lowest 20 % of height   (support)
  9  contact_top   ... in its highest 20 %                                               (hanging)
 10  dxy           horizontal centroid distance
 11  dz            object centroid z - subject centroid z
 12  log_hr        log height ratio (object / subject)
 13  log_ar        log footprint area ratio (object / subject)
 14  base_s        subject bottom above the floor
 15  flat_o        object flatness: sqrt(smallest / largest PCA variance)
 16  nz_o          |z| of the object's thinnest PCA axis: 1 a horizontal surface (floor, table top),
                   0 a vertical one (wall, door)
 17  nz_s          same for the subject

    python relations/geometry3d.py --root DATA [--workers 16]     -> <scan>/pair3d.npz (ids, feat [M, M, 18])
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

K = 18
CELL = 0.05
CONTACT = 0.03
MAX_PTS = 3000


def _object(p: np.ndarray, rng) -> dict:
    if len(p) > MAX_PTS:
        p = p[rng.choice(len(p), MAX_PTS, replace=False)]
    z = p[:, 2]
    lo, hi = np.percentile(z, 5), np.percentile(z, 95)
    cells = {tuple(c) for c in np.floor(p[:, :2] / CELL).astype(np.int64)}
    c = p - p.mean(0)
    w, v = np.linalg.eigh(c.T @ c / max(len(p), 1))
    return {"p": p, "lo": lo, "hi": hi, "h": max(hi - lo, 0.01), "cells": cells, "c": p.mean(0),
            "bmin": np.percentile(p, 2, axis=0) - 0.02, "bmax": np.percentile(p, 98, axis=0) + 0.02,
            "flat": float(np.sqrt(max(w[0], 0) / max(w[2], 1e-9))), "nz": float(abs(v[2, 0]))}


def pair_features(s: dict, o: dict, tree_o) -> np.ndarray:
    inter = len(s["cells"] & o["cells"])
    d, _ = tree_o.query(s["p"], k=1)
    near = d < CONTACT
    zc = s["p"][near, 2]
    f = np.zeros(K, np.float32)
    f[0] = s["lo"] - o["hi"]
    f[1] = s["lo"] - o["lo"]
    f[2] = s["hi"] - o["hi"]
    f[3] = inter / max(len(s["cells"]), 1)
    f[4] = inter / max(len(o["cells"]), 1)
    f[5] = np.all((s["p"] >= o["bmin"]) & (s["p"] <= o["bmax"]), 1).mean()
    f[6] = d.min()
    f[7] = near.mean()
    f[8] = (zc < s["lo"] + 0.2 * s["h"]).mean() if len(zc) else 0.0
    f[9] = (zc > s["hi"] - 0.2 * s["h"]).mean() if len(zc) else 0.0
    f[10] = np.linalg.norm(o["c"][:2] - s["c"][:2])
    f[11] = o["c"][2] - s["c"][2]
    f[12] = np.log(o["h"] / s["h"])
    f[13] = np.log(max(len(o["cells"]), 1) / max(len(s["cells"]), 1))
    f[14] = s["lo"]
    f[15] = o["flat"]
    f[16] = o["nz"]
    f[17] = s["nz"]
    return f


def scan_pairs(sdir: str) -> str:
    from scipy.spatial import cKDTree
    sdir = Path(sdir)
    out = sdir / "pair3d.npz"
    if out.exists():
        return f"{sdir.name}: done already"
    z = np.load(sdir / "points.npz")
    pts, ids = z["points"], z["ids"]
    rng = np.random.default_rng(0)
    uniq = [i for i in np.unique(ids) if i > 0 and (ids == i).sum() >= 10]
    objs = [_object(pts[ids == i].astype(np.float64), rng) for i in uniq]
    trees = [cKDTree(o["p"]) for o in objs]
    M = len(objs)
    feat = np.zeros((M, M, K), np.float16)
    for a in range(M):
        for b in range(M):
            if a != b:
                feat[a, b] = pair_features(objs[a], objs[b], trees[b])
    np.savez_compressed(out, ids=np.asarray(uniq, np.int32), feat=feat)
    return f"{sdir.name}: {M} objects"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    sp = json.loads((args.root / "split.json").read_text())
    scans = [str(args.root / s) for k in ("test", "val", "train") for s in sp[k]]
    with ProcessPoolExecutor(args.workers) as ex:
        for i, msg in enumerate(ex.map(scan_pairs, scans, chunksize=4)):
            if i % 50 == 0 or "Error" in msg:
                print(f"[{i + 1}/{len(scans)}] {msg}", flush=True)


if __name__ == "__main__":
    main()
