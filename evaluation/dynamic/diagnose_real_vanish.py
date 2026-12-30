#!/usr/bin/env python3
"""Why a real-robot visit to an unchanged room reports "vanished" regions: per region, what made its voxels count as seen
through, measured from the run's own frames and final poses, and a picture (memory above, new visit below) to label by eye.

The evidence is recomputed with the run's settings and compared with the counts it stored (raw.npz). Measured per region:
  colour   share of its through votes that are depth HITS turned into through by colour (evidence.classify_frame)
  edge     share of its depth-through votes with the surface still there within --pose_err_m sideways in the image
  gap      median of how far behind the voxel the new depth is, in m and in units of the tolerance (2 sigma)
  thin     the region's smallest side (principal axes, 5-95 %)
  moved    median distance from its voxels to the nearest surface of the new visit (all frames, final poses)
  memory   frames of the memory visit itself that hit / see through it (a memory that contradicts itself)
  person   share of its memory hits that fall on a detected person
  views    distinct camera places (0.5 m apart or 25 deg) among the frames that saw through it
  left_*   voxels still seen through when colour votes / edge votes / both are not counted, as a share

    python evaluation/dynamic/diagnose_real_vanish.py --run h3b_explore_9_frame --new h3b_explore_9_new --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "dynamic_updates/covis_gate", REPO / "dynamic_updates/projection_method", REPO / "dynamic_updates/dovsg_method"):
    sys.path.insert(0, str(p))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True); p.add_argument("--new", required=True); p.add_argument("--out", required=True)
    p.add_argument("--pose_err_m", type=float, default=0.05)
    p.add_argument("--no_person", action="store_true")
    a = p.parse_args()
    t0 = time.time()
    say = lambda s: print(f"[{time.time() - t0:5.0f} s] {s}", flush=True)
    import yaml
    from object_fusion._dovsg_import import ensure_dovsg_importable
    cfg = yaml.safe_load((REPO / "configs/pipeline.yaml").read_text())
    ensure_dovsg_importable(cfg["external"]["scene_graph_generation_root"])
    import evidence as E
    import hypotheses as H
    import targeted
    import theory as T
    from change_detection import project
    from navigation.voxel_map import PersistedVoxelMap
    from scene_graph.storage.serializer import load_scene_graph
    from scipy.spatial import cKDTree

    run = REPO / "outputs/covis_gate" / a.run
    c = json.loads((run / "summary.json").read_text())
    memory, c = c["memory"], c["settings"]
    raw = np.load(run / "raw.npz", allow_pickle=True)
    hyps = [h for h in json.loads((REPO / "outputs/scene_graphs" / f"{a.run}_hypotheses.json").read_text())["hypotheses"] if h["kind"] == "vanished"]
    vm = PersistedVoxelMap.from_dict(load_scene_graph(REPO / "outputs/scene_graphs" / f"{memory}.pkl")["voxel_map"])
    pts = vm.index_to_point(raw["voxel_index"]) + vm.resolution / 2
    cols = np.array([vm.indexes_colors_mapping_dict[i] for i in raw["voxel_index"].tolist()], float)
    owner, reliable, stored = raw["voxel_owner"], raw["voxel_reliable"], raw["voxel_totals_hit_through_occluded"]
    new = targeted.load_frames(REPO / "data/processed" / a.new, 8)
    for o, pose in zip(new.values(), np.load(run / "1_relocalization/final_poses.npy")):
        o["pose"] = pose
    mem = targeted.load_frames(REPO / "data/processed" / memory, 8)
    for o in mem.values():
        o["pose"] = np.array(o["c2b"], float)
    good = set(raw["frames"].tolist())
    frames = [o for o in new.values() if o["frame"] in good]
    say(f"{len(pts)} voxels, {len(frames)} evidence frames, {len(mem)} memory frames, {len(hyps)} vanished")

    anon = H.clutter_clusters(pts, owner, c)
    by_id = {h["id"]: h for h in anon}
    taken, within = np.zeros(len(pts), bool), np.zeros(len(pts), bool)
    absent = {h["id"] for h in hyps if not h.get("source")}
    for h in anon:
        within[h["rows"]] = True
        if h["id"] in absent:
            taken[h["rows"]] = True
    vr = H.vanished_regions(pts, owner, stored, reliable, c, -1, taken, within if c["hyp_vanish_within_anonymous"] else None)
    by_id.update({f"vanished_region_{k}": h for k, h in enumerate(vr)})
    regs, off = [], []
    for h in hyps:
        g = by_id.get(h["id"])
        if g is None or np.linalg.norm(np.asarray(g["centroid"]) - h["centroid"]) > 0.02:
            off.append(h["id"]); continue
        regs.append((h, g["rows"][reliable[g["rows"]]]))
    say(f"regions rebuilt: {len(regs)} of {len(hyps)}" + (f"; not the same: {off}" if off else ""))

    where = np.full(len(pts), -1, np.int32)
    for n, (_, r) in enumerate(regs):
        where[r] = n
    def votes(o, sub=None):
        """(rows, r, c, outcome, colour made it a through, surface within the pose error) for region voxels in one frame."""
        P, C = (pts, cols) if sub is None else (pts[sub], cols[sub])
        ii, r, cc, out = E.classify_frame(o, P, C, c)
        rows = ii if sub is None else sub[ii]
        k = where[rows] >= 0
        rows, r, cc, out = rows[k], r[k], cc[k], out[k]
        inv = np.linalg.inv(o["pose"])
        z = (pts[rows] @ inv[:3, :3].T + inv[:3, 3])[:, 2]
        tol = 2 * T.depth_sigma(z, c["sigma0_m"], c["sigma_k1"], c["sigma_k2"])
        res = o["depth"][r, cc] - z
        colour = (out == T.THROUGH) & (res <= tol)
        edge = np.zeros(len(rows), bool)
        d = np.where(o["mask"], o["depth"], np.nan)
        px = np.clip(np.ceil(o["intrinsic"][0, 0] * a.pose_err_m / np.maximum(z, 0.1)).astype(int), 1, 90)
        for j in np.flatnonzero((out == T.THROUGH) & ~colour):
            w = d[max(r[j] - px[j], 0):r[j] + px[j] + 1, max(cc[j] - px[j], 0):cc[j] + px[j] + 1]
            edge[j] = bool((np.abs(w - z[j]) <= tol[j]).any())
        return rows, r, cc, out, colour, edge, res, tol

    tot = np.zeros((len(pts), 3), int); no_col = np.zeros(len(pts), int); no_edge = np.zeros(len(pts), int); neither = np.zeros(len(pts), int)
    ev = [[] for _ in regs]
    for f, o in enumerate(frames):
        rows, r, cc, out, colour, edge, res, tol = votes(o)
        for k in (T.HIT, T.THROUGH, T.OCCLUDED):
            np.add.at(tot, (rows[out == k], k - 1), 1)
        thr = out == T.THROUGH
        np.add.at(no_col, rows[thr & ~colour], 1); np.add.at(no_edge, rows[thr & ~edge], 1); np.add.at(neither, rows[thr & ~edge & ~colour], 1)
        n = where[rows]
        for k in np.unique(n):
            m = n == k
            ev[k].append((f, rows[m], r[m], cc[m], out[m], colour[m], edge[m], res[m], tol[m]))
    mine = where >= 0
    say(f"votes equal to the stored ones for {100 * (tot[mine] == stored[mine]).all(1).mean():.1f} % of region voxels")

    sub = np.unique(np.concatenate([np.flatnonzero(mine), np.random.default_rng(0).choice(len(pts), min(300000, len(pts)), replace=False)]))
    mev = [[] for _ in regs]
    mframes = list(mem.values())
    for f, o in enumerate(mframes):
        rows, r, cc, out, colour, edge, res, tol = votes(o, sub)
        n = where[rows]
        for k in np.unique(n):
            m = n == k
            mev[k].append((f, rows[m], r[m], cc[m], out[m]))
    say("memory's own votes done")
    cloud = []
    for o in new.values():
        q = o["point"][o["valid"]][::7].astype(float)
        cloud.append(q @ o["pose"][:3, :3].T + o["pose"][:3, 3])
    tree = cKDTree(np.concatenate(cloud))
    say("new surface built")
    person = {}
    if not a.no_person:
        from ultralytics import YOLOE
        det = YOLOE(str(REPO / cfg["detection"]["weights"]) if not Path(cfg["detection"]["weights"]).is_absolute() else cfg["detection"]["weights"])
        words = {"person", "man", "woman", "boy", "girl", "people", "human", "student", "child"}
        use = sorted({f for m in mev for f, *_ in m})
        for f in use:
            im = (mframes[f]["rgb"] * 255).astype(np.uint8)
            q = det.predict(im[..., ::-1], conf=0.25, verbose=False, imgsz=640)[0]
            m = np.zeros(im.shape[:2], bool)
            if q.masks is not None:
                for cl, mk in zip(q.boxes.cls.tolist(), q.masks.data.cpu().numpy()):
                    if q.names[int(cl)].lower() in words:
                        m |= cv2.resize(mk.astype(np.uint8), im.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
            person[f] = m
        say(f"people looked for in {len(use)} memory frames, found in {sum(m.any() for m in person.values())}")

    out = Path(a.out) / a.run
    out.mkdir(parents=True, exist_ok=True)
    table = []
    for n, (h, rows) in enumerate(regs):
        cat = lambda i: np.concatenate([e[i] for e in ev[n]]) if ev[n] else np.zeros(0)
        o_, col, edg, res, tol = (cat(i) for i in (4, 5, 6, 7, 8))
        thr = o_ == T.THROUGH; dep = thr & ~col.astype(bool)
        P = pts[rows] - pts[rows].mean(0)
        ax = P @ np.linalg.svd(P[:: max(1, len(P) // 2000)], full_matrices=False)[2].T
        side = np.sort(np.percentile(ax, 95, axis=0) - np.percentile(ax, 5, axis=0))
        cams = []
        for e in ev[n]:
            if (e[4] == T.THROUGH).sum() >= max(3, 0.1 * len(e[4])):
                pose = frames[e[0]]["pose"]; look = pts[rows].mean(0) - pose[:3, 3]; look /= np.linalg.norm(look)
                if all(np.linalg.norm(pose[:3, 3] - q) > 0.5 or np.degrees(np.arccos(np.clip(look @ l, -1, 1))) > 25 for q, l in cams):
                    cams.append((pose[:3, 3], look))
        hits = sum(int((e[4] == T.HIT).sum()) for e in mev[n]); mthr = sum(int((e[4] == T.THROUGH).sum()) for e in mev[n])
        onp = sum(int(person[e[0]][e[2], e[3]][e[4] == T.HIT].sum()) for e in mev[n]) if person else 0
        base = tot[rows]
        gone = lambda x: (x >= c["hyp_vanish_min_frames"]) & (x >= c["hyp_vanish_through_share"] * np.maximum(base[:, 0] + base[:, 1] - 0, 1))
        full = max(int(gone(base[:, 1]).sum()), 1)
        dist, _ = tree.query(pts[rows], k=1)
        row = {"id": h["id"], "centroid": h["centroid"], "size_m": h["size_m"], "voxels": int(len(rows)), "support": h["support"],
               "whole_group": not h.get("source"), "votes": [int((o_ == k).sum()) for k in (T.HIT, T.THROUGH, T.OCCLUDED)],
               "colour": round(float(col.sum() / max(thr.sum(), 1)), 2), "edge": round(float(edg[dep].mean()) if dep.any() else 0.0, 2),
               "gap_m": round(float(np.median(res[dep])) if dep.any() else 0.0, 2), "gap_tol": round(float(np.median(res[dep] / tol[dep])) if dep.any() else 0.0, 1),
               "thin_m": round(float(side[0]), 3), "moved_m": round(float(np.median(dist)), 3), "memory_hit_thr": [hits, mthr],
               "memory_hit_frames": sum(bool((e[4] == T.HIT).sum() >= 0.1 * len(e[4])) for e in mev[n]),
               "person": round(onp / max(hits, 1), 2), "views": len(cams), "through_frames": sum(bool((e[4] == T.THROUGH).any()) for e in ev[n]),
               "left_no_colour": round(float(gone(no_col[rows]).sum() / full), 2), "left_no_edge": round(float(gone(no_edge[rows]).sum() / full), 2),
               "left_neither": round(float(gone(neither[rows]).sum() / full), 2)}
        table.append(row)

        def tiles(evs, frs, want, colour):
            picks, got = [], sorted(evs, key=lambda e: -int((e[4] == want).sum()))
            for e in got:       # best frames, not neighbours of one another
                if all(abs(e[0] - q[0]) > 4 for q in picks):
                    picks.append(e)
                if len(picks) == 2:
                    break
            line = []
            for e in picks:
                o = frs[e[0]]
                im = (o["rgb"] * 255).astype(np.uint8)[..., ::-1].copy()
                ov = im.copy()
                for y, x, k in zip(e[2], e[3], e[4]):
                    ov[y, x] = colour if k == want else ((0, 200, 0) if k == T.HIT else (0, 0, 255) if k == T.THROUGH else (255, 200, 0))
                cy, cx = int(np.median(e[2])), int(np.median(e[3]))
                half = int(np.clip(1.3 * max(np.ptp(e[2]) * 4 / 3, np.ptp(e[3])) / 2 + 25, 70, 240))
                x0, y0 = int(np.clip(cx - half, 0, im.shape[1] - 2 * half)), int(np.clip(cy - half * 3 // 4, 0, max(im.shape[0] - half * 3 // 2, 0)))
                for q in (im, ov):
                    t = cv2.resize(q[y0:y0 + half * 3 // 2, x0:x0 + 2 * half], (300, 225), interpolation=cv2.INTER_NEAREST)
                    line.append(t)
                cv2.putText(line[-2], f"{'new' if frs is frames else 'mem'} {o['frame']}", (4, 14), 0, 0.45, (0, 255, 255), 1)
            while len(line) < 4:
                line.append(np.zeros((225, 300, 3), np.uint8))
            return np.hstack(line)
        head = np.zeros((38, 1200, 3), np.uint8)
        cv2.putText(head, f"{h['id']} size {h['size_m']} thin {row['thin_m']} on {h['support']} | colour {row['colour']} edge {row['edge']} gap {row['gap_m']}m={row['gap_tol']}tol moved {row['moved_m']}", (4, 15), 0, 0.45, (255, 255, 255), 1)
        cv2.putText(head, f"memory hit/thr {hits}/{mthr} person {row['person']} views {len(cams)} frames {row['through_frames']} | left: no colour {row['left_no_colour']} no edge {row['left_no_edge']} neither {row['left_neither']}", (4, 32), 0, 0.45, (200, 200, 200), 1)
        cv2.imwrite(str(out / f"{n:02d}_{h['id']}.png"), np.vstack([head, tiles(mev[n], mframes, T.HIT, (0, 200, 0)), tiles(ev[n], frames, T.THROUGH, (0, 0, 255))]))
    (out / "regions.json").write_text(json.dumps({"run": a.run, "memory": memory, "not_rebuilt": off, "pose_err_m": a.pose_err_m, "regions": table}, indent=1))
    keys = ("colour", "edge", "gap_m", "gap_tol", "thin_m", "moved_m", "person", "views", "through_frames", "left_no_colour", "left_no_edge", "left_neither")
    print("id | size | voxels | mem hit/thr | " + " | ".join(keys))
    for r in table:
        print(f"{r['id']} | {r['size_m']} | {r['voxels']} | {r['memory_hit_thr'][0]}/{r['memory_hit_thr'][1]} | " + " | ".join(str(r[k]) for k in keys))
    say("done")


if __name__ == "__main__":
    main()
