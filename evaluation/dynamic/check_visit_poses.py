#!/usr/bin/env python3
"""How far the new visit's frames are from the memory, measured with image features and not with the geometry the
alignment itself used, and whether the false "vanished" regions go away when the poses are fixed.

Per evidence frame: SuperPoint + LightGlue matches with the nearest memory frames, both sides lifted to 3D with their own
depth, one rigid camera pose by RANSAC. Its offset from the run's pose (median over the inlier points) is the pose error
there. Then the votes of the whole map are taken again, on the same frames, with the run's poses and with these.

    python evaluation/dynamic/check_visit_poses.py --run h3b_explore_9_frame --new h3b_explore_9_new --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "dynamic_updates/covis_gate", REPO / "dynamic_updates/projection_method", REPO / "dynamic_updates/dovsg_method"):
    sys.path.insert(0, str(p))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True); p.add_argument("--new", required=True); p.add_argument("--out", required=True)
    p.add_argument("--neighbours", type=int, default=8); p.add_argument("--min_inliers", type=int, default=60)
    p.add_argument("--inlier_m", type=float, default=0.05)
    a = p.parse_args()
    t0 = time.time()
    say = lambda s: print(f"[{time.time() - t0:5.0f} s] {s}", flush=True)
    import yaml
    from object_fusion._dovsg_import import ensure_dovsg_importable
    cfg = yaml.safe_load((REPO / "configs/pipeline.yaml").read_text())
    ensure_dovsg_importable(cfg["external"]["scene_graph_generation_root"])
    import evidence as E
    import hypotheses as H
    import run_projection_update as PR
    import targeted
    from navigation.voxel_map import PersistedVoxelMap
    from relocalize import AnchorMatcher, ransac_umeyama
    from scene_graph.storage.serializer import load_scene_graph
    from scipy.spatial import cKDTree

    run = REPO / "outputs/covis_gate" / a.run
    c = json.loads((run / "summary.json").read_text())
    memory, c = c["memory"], c["settings"]
    raw = np.load(run / "raw.npz", allow_pickle=True)
    vm = PersistedVoxelMap.from_dict(load_scene_graph(REPO / "outputs/scene_graphs" / f"{memory}.pkl")["voxel_map"])
    pts = vm.index_to_point(raw["voxel_index"]) + vm.resolution / 2
    cols = np.array([vm.indexes_colors_mapping_dict[i] for i in raw["voxel_index"].tolist()], float)
    owner, reliable = raw["voxel_owner"], raw["voxel_reliable"]
    new = targeted.load_frames(REPO / "data/processed" / a.new, 8)
    for o, pose in zip(new.values(), np.load(run / "1_relocalization/final_poses.npy")):
        o["pose"] = pose
    good = set(raw["frames"].tolist())
    frames = [o for o in new.values() if o["frame"] in good]
    mem = PR.MemoryFrames(REPO / "data/processed" / memory)
    am = AnchorMatcher(mem, cKDTree(pts[::50]), owner[::50], c)
    say("loaded")
    apply = lambda T, x: x @ T[:3, :3].T + T[:3, 3]
    rows = []
    for o in frames:
        f, S, D = am.new_feature(o), [], []
        for j in PR.nearest_memory_frames(o["pose"], mem.poses, a.neighbours, 1.0):
            kn, km = am.match(f, int(j))
            if len(kn) < 20:
                continue
            s, vs = PR.lift(kn, o["point"], o["valid"])
            g, gv = mem.geometry(int(j))
            d, vd = PR.lift(km, g, gv)
            k = vs & vd & (s[:, 2] < 5) & (d[:, 2] < 5)
            S.append(s[k]); D.append(apply(mem.poses[int(j)], d[k]))
        row = {"frame": o["frame"], "matches": int(sum(map(len, S))), "inliers": 0}
        rows.append(row)
        if row["matches"] < a.min_inliers:
            continue
        S, D = np.concatenate(S), np.concatenate(D)
        T, inl, _ = ransac_umeyama(S, D, a.inlier_m, False)
        row["inliers"] = int(inl.sum())
        if T is None or inl.sum() < max(a.min_inliers, 0.3 * len(S)):
            continue
        T = np.asarray(T, float)
        off = lambda P: float(np.median(np.linalg.norm(apply(P, S[inl]) - apply(T, S[inl]), axis=1)))
        row.update(pose=T, offset_final_m=round(off(o["pose"]), 3), offset_robot_m=round(off(np.array(o["c2b"], float)), 3),
                   residual_m=round(float(np.median(np.linalg.norm(apply(T, S[inl]) - D[inl], axis=1))), 3))
    ok = [r for r in rows if "pose" in r]
    say(f"{len(ok)} of {len(rows)} evidence frames have a feature pose")
    q = lambda k: " / ".join(f"{100 * v:.0f}" for v in np.percentile([r[k] for r in ok], [25, 50, 75, 90]))
    print(f"offset from the feature pose, cm, 25/50/75/90 %: robot's poses {q('offset_robot_m')}; the run's final poses "
          f"{q('offset_final_m')}; the feature pose's own residual {q('residual_m')}", flush=True)

    anon = H.clutter_clusters(pts, owner, c)
    within = np.zeros(len(pts), bool)
    for h in anon:
        within[h["rows"]] = True
    hyps = [h for h in json.loads((REPO / "outputs/scene_graphs" / f"{a.run}_hypotheses.json").read_text())["hypotheses"] if h["kind"] == "vanished"]
    # only voxels that can be in a region, plus a sample for the frames' exposure gain
    use = np.unique(np.concatenate([np.flatnonzero(within & reliable), np.random.default_rng(0).choice(len(pts), min(200000, len(pts)), replace=False)]))
    P, C, W = pts[use], cols[use], within[use]
    by = {r["frame"]: r["pose"] for r in ok}
    same = [o for o in frames if o["frame"] in by]
    say(f"{len(use)} voxels voted on")
    res = {}
    rng = np.random.default_rng(1)      # controls: as many frames, taken at random (fewer frames alone give fewer regions)
    control = [(f"random frames {k}", [frames[i] for i in sorted(rng.choice(len(frames), len(same), replace=False))], None, True) for k in range(5)]
    for name, fr, poses, colour in (("run", frames, None, True), ("run, no colour", frames, None, False), *control, ("run, same frames", same, None, True), ("features", same, by, True),
                                    ("run, same frames, no colour", same, None, False), ("features, no colour", same, by, False)):
        tot = np.zeros((len(P), 4), int)
        for o in fr:
            o2 = {**o, "pose": poses[o["frame"]]} if poses else o
            ii, _, _, out = E.classify_frame(o2, P, C, {**c, "colour_refine": colour})
            np.add.at(tot, (ii, out), 1)
        vr = H.vanished_regions(P, owner[use], tot[:, 1:], reliable[use], c, -1, None, W)
        hit, thr = tot[:, 1], tot[:, 2]
        gone = (thr >= c["hyp_vanish_min_frames"]) & (thr >= c["hyp_vanish_through_share"] * np.maximum(hit + thr, 1))
        res[name] = {"frames": len(fr), "regions": len(vr), "voxels": int((gone & W).sum()), "seen": int(((hit + thr) >= c["hyp_vanish_min_frames"])[W].sum()),
                     "where": [np.round(h["centroid"], 2).tolist() for h in vr], "sizes": [round(float(max(h["extent"])), 2) for h in vr]}
        near = sum(any(np.linalg.norm(np.array(x["centroid"]) - h["centroid"]) < max(0.1, x["size_m"] / 2) for h in vr) for x in hyps)
        say(f"{name:28s} {len(fr):3d} frames: {len(vr):3d} regions, {res[name]['voxels']:6d} voxels vanished of {res[name]['seen']} judged; "
            f"{near} of the run's {len(hyps)} still there")
    for r in rows:
        r.pop("pose", None)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"{a.run}_poses.json").write_text(json.dumps({"frames": rows, "votes": res}, indent=1))


if __name__ == "__main__":
    main()
