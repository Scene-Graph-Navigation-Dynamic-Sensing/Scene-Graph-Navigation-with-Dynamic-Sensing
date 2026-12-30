#!/usr/bin/env python3
"""The saved looks of an H3 layout through scripts/verify_target.py again, without the simulator: the check as it was
(no --guessed) and as it is now (--guessed with the appeared regions).

The trials keep every 20th RGB frame of a look and no depth, so depth is rendered from the layout's exploration scan
(real simulator depth, same layout; the mover puts it back before every search). Rendered depth is checked against the
three looks that kept theirs, and the old check's replay against what the look wrote at the time.
Second set: the exploration's own frames, which have both RGB and depth.

    python evaluation/dynamic/replay_looks.py --trial <h3b>/h3bL0 --scene_graph <h3bL0_upd.pkl> --alignment <map_to_sim.json> \\
        --out <dir> --shard 0/2          # one per process
    python evaluation/dynamic/replay_looks.py --out <dir> --report
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import scripts.verify_target as vt  # noqa: E402
from task_planning.object_search import camera_points_to_world, localize, target_probs, world_points_to_camera  # noqa: E402

# asked for -> the mover ids that count (h3_isaac_trials.TARGETS), and the target_ids the planner gave on 2026-12-23 (hyp)
TARGETS = {"basket": ("basket_75", ["handbag_0", "vase_1"]), "ceramic jar": ("pot_43", ["vase_0"]),
           "bird figurine": ("candle_79", [])}


def rows_of(rec: Path) -> dict:
    out = {}
    for r in csv.DictReader(open(rec / "frames.csv")):
        out[int(r["frame"])] = tuple(float(r[k]) for k in ("x", "y", "yaw", "z", "roll", "pitch"))
    return out


def intrinsics(rec: Path):
    c = json.loads((rec / "camera.json").read_text())
    return (c["fx"], c["fy"], c["cx"], c["cy"]), (c["width"], c["height"])


def read_depth(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p), dtype=np.float32) / 1000.0


def scan_cloud(trial: Path, voxel: float = 0.01, most: int = 450) -> np.ndarray:
    """One point per voxel of the exploration's depth frames (at most `most` of them, spread evenly), merged as it goes."""
    files = [(rec, p) for rec in sorted((trial / "shared").glob("explore_*_0*")) for p in sorted((rec / "depth").glob("*.png"))]
    files = [files[i] for i in np.unique(np.linspace(0, len(files) - 1, min(most, len(files))).astype(int))]
    info, cloud, new = {}, np.zeros((0, 3), np.float32), []

    def merge(parts):
        pts = np.concatenate(parts)
        _, i = np.unique(np.floor(pts / voxel).astype(np.int64) @ np.array([1, 100003, 100003 ** 2]), return_index=True)
        return pts[i]
    for n, (rec, p) in enumerate(files):
        if rec not in info:
            info[rec] = (*intrinsics(rec), rows_of(rec))
        K, (w, h), poses = info[rec]
        if int(p.stem) in poses:
            v, u = np.mgrid[0:h:4, 0:w:4]
            d = read_depth(p)[::4, ::4]
            ok = (d > 0.15) & (d < 5)
            new.append(camera_points_to_world(u[ok], v[ok], d[ok], poses[int(p.stem)], K).astype(np.float32))
        if new and (len(new) == 50 or n == len(files) - 1):
            cloud, new = merge([cloud, *new]), []
    return cloud


def render(cloud: np.ndarray, pose, K, size) -> np.ndarray:
    """Depth image of the cloud: nearest point per 2 x 2 px block, holes between points closed; coarser for near ones."""
    w, h = size
    u, v, d = world_points_to_camera(cloud, pose, K)
    ok = (d > 0.15) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, d = u[ok], v[ok], d[ok].astype(np.float32)
    out = np.full((h, w), np.inf, np.float32)
    for s, keep in ((2, d > 0), (8, d < 0.9)):
        z = np.full((h // s, w // s), np.inf, np.float32)
        np.minimum.at(z, ((v[keep] / s).astype(int).clip(0, h // s - 1), (u[keep] / s).astype(int).clip(0, w // s - 1)), d[keep])
        z = cv2.erode(np.where(np.isfinite(z), z, 1e6).astype(np.float32), np.ones((3, 3), np.uint8))
        out = np.minimum(out, cv2.resize(z, (w, h), interpolation=cv2.INTER_NEAREST))
    return np.where(out < 1e5, out, 0).astype(np.float32)


def run_main(argv: list[str]) -> dict:
    old = sys.argv
    sys.argv = ["verify_target.py", *argv]
    try:
        with contextlib.redirect_stdout(io.StringIO()) as s:
            rc = vt.main()
    finally:
        sys.argv = old
    v = json.loads(s.getvalue())
    return {"rc": rc, **{k: v.get(k) for k in ("found", "target_xyz", "deferred_xyz", "candidates", "not_found_why", "found_why")}}


def work(a) -> None:
    t0 = time.time()
    trial = Path(a.trial)
    i, n = (int(x) for x in a.shard.split("/"))
    T = np.asarray(json.loads(Path(a.alignment).read_text())["map_to_sim"], float)
    Ti = np.linalg.inv(T)
    to_map = lambda p: (Ti[:3, :3] @ np.asarray(p, float) + Ti[:3, 3])
    hyps = json.loads(Path(a.scene_graph).with_name(Path(a.scene_graph).stem + "_hypotheses.json").read_text())["hypotheses"]
    regions = {h["id"]: h["centroid"] for h in hyps if h["kind"] == "appeared"}
    cloud = scan_cloud(trial)
    print(f"scan: {len(cloud)} points, {time.time() - t0:.0f} s", flush=True)

    import yaml
    from object_fusion._dovsg_import import ensure_dovsg_importable
    cfg = yaml.safe_load((REPO / "configs/pipeline.yaml").read_text())
    ensure_dovsg_importable(cfg["external"]["scene_graph_generation_root"])
    graph = vt.load_graph(a.scene_graph)
    detector, embedder, mode = vt.load_models(cfg, graph[3])
    sp = vt.search_params(graph[3])
    cache, plain = {}, detector.detect

    class Cached:
        def detect(self, rgb):
            k = hash(rgb.tobytes())
            if k not in cache:
                cache[k] = plain(rgb)
            return cache[k]
    det = Cached()
    vt.load_graph = lambda p: graph
    vt.load_models = lambda c, s: (det, embedder, mode)
    views: dict = {}
    vt.load_views = lambda d, names: views[str(d)]

    names_text = {}
    for t, (_, guess) in TARGETS.items():
        cls = vt.candidate_classes(t, set(graph[0].values()))
        names_text[t] = embedder.embed_text(cls)

    out = {"regions": regions, "looks": [], "dets": [], "depth_check": []}

    def score(rgb, pose, depth, K, src, frame):
        """Every detection's place and its probability under each target's name (the best name need not be the target)."""
        for d in det.detect(rgb):
            p = localize([(pose, *vt.on_object(depth, (np.asarray(d.bbox, float), d.mask)))], K)
            if p is None:
                continue
            m = to_map(p)
            out["dets"].append({"src": src, "frame": frame, "xyz": m.round(3).tolist(), "range": float(np.hypot(p[0] - pose[0], p[1] - pose[1])),
                                "p": {t: float(target_probs(d.embedding[None], e, logit_scale=sp["logit_scale"], must_win=False)[0])
                                      for t, e in names_text.items()},
                                "win": {t: bool(target_probs(d.embedding[None], e, logit_scale=sp["logit_scale"])[0] > 0)
                                        for t, e in names_text.items()}})

    if a.dets_only:     # another layout: where every moved object stands is a region too (not all of them were detected)
        truth = json.loads((trial / "layout.json").read_text())
        regions = {**regions, **{f"true:{k}": [*truth["truth"][k], 0.2] for k in truth["moved"]}}
        out["regions"] = regions
    looks = [x for x in sorted((trial / "shared").glob("search_*")) if (x / "frames").is_dir()]
    for rec in looks[i::n]:
        K, size = intrinsics(rec)
        poses = rows_of(rec)
        fr = [f for f in sorted((rec / "frames").glob("*.jpg")) if int(f.stem) in poses and int(f.stem) % 20 == 0]
        views[str(rec)] = (K, size, {f.name: (poses[int(f.stem)], render(cloud, poses[int(f.stem)], K, size)) for f in fr})
        if (rec / "depth").is_dir():
            for p in sorted((rec / "depth").glob("*.png"))[::10]:
                if int(p.stem) in poses:
                    real, mine = read_depth(p), render(cloud, poses[int(p.stem)], K, size)
                    ok = (real > 0.3) & (real < 5) & (mine > 0)
                    e = np.abs(real - mine)[ok]
                    out["depth_check"].append([rec.name, p.stem, float(np.median(e)), float((e < 0.1).mean()),
                                               float(ok.sum() / max(((real > 0.3) & (real < 5)).sum(), 1))])
        saved = json.loads((rec / "verify.json").read_text()) if (rec / "verify.json").exists() else None
        for f in fr:
            score(np.asarray(Image.open(f).convert("RGB")), *views[str(rec)][2][f.name], K, rec.name, f.stem)
        if a.dets_only:
            views.pop(str(rec)); cache.clear()
            continue
        target = saved["target"] if saved else None
        for t, (_, guess) in TARGETS.items():
            base = ["--frames_dir", str(rec / "frames"), "--target", t, "--scene_graph", a.scene_graph, "--alignment", a.alignment,
                    "--max_frames", "32", "--target_nodes", *guess]
            reg = ";".join(",".join(map(str, c)) for c in regions.values())
            row = {"look": rec.name, "target": t, "own": t == target, "frames": len(fr), "old": run_main(base),
                   "new": run_main(base + ["--guessed", f"--regions={reg}"])}
            if t == target:
                row["saved"] = {k: saved.get(k) for k in ("found", "target_xyz", "candidates")}
            out["looks"].append(row)
        views.pop(str(rec)); cache.clear()
    print(f"looks done, {time.time() - t0:.0f} s", flush=True)

    ex = [(rec, p) for rec in sorted((trial / "shared").glob("explore_*_0*")) for p in sorted((rec / "depth").glob("*.png"))[::a.explore_stride]]
    info = {}
    for rec, p in ex[i::n]:
        if rec not in info:
            info[rec] = (intrinsics(rec)[0], rows_of(rec))
        K, poses = info[rec]
        jpg = rec / "frames" / (p.stem + ".jpg")
        if int(p.stem) in poses and jpg.exists():
            score(np.asarray(Image.open(jpg).convert("RGB")), poses[int(p.stem)], read_depth(p), K, rec.name, p.stem)
            cache.clear()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"shard_{i}.pkl").write_bytes(pickle.dumps(out))
    print(f"done, {time.time() - t0:.0f} s, {len(out['dets'])} detections", flush=True)


def report(a) -> None:
    S = [pickle.loads(p.read_bytes()) for p in sorted(Path(a.out).glob("shard_*.pkl"))]
    truth = json.loads((Path(a.trial) / "layout.json").read_text())["truth"]
    regions = S[0]["regions"]
    xy = lambda t: np.array(truth[TARGETS[t][0]])
    dist = lambda p, t: float(np.hypot(*(np.array(p[:2]) - xy(t))))
    dc = [r for s in S for r in s["depth_check"]]
    print(f"rendered against real depth, {len(dc)} frames: median error {100 * np.median([r[2] for r in dc]):.1f} cm, within 10 cm "
          f"{100 * np.mean([r[3] for r in dc]):.0f} %, covered {100 * np.mean([r[4] for r in dc]):.0f} %")
    looks = sorted((r for s in S for r in s["looks"]), key=lambda r: r["look"])
    hit = tot = 0
    for r in looks:
        if r["own"]:
            mine = [c["xyz"] for c in (r["old"]["candidates"] or [])] + [x for x in [r["old"]["target_xyz"]] if x]
            for c in (r["saved"]["candidates"] or []) + ([{"xyz": r["saved"]["target_xyz"]}] if r["saved"]["target_xyz"] else []):
                tot += 1
                hit += any(np.hypot(*(np.array(c["xyz"][:2]) - np.array(m[:2]))) < 0.3 for m in mine)
    print(f"old check replayed: {hit} of the {tot} places the looks wrote are found again within 0.3 m (every 20th frame only)")
    for which, rows in (("looks made for that target", [r for r in looks if r["own"]]), ("all looks, all three targets", looks)):
        print(f"\n## {which}")
        for t in TARGETS:
            rr = [r for r in rows if r["target"] == t]
            for k in ("old", "new"):
                ok = [r for r in rr if r[k]["found"] and dist(r[k]["target_xyz"], t) <= a.success_m]
                bad = [r for r in rr if r[k]["found"] and dist(r[k]["target_xyz"], t) > a.success_m]
                cand = sum(any(dist(c["xyz"], t) <= a.success_m for c in r[k]["candidates"] or []) for r in rr if not r[k]["found"])
                print(f"{t:14s} {k}: {len(rr):3d} looks, accepted right {len(ok)}, accepted wrong {len(bad)} "
                      f"{sorted({tuple(np.round(r[k]['target_xyz'][:2], 1).tolist()) for r in bad})[:6]}, target offered as candidate {cand}, "
                      f"deferred {sum(bool(r[k]['deferred_xyz']) for r in rr)}")
    dets = [d for s in S for d in s["dets"]]
    print("\n## name score at each region (within 0.3 m, height 0.5 m), frames within 3 m that detect something there")
    for src, sel in (("exploration, real depth", lambda d: d["src"].startswith("explore")), ("looks, rendered depth", lambda d: d["src"].startswith("search"))):
        print(f"\n{src}")
        for t in TARGETS:
            for g, c in regions.items():
                near = [d for d in dets if sel(d) and d["range"] <= 3 and np.hypot(d["xyz"][0] - c[0], d["xyz"][1] - c[1]) <= 0.3 and abs(d["xyz"][2] - c[2]) <= 0.5]
                best, win = {}, {}
                for d in near:
                    k = (d["src"], d["frame"])
                    best[k] = max(best.get(k, 0), d["p"][t])
                    win[k] = max(win.get(k, 0), d["p"][t] * d["win"][t])
                b, w = np.array(list(best.values()) or [0]), np.array(list(win.values()) or [0])
                print(f"  {t:14s} {g} {'<- target ' if dist(c, t) <= 0.35 else '          '} frames {len(best):3d}  >=0.5 {int((w >= .5).sum()):3d}  "
                      f">=0.3 {int((w >= .3).sum()):3d}  >=0.1 {int((b >= .1).sum()):3d}  best {b.max():.2f}  median {np.median(b):.3f}")

    sweep(a, S)


def sweep(a, S) -> None:
    dets, regions = [d for s in S for d in s["dets"]], S[0]["regions"]
    truth = json.loads((Path(a.trial) / "layout.json").read_text())["truth"]
    dist = lambda p, t: float(np.hypot(p[0] - truth[TARGETS[t][0]][0], p[1] - truth[TARGETS[t][0]][1]))
    print(f"recordings: {len({d['src'] for d in dets if d['src'].startswith('search')})} looks, "
          f"{len({d['src'] for d in dets if d['src'].startswith('explore')})} exploration; regions {', '.join(regions)}")
    print("\n## accepted at the right / a wrong region if the name scored at least this (2 frames of one recording, within 3 m)")
    for kind in ("search", "explore"):
        for t in TARGETS:
            line = []
            for th in (0.5, 0.4, 0.3, 0.2, 0.1):
                at: dict = {}
                for d in dets:
                    if d["src"].startswith(kind) and d["p"][t] >= th and d["range"] <= 3:
                        for g, c in regions.items():
                            if np.hypot(d["xyz"][0] - c[0], d["xyz"][1] - c[1]) <= 0.3 and abs(d["xyz"][2] - c[2]) <= 0.5:
                                at.setdefault((d["src"], g), set()).add(d["frame"])
                ok = [g for (_, g), f in at.items() if len(f) >= 2]
                line.append(f"{th}: {sum(dist(regions[g], t) <= 0.35 for g in ok)}/{sum(dist(regions[g], t) > 0.35 for g in ok)}")
            print(f"  {kind:8s}{t:14s} " + "  ".join(line))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trial"); p.add_argument("--scene_graph"); p.add_argument("--alignment"); p.add_argument("--out", required=True)
    p.add_argument("--dets_only", action="store_true", help="only the name scores (sweep), with the moved objects' true places as regions")
    p.add_argument("--explore_stride", type=int, default=1, help="every n-th exploration frame with depth")
    p.add_argument("--shard", default="0/1"); p.add_argument("--report", action="store_true"); p.add_argument("--success_m", type=float, default=0.5)
    a = p.parse_args()
    if a.report and a.dets_only:
        sweep(a, [pickle.loads(q.read_bytes()) for q in sorted(Path(a.out).glob("shard_*.pkl"))])
    else:
        report(a) if a.report else work(a)
