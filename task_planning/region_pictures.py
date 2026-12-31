"""Which appeared region looks like the target, from the pictures the change-detection visit already took of it.

The search reached the right region and could not confirm the target there: the detector gives an unusual thing no box or
no name (layouts h3cL1, h3eL2, 2026-12-30). A region's place is known without the detector, so its pictures can be cut
around it and compared with the target's name. The score orders the regions (planner.plan(region_scores=...)) and, when
high enough, confirms the region (scripts/sim_go_to.sh, SEARCH_REGION_VIEWS).

    python -m task_planning.region_pictures --scene_graph X_upd.pkl --dataset_dir data/processed/X_new --target "ceramic jar" --out scores.json
    -> {region id: probability of the target's name against the memory's class names}
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from task_planning.second_opinion import SecondOpinion

logger = logging.getLogger("region_pictures")


def intrinsics_of(points: np.ndarray) -> tuple[float, float, float, float]:
    """(fx, fy, cx, cy) of an (H, W, 3) camera-frame point map."""
    h, w = points.shape[:2]
    v, u = np.mgrid[:h, :w]
    ok = np.isfinite(points).all(-1) & (points[..., 2] > 0.3)
    z = points[ok][:, 2]
    fit = lambda a, b: np.linalg.lstsq(np.c_[a, np.ones(len(a))], b, rcond=None)[0]
    (fx, cx), (fy, cy) = fit(points[ok][:, 0] / z, u[ok]), fit(points[ok][:, 1] / z, v[ok])
    return float(fx), float(fy), float(cx), float(cy)


def window(centre, pose: np.ndarray, K, points: np.ndarray, size_m: float, near=0.6, far=3.5, tol=0.2, edge=10):
    """(distance, (x0, y0, x1, y1)) of a size_m window round centre (map frame) in a view, or None when the view does
    not show it: outside the picture, too near or far, or something in front of it. pose: camera to map (4x4)."""
    q = (np.asarray(centre, float) - pose[:3, 3]) @ pose[:3, :3]
    h, w = points.shape[:2]
    if not near < q[2] < far:
        return None
    u, v = K[0] * q[0] / q[2] + K[2], K[1] * q[1] / q[2] + K[3]
    if not (edge < u < w - edge and edge < v < h - edge):
        return None
    z = points[int(v) - 3:int(v) + 4, int(u) - 3:int(u) + 4, 2]
    z = z[np.isfinite(z) & (z > 0)]
    if not len(z) or abs(float(np.median(z)) - q[2]) > tol:
        return None
    k = size_m / 2 * K[0] / q[2]
    return float(q[2]), (max(0.0, u - k), max(0.0, v - k), min(float(w), u + k), min(float(h), v + k))


def region_views(dataset_dir: Path, regions: dict[str, dict], n: int = 10) -> dict[str, list]:
    """{id: [(distance, frame, window as shares of the picture), ...]}, the n nearest views that show each region.
    regions: {id: {"centroid", "extent"}} in the dataset's frame."""
    d = Path(dataset_dir)
    out, K = {i: [] for i in regions}, None
    for f in sorted((d / "poses").glob("*.txt")):
        pf = d / "point" / f"{f.stem}.npy"
        if not pf.exists():
            continue
        points, pose = np.load(pf), np.loadtxt(f).reshape(4, 4)
        K = K or intrinsics_of(points)
        h, w = points.shape[:2]
        for i, r in regions.items():
            got = window(r["centroid"], pose, K, points, max(0.5, 1.2 * max(r["extent"])))
            if got:
                x0, y0, x1, y1 = got[1]
                out[i].append((got[0], f.stem, (x0 / w, y0 / h, x1 / w, y1 / h)))
    return {i: sorted(v)[:n] for i, v in out.items()}


def score_regions(dataset_dir: Path, views: dict[str, list], judge, top: int = 3) -> dict[str, float]:
    """{id: mean of its top best views' probabilities} (0 for a region no view shows). judge(rgb, windows) -> probabilities."""
    from PIL import Image

    out = {}
    for i, vs in views.items():
        p = []
        for _, name, (x0, y0, x1, y1) in vs:
            rgb = np.asarray(Image.open(Path(dataset_dir) / "rgb" / f"{name}.jpg").convert("RGB"))
            h, w = rgb.shape[:2]
            p.append(float(judge(rgb, [(int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))])[0]))
        out[i] = round(float(np.mean(sorted(p)[-top:])), 4) if p else 0.0
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene_graph", type=Path, required=True)
    ap.add_argument("--dataset_dir", type=Path, required=True, help="the visit the regions come from (rgb, point, poses)")
    ap.add_argument("--target", required=True, nargs="+", help="several: one line of scores each (tests)")
    ap.add_argument("--model", default="hf-hub:apple/DFN5B-CLIP-ViT-H-14-378")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    import yaml

    from object_fusion._dovsg_import import ensure_dovsg_importable
    repo = Path(__file__).resolve().parents[1]
    ensure_dovsg_importable(yaml.safe_load((repo / "configs" / "pipeline.yaml").read_text())["external"]["scene_graph_generation_root"])
    from scripts.verify_target import candidate_classes, load_graph
    from task_planning.hypothesis_memory import load_hypotheses

    regions = {h["id"]: h for h in load_hypotheses(args.scene_graph, kinds=("appeared",))}
    names = set(load_graph(str(args.scene_graph))[0].values())
    views = region_views(args.dataset_dir, regions)
    scores, judge = {}, None
    for t in args.target:
        judge = SecondOpinion(args.model, candidate_classes(t, names))
        scores = score_regions(args.dataset_dir, views, judge)
        print(t, json.dumps(scores), flush=True)
        judge.model = None
    if args.out:
        args.out.write_text(json.dumps(scores))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
