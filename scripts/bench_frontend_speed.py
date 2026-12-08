"""Inference speed of the perception front ends, per frame, on one GPU: YOLOE-only vs Mask2Former + NOVIC/CLIP.

The detection validation report credited Mask2Former panoptic with the fastest pipeline (61 min for 8 Replica scenes
vs 89.6 with the YOLOE union and 301.6 with YOLOE alone). Most of that came from what happens after detection: the
pipeline embeds every detection's crop with NOVIC's CLIP (DFN5B ViT-H-14 @ 378 px), so fewer, cleaner masks mean
less CLIP work and less fusion. So each front end is timed as the work it does per frame up to "masks + names +
embeddings", not just its detector:

  yoloe_pf        YOLOE-26x-seg-pf forward (BGR, retina masks) + per-detection label, top-k scores and YOLOE
                  embedding (perception/detection/yoloe_pf_embedder.py)                     -> everything, 1 model
  yoloe_pf+track  the same + BoT-SORT
  yoloe_plain     YOLOE-26x-seg-pf model.predict alone (no embedding hooks): the hook overhead is the difference
  m2f+track       the pipeline's own Mask2Former front end (perception/detection/panoptic_detector.py,
                  configs/pipeline.yaml default: Swin-L ADE20K panoptic, thing masks, BoT-SORT, no YOLOE union)
  m2f+track+clip  m2f+track + NOVIC's CLIP embedding of every detection's padded box crop (what the pipeline embeds)
  clip_on_yoloe   NOVIC CLIP on YOLOE's detections: the cost the old YOLOE+CLIP pipeline paid on top of yoloe_plain

Every stage is synchronised (torch.cuda.synchronize) and timed per frame after --warmup frames; reported as mean /
median / p90 ms, frames per second, detections per frame and peak GPU memory. Same frames for every method
(data/raw/replica_<scene>, 640 px, brightness correction), one method at a time on an otherwise idle GPU.

NOVIC's beam-search name decoding is left out of every row: the pipeline decodes once per object at track end,
not per frame (and the YOLOE front end needs no decoder at all).

    HF_HUB_OFFLINE=1 python scripts/bench_frontend_speed.py --scene room_0 --gpu 1 --frames 100
      -> results/yoloe_only/speed_<scene>.json / .md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def timed(fn, frames, warmup, torch):
    out, times, counts = None, [], []
    for i, f in enumerate(frames):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn(f)
        torch.cuda.synchronize()
        if i >= warmup:
            times.append(time.perf_counter() - t0)
            counts.append(out if isinstance(out, int) else 0)
    t = np.array(times) * 1000
    return {"mean_ms": float(t.mean()), "median_ms": float(np.median(t)), "p90_ms": float(np.percentile(t, 90)),
            "fps": float(1000 / t.mean()), "detections_per_frame": float(np.mean(counts)), "frames": len(t)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default="room_0")
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--weights", default="/home/ravindu/SceneGraphNav/external/Scene-Graph-Generation/yoloe-26x-seg-pf.pt")
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--img_sizes", type=int, nargs="+", default=[1024, 640])
    ap.add_argument("--methods", nargs="+",
                    default=["yoloe_plain", "yoloe_pf", "yoloe_pf+track", "clip_on_yoloe", "m2f+track", "m2f+track+clip"])
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    import torch
    from object_fusion._dovsg_import import ensure_dovsg_importable
    from scripts.eval_frontend_variants import embed_detections, final_config, load_frames
    cfg = final_config()
    ensure_dovsg_importable(cfg["external"]["scene_graph_generation_root"])
    frames, _ = load_frames(args.scene, cfg["detection"].get("enhance"))
    frames = frames[: args.frames + args.warmup]
    res = {"scene": args.scene, "gpu": torch.cuda.get_device_name(0), "frame_size": list(frames[0]["rgb"].shape[:2]),
           "settings": vars(args), "methods": {}}
    peak = lambda: torch.cuda.max_memory_allocated() / 2**20  # noqa: E731

    novic = None

    def get_novic():
        nonlocal novic
        if novic is None:
            from semantic_decoding.novic.novic_decoder import NOVICDecoder
            sem = cfg["semantic_decoding"]
            novic = NOVICDecoder(novic_dir=sem["novic_dir"], checkpoint_path=sem["novic_checkpoint"],
                                 gencfg=sem["gencfg"], device="cuda", embedding_batch_size=16)
        return novic

    def as_d(masks, boxes):
        return {"masks": masks, "boxes": boxes}

    for method in args.methods:
        sizes = args.img_sizes if method.startswith(("yoloe", "clip_on")) else [None]
        for size in sizes:
            key = method if size is None else f"{method}@{size}"
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            if method == "yoloe_plain" or method == "clip_on_yoloe":
                from ultralytics import YOLOE
                m = YOLOE(args.weights)

                def predict(f, m=m, size=size):
                    return m.predict(np.ascontiguousarray(f["rgb"][..., ::-1]), conf=args.conf, imgsz=size,
                                     device="cuda", retina_masks=True, verbose=False)[0]
                if method == "yoloe_plain":
                    fn = lambda f: len(predict(f).boxes)  # noqa: E731
                else:
                    nv = get_novic()

                    def fn(f):
                        r = predict(f)
                        if r.masks is None:
                            return 0
                        embed_detections(nv, f, as_d(r.masks.data.cpu().numpy() > 0.5, r.boxes.xyxy.cpu().numpy()), cfg)
                        return len(r.boxes)
            elif method.startswith("yoloe_pf"):
                from perception.detection.yoloe_pf_embedder import YOLOEPromptFree, YOLOETracker
                det = YOLOEPromptFree(args.weights, None, args.conf, 0.5, size, "cuda",
                                      projection_cache=str(REPO_ROOT / "data" / "cache" / (Path(args.weights).stem + ".textproj.npz")))
                trk = YOLOETracker("botsort.yaml") if method.endswith("+track") else None

                def fn(f, det=det, trk=trk):
                    d = det.detect(f["rgb"])
                    if trk is not None:
                        d = trk.update(d, f["rgb"])
                    return len(d)
            elif method in ("m2f+track", "m2f+track+clip"):
                from perception.detection.panoptic_detector import from_config
                dcfg = dict(cfg["detection"], backend="panoptic", device="cuda")
                dcfg["panoptic"] = dict(dcfg.get("panoptic", {}), yoloe_union=dict(enabled=False))
                m2f = from_config(dcfg)
                nv = get_novic() if method.endswith("+clip") else None

                def fn(f, m2f=m2f, nv=nv):
                    d = m2f.track(f["rgb"])
                    if nv is not None and d:
                        embed_detections(nv, f, as_d(np.stack([x.mask for x in d]), np.stack([x.bbox for x in d])), cfg)
                    return len(d)
            else:
                raise SystemExit(f"unknown method {method}")
            r = timed(fn, frames, args.warmup, torch)
            r["peak_gpu_mib"] = peak()
            res["methods"][key] = r
            print(f"{key:22s} {r['mean_ms']:7.1f} ms  (median {r['median_ms']:.1f}, p90 {r['p90_ms']:.1f})  "
                  f"{r['fps']:5.1f} fps  {r['detections_per_frame']:.1f} det/frame  peak {r['peak_gpu_mib']:.0f} MiB", flush=True)
            fn = m = det = m2f = trk = None                              # noqa: F841  free this method's model
            if novic is not None:                                         # and NOVIC, so peaks don't carry it over
                novic.close()
                novic = None
            torch.cuda.empty_cache()
    out = REPO_ROOT / "results" / "yoloe_only" / f"speed_{args.scene}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    L = [f"# Front-end speed, {args.scene} ({res['gpu']}, frames {res['frame_size'][1]}x{res['frame_size'][0]}, "
         f"{args.frames} timed after {args.warmup} warm-up)", "",
         "| Front end | Mean ms/frame | Median | p90 | FPS | Det/frame | Peak GPU MiB |", "|---|---|---|---|---|---|---|"]
    for k, r in res["methods"].items():
        L.append(f"| {k} | {r['mean_ms']:.1f} | {r['median_ms']:.1f} | {r['p90_ms']:.1f} | {r['fps']:.1f} | "
                 f"{r['detections_per_frame']:.1f} | {r['peak_gpu_mib']:.0f} |")
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
