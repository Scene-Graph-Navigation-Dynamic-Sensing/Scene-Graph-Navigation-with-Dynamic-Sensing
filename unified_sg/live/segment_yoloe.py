"""YOLOE-26L prompt-free + box-prompted SAM2 masks for a prepared video (the repository's live front end, same settings:
confidence 0.30, imgsz 640, near-duplicate removal; SAM2 hiera-large refines each YOLOE box; YOLOE's mask is kept when
SAM2 returns nothing). Writes masks_yoloe_sam2.npz (same format as video.py's masks.npz) and per-stage timings.

The segmenter and SAM2 come from the existing checkouts (imported read only). Run in the `scene_graph` env:
python -m unified_sg.live.segment_yoloe outputs/unified_sg/video/test_mp4
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

MALSHAN = Path.home() / "Malshan/Scene-Graph-Navigation-Piumal"
SGG = Path.home() / "Malshan/Scene-Graph-Navigation-with-Dynamic-Sensing/external"
SAM2_SRC = SGG / "DovSG/third_party/segment-anything-2"
SAM2_CKPT = SGG / "Scene-Graph-Generation/checkpoints/segment-anything-2/sam2_hiera_large.pt"
YOLOE = "/home/ravindu/rashmika/Novic/YoloE-26/yoloe-26l-seg-pf.pt"
DROP_WORDS = ("wall", "floor", "ceiling")     # display labels only; the segmenter already drops huge masks


def main(path: str, use_sam: bool = True, stride: int = 1):
    """path: a prepared video directory, or det:<dynamic_scenes episode> (its RGB frames; every STRIDE-th frame,
    masks written to outputs/unified_sg/det/<episode>/ with the source frame index)."""
    sys.path.insert(0, str(MALSHAN)); sys.path.insert(0, str(SAM2_SRC))
    from perception.segmentation.yoloe_pf import YOLOEPromptFreeSegmenter
    if path.startswith("det:"):
        from unified_sg.data.sources import DetEpisode
        ep = DetEpisode(path[4:].split("@")[0])
        ep.path.mkdir(parents=True, exist_ok=True)
        frames = list(range(0, ep.n_frames, stride))
    else:
        from unified_sg.live.video import VideoEpisode
        ep = VideoEpisode(path)
        frames = list(range(ep.n_frames))
    seg = YOLOEPromptFreeSegmenter(YOLOE, "cuda", confidence=0.30)
    sam = None
    if use_sam:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        sam = SAM2ImagePredictor(build_sam2("sam2_hiera_l.yaml", str(SAM2_CKPT), device="cuda"))
    F, B, L, S = [], [], [], []
    t_det, t_sam = [], []
    for i in frames:
        bgr = cv2.cvtColor(ep.rgb(i), cv2.COLOR_RGB2BGR)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        dets = seg.segment(bgr, cpu_masks=False)
        torch.cuda.synchronize(); t1 = time.perf_counter()
        masks = seg.last_gpu_masks
        if sam is not None and masks is not None and len(dets):
            with torch.inference_mode():
                sam.set_image(ep.rgb(i))
                m, _, _ = sam.predict(box=np.array([d.bbox for d in dets], np.float32), multimask_output=False)
            ref = torch.from_numpy(np.asarray(m).reshape(len(dets), ep.H, ep.W) > 0).to(masks.device)
            empty = ref.flatten(1).sum(1) < 20
            ref[empty] = masks[empty]
            masks = ref
        torch.cuda.synchronize(); t2 = time.perf_counter()
        t_det.append(t1 - t0); t_sam.append(t2 - t1)
        if masks is not None:
            mk = masks.cpu().numpy()
            for d, m in zip(dets, mk):
                if m.sum() < 30 or any(w in d.label.lower() for w in DROP_WORDS):
                    continue
                F.append(i); B.append(np.packbits(m.ravel())); L.append(d.label); S.append(float(d.confidence))
        if len(t_det) % 50 == 1:
            print(f"[yoloe+sam2] {i}/{ep.n_frames} {len(F)} masks  yoloe {1e3 * np.mean(t_det):.0f} ms  "
                  f"sam2 {1e3 * np.mean(t_sam):.0f} ms", flush=True)
    tag = "yoloe_sam2" if use_sam else "yoloe"
    np.savez_compressed(ep.path / f"masks_{tag}.npz", frame=np.array(F), bits=np.stack(B), label=np.array(L),
                        score=np.array(S, np.float32))
    tm = dict(yoloe_ms=1e3 * float(np.mean(t_det[5:])), sam2_ms=1e3 * float(np.mean(t_sam[5:])),
              masks_per_frame=len(F) / len(frames))
    json.dump(tm, open(ep.path / f"timing_{tag}.json", "w"), indent=1)
    print(f"[yoloe+sam2] done: {json.dumps(tm)}", flush=True)


if __name__ == "__main__":
    st = int(sys.argv[sys.argv.index("--stride") + 1]) if "--stride" in sys.argv else 1
    main(sys.argv[1], use_sam="--no_sam" not in sys.argv, stride=st)
