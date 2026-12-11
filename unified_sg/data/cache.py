"""Per-episode detection cache for the track head (M2).

For every sampled frame: camera pose, quarter-resolution depth; for every detection (ground-truth masks for now):
ground-truth object id and class, tokens, 3D geometry (centroid, extent, 32-point shape, 256 dense points),
quarter-resolution mask and box, depth validity. Saved as one npz per episode and backbone.

python -m unified_sg.data.cache --episodes living_room_s0_ep000 ... --stride 3 --img_size 672 --backbone ra
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import json

from unified_sg.data.dynamic_scenes import DEFAULT_ROOT
from unified_sg.data.sources import file_name, open_episode
from unified_sg import gpu_ops
from unified_sg.encoder import SceneEncoder
from unified_sg.geometry import backproject, fps, object_geometry

Q = 4                     # masks and depth are stored at 1/Q resolution
N_DENSE = 256


def quarter_depth(depth: np.ndarray) -> np.ndarray:
    """Min of valid depth over each QxQ block (the nearest surface, for occlusion tests); 0 = none."""
    H, W = depth.shape
    d = depth[: H // Q * Q, : W // Q * Q].reshape(H // Q, Q, W // Q, Q).transpose(0, 2, 1, 3).reshape(H // Q, W // Q, -1)
    d = np.where(d > 0, d, np.inf).min(-1)
    return np.where(np.isfinite(d), d, 0).astype(np.float16)


FMAP_G = 21              # pooled feature map kept per frame for the presence check (fmap_path)


def fmap_path(cache_file) -> Path:
    return Path(str(cache_file).replace(".npz", "_fmap.npy"))


def pooled_fmap(ff) -> np.ndarray:
    """[G, G, d] float16: the frame's feature map average-pooled to FMAP_G x FMAP_G (covers the whole image)."""
    f = torch.nn.functional.adaptive_avg_pool2d(ff.fmap.permute(2, 0, 1)[None], FMAP_G)[0]
    return f.permute(1, 2, 0).half().cpu().numpy()


def build(enc: SceneEncoder, ep: Episode, stride: int, out: Path, min_px: int = 300):
    rng = np.random.default_rng(0)
    fmaps = []
    F = {k: [] for k in ["frame", "pose", "depth_q", "pass"]}
    D = {k: [] for k in ["det_frame", "obj", "cls", "mask_mean", "grid", "grid_cov", "surround", "text", "appearance",
                         "centroid", "extent", "shape", "dense", "mask_q", "box_q", "n_px", "depth_valid"]}
    for fi, f in enumerate(range(0, ep.n_frames, stride)):
        depth, c2w, nodes = ep.depth(f), ep.pose(f), ep.nodes(f)
        F["frame"].append(f); F["pose"].append(c2w.astype(np.float32)); F["depth_q"].append(quarter_depth(depth))
        F["pass"].append(ep.pass_of(f))
        ff = enc.features(ep.rgb(f))
        fmaps.append(pooled_fmap(ff))
        ids, masks = ep.object_masks(f, min_px=min_px)
        if len(ids) == 0:
            continue
        if gpu_ops.DEVICE.type == "cuda":           # lifting + farthest-point sampling of all objects on the GPU
            geo = gpu_ops.lift_objects(depth, ep.K, c2w, masks, rng, N_DENSE)
        else:
            geo = [object_geometry(depth, ep.K, c2w, m, rng, shape=False) for m in masks]   # 32-point shape = dense[:32]
        keep = np.array([g is not None for g in geo])
        if not keep.any():
            continue
        ids, masks, geo = ids[keep], masks[keep], [g for g in geo if g is not None]
        tok = enc.object_tokens(ff, masks)
        for k in ["mask_mean", "grid", "grid_cov", "surround", "text", "appearance"]:
            if tok[k] is not None:
                D[k].append(tok[k].float().cpu().numpy().astype(np.float16))
        mq = masks[:, : ep.H // Q * Q, : ep.W // Q * Q].reshape(len(ids), ep.H // Q, Q, ep.W // Q, Q).mean((2, 4)) >= 0.5
        if gpu_ops.DEVICE.type == "cuda":
            dense = [g["dense"] for g in geo]
        else:
            clouds = []
            for m in masks:
                p = backproject(depth, ep.K, c2w, m)
                clouds.append(p[rng.choice(len(p), min(len(p), 4096), replace=False)])
            dense = gpu_ops.fps_batch(clouds, N_DENSE, rng)
        boxes = tok["boxes"].cpu().numpy()
        n_px = masks.reshape(len(ids), -1).sum(1)
        n_dv = (masks & (depth > 0)[None]).reshape(len(ids), -1).sum(1)
        for i, (o, m, g) in enumerate(zip(ids, masks, geo)):
            D["det_frame"].append(fi); D["obj"].append(o); D["cls"].append(nodes[o]["class"])
            D["centroid"].append(g["centroid"]); D["extent"].append(g["extent"]); D["shape"].append(dense[i][:32].astype(np.float32))
            D["dense"].append(dense[i].astype(np.float32))
            D["mask_q"].append(np.packbits(mq[i]))
            D["box_q"].append(boxes[i].astype(np.float32) / Q)
            D["n_px"].append(int(n_px[i])); D["depth_valid"].append(float(n_dv[i] / max(n_px[i], 1)))
    out_d = {k: np.stack(v) if k in ("pose", "depth_q") else np.asarray(v) for k, v in F.items()}
    for k, v in D.items():
        if v:
            out_d[k] = np.concatenate(v) if k in ("mask_mean", "grid", "grid_cov", "surround", "text", "appearance") \
                else np.asarray(v)
    out_d.update(K=ep.K.astype(np.float32), H=ep.H, W=ep.W, Q=Q, stride=stride, events_json=json.dumps(ep.events),
                 episode=ep.name,
                 mask_q_shape=np.array([ep.H // Q, ep.W // Q]))
    np.savez_compressed(out, **out_d)
    np.save(fmap_path(out), np.stack(fmaps))
    return out_d


def build_fmaps(enc: SceneEncoder, ep, cache_file: Path):
    """Pooled feature maps for the frames of an existing cache (caches built before the presence check)."""
    frames = np.load(cache_file)["frame"]
    np.save(fmap_path(cache_file), np.stack([pooled_fmap(enc.features(ep.rgb(int(f)))) for f in frames]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--episodes", nargs="+", required=True)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--img_size", type=int, default=672)
    ap.add_argument("--backbone", default="ra")
    ap.add_argument("--out", default="outputs/unified_sg/cache")
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--fmaps_only", action="store_true", help="add pooled feature maps to existing caches")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    enc = SceneEncoder(img_size=a.img_size, half=True, backbone=a.backbone)
    tag = "ra" if a.backbone == "ra" else Path(a.backbone).name.split("-pretrain")[0]
    for e in a.episodes:
        dst = out / f"{file_name(e)}_{tag}_{a.img_size}_s{a.stride}.npz"
        if a.fmaps_only:
            if dst.exists() and not fmap_path(dst).exists():
                try:
                    build_fmaps(enc, open_episode(e), dst); print(e, "fmaps", flush=True)
                except Exception as ex:
                    print(e, "FAILED", repr(ex), flush=True)
            continue
        if a.skip_existing and dst.exists():
            continue
        try:
            ep = open_episode(e)
            d = build(enc, ep, a.stride, dst)
        except Exception as ex:                     # one bad capture must not stop a long batch
            print(e, "FAILED", repr(ex), flush=True)
            continue
        print(e, len(d["frame"]), "frames", len(d["obj"]), "detections", len(np.unique(d["obj"])), "objects", flush=True)


if __name__ == "__main__":
    main()
