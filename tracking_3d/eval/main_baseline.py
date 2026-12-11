"""The repository's own tracking (BoT-SORT -> DoVSG InstanceFusion, track level, streamed -> in-session change
monitor) on the same sequences, frames and detections as tracking_3d, scored with the same metrics.

Inputs per detection are the ones our tracker gets: the episode's ground-truth instance masks (the cache's rows),
full-resolution depth and poses, and the cached SigLIP crop embedding in place of NOVIC's CLIP (both are CLIP-style
image embeddings; NOVIC is not needed for matching, only for names). Boxes come from the masks, confidence 0.9.
The repository's code (object_fusion/, dynamic_updates/in_session/) is imported from MAIN_ROOT (default: this
repository); nothing in it is changed.

Identity of a detection = the fused object that holds it at the end of the run (objects carry every merged
detection's (image_name, mask_idx)), i.e. the map main builds, in hindsight. Detections that fusion drops get an id of
their own. "botsort" scores BoT-SORT's track ids alone.

Run in the pipeline's environment (scene_graph), from the repository root (3RScan needs plyfile on the path):
  python -m tracking_3d.eval.main_baseline <sequences...> --out outputs/tracking_3d/main/<variant>__<seq>.json
  MAIN_EMB=novic ...   main's own NOVIC CLIP crop embedder instead of the cached SigLIP embedding
  --tracker configs/trackers/botsort_sparse_frames.yaml   main's BoT-SORT settings for sparsely sampled frames
Each run also writes <out>_pred.npz (per-detection ids, which ones fusion kept) for eval/compare_main.py.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

from pathlib import Path

MAIN_ROOT = os.environ.get("MAIN_ROOT", str(Path(__file__).resolve().parents[2]))
CACHE = os.environ.get("TRACKING_3D_CACHE", "outputs/unified_sg/cache")
_NOVIC = None
SAVE_TO = None
EMB = os.environ.get("MAIN_EMB", "siglip")   # "siglip" (cached) or "novic" (main's own CLIP crop embedder)


def main_cfg() -> dict:
    import yaml
    return yaml.safe_load(open(f"{MAIN_ROOT}/configs/pipeline.yaml"))


def load_cache(name: str):
    from ..data.cache import find
    path = find(CACHE, name)
    z = np.load(path)
    sig = np.load(path.replace(".npz", "_siglip.npy")).astype(np.float32)
    ev = json.loads(str(z["events_json"])) if "events_json" in z.files else None
    return SimpleNamespace(path=path, frames=z["frame"], det_frame=z["det_frame"], obj=z["obj"], sig=sig, events=ev)


def make_vd(points_sample: np.ndarray, res: float, n_frames: int):
    from dovsg.memory.view_dataset import Bounds, ViewDataset
    lo = points_sample.min(0) - 0.5
    hi = points_sample.max(0) + 0.5
    vd = ViewDataset.__new__(ViewDataset)
    vd.resolution = res
    vd.bounds = Bounds.from_arr(np.stack([lo, hi], axis=1))
    vd.voxel_num = np.ceil((hi - lo) / res).astype(np.int64)
    assert np.prod(vd.voxel_num.astype(float)) < 2 ** 31, vd.voxel_num
    vd.names = [f"{i:06d}" for i in range(n_frames)]
    vd.append_length_log = [n_frames]
    vd.pixel_index_mappings, vd.pixel_index_masks = [], []
    vd.indexes_colors_mapping_dict = {}
    return vd


def world_points(depth, K, c2w):
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    z = depth.astype(np.float64)
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    cam = np.stack([x, y, z], -1)
    return cam @ c2w[:3, :3].T + c2w[:3, 3], cam


def botsort(cfg_name: str):
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml
    path = cfg_name if os.path.isabs(cfg_name) else (f"{MAIN_ROOT}/{cfg_name}" if "/" in cfg_name else check_yaml(cfg_name))
    return BOTSORT(args=IterableSimpleNamespace(**YAML.load(path)))


def run_episode(name: str, tracker_cfg: str, monitor_on: bool, max_side: int):
    sys.path.insert(0, MAIN_ROOT)
    cfg = main_cfg()
    from object_fusion._dovsg_import import ensure_dovsg_importable
    ensure_dovsg_importable(cfg["external"]["scene_graph_generation_root"])
    from object_fusion.instance_fusion import build_instance_fusion_class
    from object_fusion.streaming import prepare_native_libraries
    from dynamic_updates.in_session.monitor import SessionChangeMonitor, edge_free_mask
    from ultralytics.engine.results import Boxes
    from ..data.sources import open_episode
    import cv2

    t0 = time.perf_counter()
    C = load_cache(name)
    ep = open_episode(name)
    frames = [int(f) for f in C.frames]
    n = len(frames)
    s = min(1.0, max_side / max(ep.W, ep.H))          # main processes frames at a reduced size too
    W, H = int(round(ep.W * s)), int(round(ep.H * s))
    K = ep.K.astype(np.float64).copy()
    K[:2] *= s

    def frame_data(fi):
        f = frames[fi]
        depth = ep.depth(f).astype(np.float32)
        rgb = ep.rgb(f)
        if s != 1.0:
            depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)
            rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
        return f, depth, rgb, ep.pose(f).astype(np.float64)

    # bounds from a coarse pass over all frames
    samp = []
    for fi in range(0, n, max(1, n // 60)):
        f, depth, _, c2w = frame_data(fi)
        P, _ = world_points(depth[::8, ::8], K / np.array([[8], [8], [1]]), c2w)
        P = P[depth[::8, ::8] > 0]
        samp.append(P)
    vd = make_vd(np.concatenate(samp), cfg["object_fusion"]["voxel_resolution"], n)

    fcfg = cfg["object_fusion"]
    InstanceFusion = build_instance_fusion_class(cfg["external"]["scene_graph_generation_root"])
    fusion = InstanceFusion(downsample_voxel_size=fcfg["downsample_voxel_size"], spatial_weight=fcfg["spatial_weight"],
                            vis_weight=fcfg["vis_weight"], sim_threshold=fcfg["sim_threshold"])
    fusion.mask_erode_px = int(fcfg.get("mask_erode_px", 0))
    fusion.min_merge_cosine = float(fcfg.get("min_merge_cosine", 0.0))
    fusion.rematch_min_containment = fcfg.get("rematch_min_containment")
    fusion.track_split_cosine = float(fcfg.get("track_split_cosine", 0.0))
    fusion.small_merge_ratio = float(fcfg.get("small_merge_ratio", 0.0))
    tv = dict(fcfg.get("track_validation") or {})
    if EMB != "novic":
        tv.pop("stuff_probe", None)      # trained on NOVIC's 1024-d CLIP; GT masks hold no floor/wall "stuff" anyway
    fusion.track_validation = tv
    fusion.small_merge_cosine = float(fcfg.get("small_merge_cosine", 0.9))
    for key in ("mask_conf_threshold", "max_bbox_area_ratio", "mask_area_threshold", "min_points_threshold"):
        if key in fcfg:
            setattr(fusion, key, type(getattr(fusion, key))(fcfg[key]))

    sem = cfg["semantic_decoding"]
    if EMB == "novic":                                    # main's own crop embedder (CLIP inside NOVIC)
        global _NOVIC
        from semantic_decoding.novic.crop_utils import extract_crop
        from semantic_decoding.novic.novic_decoder import NOVICDecoder
        if _NOVIC is None:
            _NOVIC = NOVICDecoder(novic_dir=sem["novic_dir"], checkpoint_path=sem["novic_checkpoint"],
                                  gencfg=sem["gencfg"], guide_targets=sem["guide_targets"], device="cuda",
                                  embedding_batch_size=sem.get("embedding_batch_size", 8))
        novic = _NOVIC

    store = {}           # fi -> frame dict for the monitor (kept only while needed)

    class Frames:
        times_s = np.arange(n) * 0.1

        def load(self, i):
            return store[i]

        def load_rgb(self, i):
            return store[i]["rgb"]

    mon = None
    if monitor_on:
        sc = {k: v for k, v in (cfg.get("session_changes") or {}).items() if k != "enabled"}
        mon = SessionChangeMonitor(sc, frames=Frames())

    def prepare():
        fusion.start_new_scan(vd)
        fusion.start_stream(vd, decode_fn=None, track_end_frames=fcfg.get("track_end_frames", 10),
                            min_merge_overlap=fcfg.get("min_merge_overlap", 0.3))
        if mon is not None:
            mon.start(fusion, vd)

    trk = botsort(tracker_cfg)
    rows_of = [np.nonzero(C.det_frame == fi)[0] for fi in range(n)]
    bot_id = np.full(len(C.obj), -1)
    kept_rows = {}                       # (fi, mask_idx) -> cache row
    lifted = np.zeros(len(C.obj), bool)
    n_in = 0
    prepare_native_libraries()

    # one frame at a time: detections -> fusion.add_frame -> monitor (as StreamingFusion._fusion_loop does)
    prepare()
    stream_events = []
    for fi in range(n):
        f, depth, rgb, c2w = frame_data(fi)
        P, cam = world_points(depth, K, c2w)
        valid = depth > 0
        inside = valid & ((P - vd.bounds.lower_bound) >= 0).all(-1) & ((vd.bounds.higher_bound - P) >= 0).all(-1)
        pim = -np.ones((H, W), np.int32)
        pim[inside] = vd.point_to_index(P[inside])
        u, inv = np.unique(pim[inside], return_inverse=True)       # voxel colours (main builds them up front)
        col = np.zeros((len(u), 3)); np.add.at(col, inv, rgb[inside] / 255.0)
        col /= np.bincount(inv, minlength=len(u))[:, None]
        vd.indexes_colors_mapping_dict.update(zip(u.tolist(), col))
        rows = rows_of[fi]
        boxes = np.zeros((0, 4)); masks = np.zeros((0, H, W), bool); tids = np.zeros(0, int)
        if len(rows):
            ids, full = ep.object_masks(f, min_px=300)
            idx = {int(o): k for k, o in enumerate(ids)}
            ms = []
            for r in rows:
                m = full[idx[int(C.obj[r])]]
                if s != 1.0:
                    m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
                ms.append(m)
            masks = np.stack(ms)
            bx = []
            for m in masks:
                yy, xx = np.nonzero(m)
                bx.append([xx.min(), yy.min(), xx.max() + 1, yy.max() + 1] if len(xx) else [0, 0, 1, 1])
            boxes = np.array(bx, float)
            data = np.concatenate([boxes, np.full((len(rows), 1), 0.9), np.zeros((len(rows), 1))], 1)
            out = trk.update(Boxes(data, (H, W)), np.ascontiguousarray(rgb[..., ::-1]))
            tids = np.full(len(rows), -1)
            for o in out:                                   # x1 y1 x2 y2 id score cls idx
                tids[int(o[-1])] = int(o[4])
            bot_id[rows] = tids
            # fusion's own filters, to map its mask_idx back to our rows
            area = masks.reshape(len(rows), -1).sum(1)
            keep = [i for i in range(len(rows)) if area[i] >= max(fusion.mask_area_threshold, 10)
                    and area[i] <= fusion.max_bbox_area_ratio * H * W and 0.9 >= fusion.mask_conf_threshold]
            for k, i in enumerate(keep):
                kept_rows[(vd.names[fi], k)] = int(rows[i])
            n_in += len(rows)
        if mon is not None:
            vmask = edge_free_mask(depth.astype(np.float64), valid, mon.cfg["edge_rel"], mon.cfg["edge_k"])
            store[fi] = {"rgb": rgb.astype(np.float32) / 255.0, "depth": depth.astype(np.float64), "valid": vmask,
                         "pose": c2w, "intrinsic": K}
        if EMB == "novic" and len(rows):
            crops = [extract_crop(rgb, boxes[i], masks[i], mode=sem["crop_mode"], padding_px=sem["crop_padding_px"],
                                  padding_frac=sem.get("crop_padding_frac")) for i in range(len(rows))]
            emb = np.asarray(novic.embed_crops(crops), np.float32)
        elif EMB == "novic":
            emb = np.zeros((0, 1024), np.float32)
        else:
            emb = C.sig[rows] if len(rows) else np.zeros((0, C.sig.shape[1]), np.float32)
        dets = fusion.build_detection_list_from_frame(boxes=boxes, masks=masks, confs=np.full(len(rows), 0.9),
                                                      embeddings=emb, pixel_indexes=pim, pixel_indexes_mask=inside,
                                                      image_name=vd.names[fi], track_ids=tids)
        for d in dets:                                   # detections that became 3D detections in fusion
            r = kept_rows.get((vd.names[fi], int(d["mask_idx"][0])))
            if r is not None:
                lifted[r] = True
        fusion.add_frame(fi, dets)
        if mon is not None:
            stream_events += mon.on_frame(fi, pim, inside) or []
            store.pop(fi - 2, None)
    fusion.finish(n)
    if mon is not None:
        stream_events += mon.finish(n) or []

    # identity of each detection = the object holding it at the end
    pred = np.full(len(C.obj), -1, np.int64)
    objs = list(fusion.objects)
    if mon is not None:
        seen = {id(o) for o in objs}
        for st in [*mon.states.values(), *mon.pool.values(), *mon.removed.values()]:
            if id(st.obj) not in seen:
                objs.append(st.obj); seen.add(id(st.obj))
    for k, o in enumerate(objs):
        for nm, mi in zip(o["image_name"], o["mask_idx"]):
            r = kept_rows.get((nm, int(mi)))
            if r is not None and pred[r] < 0:
                pred[r] = k
    dropped = int((pred < 0).sum())
    passed = np.zeros(len(C.obj), bool)
    passed[list(kept_rows.values())] = True
    why = dict(mask_filter=int((~passed).sum()),
               too_few_points=int((passed & ~lifted).sum()), rejected_or_removed=int((lifted & (pred < 0)).sum()))
    assigned = pred >= 0
    nxt = len(objs)
    for r in np.nonzero(pred < 0)[0]:
        pred[r] = nxt; nxt += 1
    bnext = 10 ** 6
    for r in np.nonzero(bot_id < 0)[0]:
        bot_id[r] = bnext; bnext += 1
    kinds = {}
    for e in stream_events:
        kinds[e.get("event", "?")] = kinds.get(e.get("event", "?"), 0) + 1
    np.savez(SAVE_TO, pred=pred, bot=bot_id, assigned=assigned, lifted=lifted)
    return C, pred, bot_id, dict(dropped=dropped, dropped_why=why, n_det=n_in, n_objects_main=len(fusion.objects),
                                 monitor_events=kinds, sec=round(time.perf_counter() - t0, 1), size=[W, H])


def score(C, pred):
    from .metrics import evaluate
    r = evaluate(C.obj, C.det_frame, C.frames, pred, events=C.events or [])
    return {k: r[k] for k in ["idf1", "id_switches", "n_tracks", "n_objects", "moved_kept", "n_moved_seen"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--tracker", default=None, help="BoT-SORT yaml (default: main's detection.tracker)")
    ap.add_argument("--no_monitor", action="store_true")
    ap.add_argument("--max_side", type=int, default=10 ** 6, help="resize frames so the longer side is at most this")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    tracker = a.tracker or main_cfg()["detection"].get("tracker", "botsort.yaml")
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for name in a.episodes:
        global SAVE_TO
        SAVE_TO = a.out.replace(".json", "_pred.npz")
        C, pred, bot, info = run_episode(name, tracker, not a.no_monitor, a.max_side)
        if C.events is None:
            from ..data.sources import open_episode
            C.events = open_episode(name).events
        out = {"main": score(C, pred), "botsort_only": score(C, bot), **info}
        res[name] = out
        print(name, json.dumps(out), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
