"""3D object tracker: gives every object mask of a posed RGB-D sequence a persistent identity.

Per frame (Tracker.step):
  1. cues        every (detection, node) pair: 2D overlap of the node's projected shape with the mask, appearance
                 (DINOv3 + SigLIP), 3D distance, shape fit, aligned shape fit for nodes that may have moved
                 (association/cues.py)
  2. assignment  one score per pair (same place, or relocated for dormant nodes) and one Hungarian problem with a
                 "new object" option per detection (association/scoring.py)
  3. relocation  detections left new are tested against known objects whose old place is empty
                 (association/relocation.py)
  4. memory      matched nodes are updated, the rest of the detections start tentative nodes; nodes that should be
                 visible but were not matched lose existence unless the presence check still sees them, and end
                 dormant (confirmed) or deleted (tentative) (memory.py, association/presence.py)
  5. merging     moved objects' new tracks merge into their old identity; split nodes of one object merge
                 (merging.py)
Identities merged away are rewritten at the end (Tracker.final_ids), so each object keeps one id.

Full pipeline (sequence -> masks -> features -> tracking -> ids, memory events, metrics):
  python -m tracking_3d.tracker --source living_room_s0_ep005 --stride 3 --out outputs/tracking_3d/run
  python -m tracking_3d.tracker --source replica:office_4 --stride 10 --detector panoptic --out ...
  python -m tracking_3d.tracker --cache outputs/unified_sg/cache/living_room_s0_ep005_dinov3-vits16plus_672_s3.npz \
      --out ...                                    (replay a detection cache: tracking only)
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):                  # run as a file (python tracking_3d/tracker.py): import as the package
    sys.path[0] = str(Path(__file__).resolve().parents[1])
    import tracking_3d  # noqa: F401
    __package__ = "tracking_3d"

import numpy as np

from .association.cues import PairCues, node_visibility, pair_cues, unpack
from .association.presence import mask_weight, presence, region_feature, should_be_visible
from .association.relocation import relocate
from .association.scoring import assign, score_matrix
from .config import TrackerConfig
from .geometry import batched
from .memory import DORMANT, Memory
from .merging import merge_moved, note_distinct, same_place_merge
from .structures import Detection, Frame


class Tracker:
    def __init__(self, cfg: TrackerConfig | None = None):
        self.cfg = cfg or TrackerConfig()
        batched.set_device(self.cfg.device)
        self.mem = Memory(self.cfg.shape, self.cfg.life)

    def step(self, frame: Frame, dets: list[Detection]) -> list[int]:
        """Track one frame. Returns the identity given to each detection (before later merges: see final_ids)."""
        cfg, mem, fi = self.cfg, self.mem, frame.index
        self._prepare(frame, dets)
        nodes = list(mem.nodes)
        cues = pair_cues(dets, nodes, frame) if dets and nodes else None
        vis = np.stack([cues.inview, cues.visible], 1) if cues is not None else node_visibility(nodes, frame)

        # 2-3. assignment, then relocation of what is left new
        if cues is not None:
            a = assign(score_matrix(cues, cfg.score), cfg.score.new_threshold)
            if cfg.reloc.enabled:
                a = relocate(a, cues, dets, nodes, frame, cfg.reloc, cfg.score, cfg.presence)
        else:
            a = np.full(len(dets), -1)

        # 4. memory: matches, new nodes, misses
        ids, matched = [], set()
        for i, d in enumerate(dets):
            j = a[i]
            if j >= 0 and nodes[j].tid not in matched:
                n = nodes[j]
                mem.update(n, d, fi)
            else:
                n = mem.new(d, fi)
            matched.add(n.tid)
            ids.append(n.tid)
        for j, n in enumerate(nodes):
            if n.tid in matched or n.state == DORMANT or not should_be_visible(*vis[j]):
                continue
            if self._still_there(n, frame):
                n.present += 1
                continue
            mem.miss(n, fi)

        # 5. merging
        m = cfg.merge
        if m.moved:
            merge_moved(mem, fi, m, cfg.score.sig_weight, cfg.life.confirm_hits)
        if m.same_place:
            note_distinct(mem, fi, frame.shape)
            same_place_merge(mem, fi, m, cfg.score.sig_weight)
        return ids

    def _prepare(self, frame: Frame, dets: list[Detection]) -> None:
        """Per-detection data the memory needs: non-isolated points, and the presence reference."""
        if not dets:
            return
        for d, ok in zip(dets, batched.dense_points_batch(np.stack([d.dense for d in dets]))):
            d.cover_ok = ok
        if self.cfg.presence.enabled and frame.fmap is not None:
            G = frame.fmap.shape[0]
            for d in dets:
                d.pref = region_feature(frame.fmap, mask_weight(unpack(d.mask_q, frame.shape), G))

    def _still_there(self, n, frame: Frame) -> bool:
        p = self.cfg.presence
        if not p.enabled or frame.fmap is None:
            return False
        cos, on = presence(n, frame)
        return cos >= p.cos and on >= p.on_surface

    def final_ids(self, ids) -> np.ndarray:
        """Rewrite ids given earlier to the identity they ended up in (merged tracks carry the older id)."""
        return np.array([self.mem.resolve(int(t)) for t in ids], np.int64)


def track_sequence(frames_and_dets, cfg: TrackerConfig | None = None, n_rows: int | None = None):
    """Run the tracker over (Frame, [Detection], rows) items. rows: where each detection's id goes in the output
    (e.g. cache rows). -> (final ids [n_rows], Tracker)."""
    trk = Tracker(cfg)
    out, where = [], []
    for frame, dets, rows in frames_and_dets:
        out += trk.step(frame, dets)
        where += list(rows)
    pred = np.full(n_rows if n_rows is not None else len(out), -1, np.int64)
    pred[np.asarray(where, int)] = trk.final_ids(out)
    return pred, trk


# --------------------------------------------------------------------------------------------- full pipeline
def _live_items(source: str, stride: int, detector: str, feat_cfg, device: str, writer=None, info: dict | None = None):
    """Frames of a sequence through a detector and the feature extractor -> (Frame, [Detection], rows)."""
    from .data.sources import open_episode
    from .detection import make_detector
    from .features.extract import FeatureExtractor
    ep = open_episode(source)
    det = make_detector(detector, ep, feat_cfg.min_mask_px, device)
    fx = FeatureExtractor(feat_cfg, device)
    gt, det_frame, frames, classes = [], [], [], []
    for fi, f in enumerate(range(0, ep.n_frames, stride)):
        rgb, depth, c2w = ep.rgb(f), ep.depth(f), ep.pose(f)
        masks, gt_ids, cls = det.masks(f, rgb)
        rec = fx(fi, rgb, depth, c2w, ep.K, masks, gt_ids)
        rows = list(range(len(gt), len(gt) + len(rec.detections)))
        gt += [d.gt_id for d in rec.detections]
        det_frame += [fi] * len(rec.detections)
        classes += [cls[k] for k in rec.keep]
        frames.append(f)
        if writer is not None:
            writer.add(f, rec.frame, rec.detections, rec.parts, [cls[k] for k in rec.keep])
        yield rec.frame, rec.detections, rows
    if info is not None:
        info.update(gt=np.array(gt), det_frame=np.array(det_frame), frames=np.array(frames), cls=classes,
                    events=ep.events, K=ep.K, H=ep.H, W=ep.W)


def main():
    import argparse
    import json
    import time

    from .config import FeatureConfig
    from .data.cache import CachedSequence, CacheWriter
    from .eval.metrics import decisions, evaluate

    ap = argparse.ArgumentParser(description="3D object tracking over a posed RGB-D sequence")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--source", help="sequence (data/sources.py): <ROOM>_epNNN, replica:<scene>, 3rscan:<a>[+<b>], "
                                      "det:<episode>@<masks>, video:<dir>[@<masks>]")
    src.add_argument("--cache", help="replay a detection cache (data/cache.py) instead of extracting features")
    ap.add_argument("--stride", type=int, default=1, help="use every stride-th frame (--source)")
    ap.add_argument("--detector", default="source", choices=["source", "panoptic", "yoloe"],
                    help="masks: the sequence's own (ground truth / saved detector masks) or a repository detector")
    ap.add_argument("--save_cache", help="also write the extracted detections as a cache (--source)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True, help="output directory")
    a = ap.parse_args()

    cfg = TrackerConfig(device=a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if a.cache:
        seq = CachedSequence(a.cache)
        pred, trk = track_sequence(iter(seq), cfg, len(seq.gt_id))
        gt, det_frame, frames, cls, events = seq.gt_id, seq.det_frame, seq.frames, seq.cls, seq.events
        if events is None:                                 # older caches: events from the episode itself
            from .data.sources import open_episode
            name = Path(a.cache).name.split("_dinov3")[0].replace("__", ":").replace("--", "+")
            events = open_episode(name).events
    else:
        fcfg, info, writer = FeatureConfig(), {}, CacheWriter() if a.save_cache else None
        pred, trk = track_sequence(_live_items(a.source, a.stride, a.detector, fcfg, a.device, writer, info), cfg)
        gt, det_frame, frames, cls, events = info["gt"], info["det_frame"], info["frames"], info["cls"], info["events"]
        if writer is not None:
            writer.save(a.save_cache, info["K"], info["H"], info["W"], fcfg.quarter, a.stride, events)
    sec = time.perf_counter() - t0

    mem = trk.mem
    np.savez_compressed(out / "tracks.npz", frame=frames[det_frame] if len(det_frame) else det_frame,
                        frame_index=det_frame, track_id=pred, gt_id=gt, cls=np.asarray(cls))
    json.dump([{"frame": int(f), "track": int(t), "event": e} for f, t, e in mem.events],
              open(out / "memory_events.json", "w"), indent=0)
    summary = {"frames": int(len(frames)), "detections": int(len(pred)), "tracks": int(len(np.unique(pred))),
               "dormant_at_end": int(sum(n.state == DORMANT for n in mem.nodes)),
               "merges": int(sum(e == "merged" for _, _, e in mem.events)), "seconds": round(sec, 1)}
    name = a.source or Path(a.cache).name
    has_gt = len(gt) and (gt >= 0).all() and not name.startswith("video")   # videos carry running indices, not ids
    if has_gt:
        summary.update(evaluate(gt, det_frame, frames, pred, mem.nodes, mem.events, events or []))
        summary.update(decisions(gt, det_frame, pred, mem.events))
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
