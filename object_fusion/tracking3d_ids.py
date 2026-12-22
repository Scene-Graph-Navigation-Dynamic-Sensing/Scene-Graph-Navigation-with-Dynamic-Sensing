"""tracking_3d identities for the pipeline's detections (config section `tracking3d`).

With `tracking3d.enabled`, the 3D tracker (tracking_3d/, DINOv3 + SigLIP appearance, 3D shape, relocation and
merging of moved objects) gives every detection its track id in place of BoT-SORT's. Instance fusion then groups
detections by these ids as before (object_fusion/instance_fusion.py add_frame), and with `identity_commit` a track
whose id was committed before goes straight into that object instead of being matched again.

The tracker reads each frame's depth and camera pose from the processed capture the frame belongs to
(data/processed/<scene>/point, poses, metadata.json): the same metric depth and gravity-aligned poses the voxel map
is built from, so its world frame is the map's.

One tracker lives per process (`tracker_for`), so a change-detection worker that runs many short detection windows
keeps one memory across them. `tracking3d.seed` (a <scene>_t3d.pkl saved by the mapping run, see `save_memory`)
starts that memory from the mapped objects: a window then gives a memory object its mapping-time id when it sees
it again, at its old place or (relocation) at a new one. Ids below `seed_next_tid` are the memory's; ids from
the windows are numbered after them.

    tracking3d:
      enabled: true
      device: cuda                 # DINOv3, SigLIP and the batched geometry
      identity_commit: true        # a track id seen before goes into the object it built
      seed: null                   # <scene>_t3d.pkl: start from a mapped memory (change detection)
      relations:                   # relations_3d: RelateAnything3D on the tracker's DINOv3 map and voxel shapes
        enabled: false             # mapping only (change-detection windows turn it off)
        mode: ra3d                 # ra3d | both (relations_3d/scene_edges.py)

With `tracking3d.relations.enabled` the relation stage scores the tracks of every frame after the tracker's step,
and `relation_edges` turns its pooled track edges into graph edges at the end of the mapping run.
"""
from __future__ import annotations

import json
import logging
import pickle
import threading
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_TRACKERS: dict[str, "Tracking3DIds"] = {}


def enabled(cfg: dict) -> bool:
    return bool((cfg.get("tracking3d") or {}).get("enabled"))


def tracker_for(cfg: dict) -> "Tracking3DIds":
    """The process's tracker for this configuration (built, and seeded, on first use)."""
    tcfg = cfg.get("tracking3d") or {}
    key = json.dumps(tcfg, sort_keys=True, default=str)
    with _LOCK:
        if key not in _TRACKERS:
            _TRACKERS[key] = Tracking3DIds(tcfg)
        return _TRACKERS[key]


def reset_trackers() -> None:
    """Forget the process's trackers (a mapping run starts from an empty memory)."""
    with _LOCK:
        _TRACKERS.clear()


class _Capture:
    """Depth, pose and intrinsics of a processed capture's frames."""

    def __init__(self, dataset_dir: Path):
        self.dir = Path(dataset_dir)
        meta = json.loads((self.dir / "metadata.json").read_text())
        self.K = np.asarray(meta["K"], dtype=np.float64).reshape(3, 3)

    def depth_pose(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        point = np.load(self.dir / "point" / f"{i:06d}.npy")
        depth = point[..., 2].astype(np.float32)
        mpath = self.dir / "mask" / f"{i:06d}.npy"
        valid = np.isfinite(depth) & (depth > 0)
        if mpath.exists():
            valid &= np.load(mpath).astype(bool)
        depth[~valid] = 0.0
        return depth, np.loadtxt(self.dir / "poses" / f"{i:06d}.txt")


class Tracking3DIds:
    def __init__(self, tcfg: dict):
        import torch

        from tracking_3d import Tracker, TrackerConfig
        from tracking_3d.config import FeatureConfig
        from tracking_3d.features.extract import FeatureExtractor

        t0 = time.time()
        device = str(tcfg.get("device", "cuda"))
        if device.startswith("cuda:"):          # tracking_3d's GPU lifting uses the current CUDA device
            torch.cuda.set_device(torch.device(device))
        fcfg = FeatureConfig()
        for k, v in (tcfg.get("features") or {}).items():
            setattr(fcfg, k, v)
        self.min_mask_px = int(fcfg.min_mask_px)
        self.fx = FeatureExtractor(fcfg, "cuda" if device.startswith("cuda") else device)
        self.trk = Tracker(TrackerConfig(device="cuda" if device.startswith("cuda") else device))
        # its own CUDA stream: in the mapping run the detection, embedding and fusion threads share the GPU, and the
        # tracker's scores came out NaN after ~100 frames there (never when the same frames ran alone)
        self.stream = torch.cuda.Stream() if device.startswith("cuda") else None
        self.nonfinite = 0
        self.identity_commit = bool(tcfg.get("identity_commit", True))
        self.seed_next_tid = 0
        self.frame = 0
        self.seconds = 0.0
        self.frames_done = 0
        self._captures: dict[str, _Capture] = {}
        self._lock = threading.Lock()
        seed = Path(tcfg["seed"]) if tcfg.get("seed") else None
        if seed is not None and not seed.is_absolute():
            seed = Path(__file__).resolve().parents[1] / seed
        if seed is not None and not seed.exists():
            logger.warning(f"[tracking3d] no seed memory {seed}: starting from an empty memory")
            seed = None
        if seed is not None:
            self._seed(seed)
        self.rcfg = dict(tcfg.get("relations") or {})
        self.relations = self._relation_stage(self.rcfg, device) if self.rcfg.get("enabled") else None
        logger.info(f"[tracking3d] tracker ready on {device} in {time.time() - t0:.1f} s"
                    + (f", memory of {len(self.trk.mem.nodes)} objects from {seed}" if seed is not None else ""))

    def _seed(self, path: Path) -> None:
        from tracking_3d.memory import CONFIRMED, DORMANT

        data = pickle.loads(path.read_bytes())
        mem = data["memory"]
        for n in mem.nodes:                 # every mapped object starts as present where the map left it
            if n.state == DORMANT:
                n.state = CONFIRMED
            n.r = max(n.r, 0.9)
        self.trk.mem = mem
        self.seed_next_tid = mem.next_tid
        # frame numbers go on after the mapping's (the merge checks compare frame numbers)
        self.frame = 1 + max((n.last_seen for n in mem.nodes), default=0) + 1000

    @staticmethod
    def _relation_stage(rcfg: dict, device: str):
        """relations_3d.RelationStage. rcfg: head (RelateAnything3D head.pt), relsgg (RelateAnything's model.pth,
        converted for transformers 4.x), relsgg_root (the RelateAnything checkout, for `relsgg`), every, min_hits,
        thresholds."""
        import os
        import sys

        root = Path(__file__).resolve().parents[1]
        if rcfg.get("relsgg_root"):
            p = str(Path(rcfg["relsgg_root"]).expanduser())
            if p not in sys.path:
                sys.path.insert(0, p)
        if rcfg.get("relsgg"):
            os.environ["RA3D_RELSGG"] = str(Path(rcfg["relsgg"]).expanduser())
        from relations_3d.stage import RelationsConfig, RelationStage

        cfg = RelationsConfig(device="cuda" if device.startswith("cuda") else device)
        for k in ("head", "structure", "every", "min_hits", "thresholds"):
            if k in rcfg:
                setattr(cfg, k, rcfg[k])
        head = Path(cfg.head).expanduser()
        cfg.head = str(head if head.is_absolute() else root / head)
        t = time.time()
        stage = RelationStage(cfg)
        logger.info(f"[relations3d] RelateAnything3D head {cfg.head} ready in {time.time() - t:.1f} s")
        return stage

    def relation_edges(self, objects, graph) -> dict:
        """RelateAnything3D's pooled edges as graph edges, put into graph.relations (tracking3d.relations.mode).
        Returns the stats (also logged)."""
        from relations_3d import scene_edges

        mem = self.trk.mem
        hits = {n.tid: n.hits for n in mem.nodes}
        t = time.time()
        track_edges = self.relations.edges(mem.resolve, hits=hits)
        st = self.relations.rel.structure
        planes = {} if st is None else {1_000_002 + k: (a, o) for k, (a, o) in enumerate(st.planes)}
        edges, stats = scene_edges.graph_edges(
            track_edges, objects, mem.resolve, set(graph.object_nodes), graph.root.node_id, planes,
            list(getattr(graph, "walls", []) or []), float(self.rcfg.get("wall_match_m", 0.25)))
        mode = str(self.rcfg.get("mode", "ra3d"))
        n_geo = len(getattr(graph, "relations", None) or []) + len(getattr(graph, "next_to", None) or [])
        scene_edges.apply(graph, edges, mode)
        stats.update(mode=mode, geometric_side_edges=n_geo, seconds=round(time.time() - t, 2),
                     **self.relations.timing())
        logger.info(f"[relations3d] {stats}")
        return stats

    def _capture(self, dataset_dir) -> _Capture:
        key = str(dataset_dir)
        if key not in self._captures:
            self._captures = {key: _Capture(Path(dataset_dir))}    # one capture at a time
        return self._captures[key]

    def ids(self, dataset_dir, idx: int, rgb: np.ndarray, masks: np.ndarray) -> np.ndarray:
        """Track ids of one frame's masks (frame idx of dataset_dir); -1 for a mask the tracker cannot use (too
        small, or too few depth points): fusion keeps it as a one-detection track."""
        out = np.full(len(masks), -1, np.int64)
        with self._lock:
            t = time.time()
            cap = self._capture(dataset_dir)
            depth, c2w = cap.depth_pose(idx)
            masks = np.asarray(masks, bool)
            big = np.array([int(m.sum()) >= self.min_mask_px for m in masks], bool) if len(masks) else np.zeros(0, bool)
            sel = np.flatnonzero(big)
            import contextlib

            import torch

            with torch.cuda.stream(self.stream) if self.stream is not None else contextlib.nullcontext():
                rec = self.fx(self.frame, np.ascontiguousarray(rgb, np.uint8), depth, c2w, cap.K, masks[sel])
                keep, dets, pos = self._finite(rec)
                tids = self.trk.step(rec.frame, dets)
                if self.relations is not None and rec.masks is not None:
                    from types import SimpleNamespace
                    self.relations.step(SimpleNamespace(frame=rec.frame, masks=rec.masks[pos], fmap_full=rec.fmap_full),
                                        [int(t) for t in tids], self.trk.mem, depth)
                if self.stream is not None:
                    self.stream.synchronize()
            for k, tid in zip(keep, tids):
                out[sel[k]] = self.trk.mem.resolve(int(tid))
            self.frame += 1
            self.frames_done += 1
            self.seconds += time.time() - t
        return out

    def _finite(self, rec):
        """The detections whose features are all finite (with their mask indices); the others are logged and left
        to fusion as one-detection tracks."""
        keep, dets, pos = [], [], []
        for j, (k, d) in enumerate(zip(rec.keep, rec.detections)):
            bad = [f for f in ("token", "sig", "centroid", "extent", "dense")
                   if getattr(d, f) is not None and not np.isfinite(getattr(d, f)).all()]
            if bad:
                self.nonfinite += 1
                logger.warning(f"[tracking3d] frame {self.frame}: detection {int(k)} has non-finite {bad}; not tracked")
                continue
            keep.append(k)
            dets.append(d)
            pos.append(j)
        return keep, dets, np.asarray(pos, int)

    def resolve(self, tid: int) -> int:
        return self.trk.mem.resolve(int(tid)) if tid >= 0 else tid

    def stats(self) -> dict:
        return {"frames": self.frames_done, "seconds": round(self.seconds, 1),
                "ms_per_frame": round(1000 * self.seconds / max(self.frames_done, 1), 1),
                "nodes": len(self.trk.mem.nodes), "nonfinite_detections": self.nonfinite, "merges": sum(e == "merged" for _, _, e in self.trk.mem.events)}

    def save_memory(self, path: Path, objects) -> None:
        """The tracker's memory and which object each id built: the seed of a later change detection."""
        obj_ids = {str(o.get("class_id")): sorted({self.resolve(int(t)) for t in o.get("track_ids") or [] if t >= 0})
                   for o in objects}
        tmp = Path(path).with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps({"memory": self.trk.mem, "objects": obj_ids}, protocol=pickle.HIGHEST_PROTOCOL))
        tmp.replace(path)
        logger.info(f"[tracking3d] memory of {len(self.trk.mem.nodes)} objects saved to {path}")
