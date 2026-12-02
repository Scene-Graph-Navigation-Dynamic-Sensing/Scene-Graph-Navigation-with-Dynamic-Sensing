"""In-session change detection: objects that move while the map is being built.

Case 1 of the two update cases (see README.md): one walk-through, one DROID-SLAM
trajectory, so every frame is already in the same world coordinates as the map
being built. The robot sees an object, turns away, the object is moved, the
robot looks back. Fusion alone keeps the object at its old place (nothing ever
removes it) and adds a second copy where it now is.

This runs the co-visibility gate method (dynamic_updates/covis_gate,
covis-change-detection-theory.pdf) on the map *while it grows*, frame by frame,
inside the fusion loop. Its equations are imported, not copied (theory.py,
evidence.classify_frame, decide.shape_overlap, dynamism.table_rate). What a
single session changes:

  §5 relocalisation   not needed: pose = the frame's own DROID-SLAM pose, scale 1
  §3 prior            becomes the prediction step of a recursive filter: between two
                      looks at object i, P(still there) is multiplied by
                      S(t - t_conf) / S(t_prev - t_conf), t_conf = when i was last
                      confirmed present (Lomax survival, rates from dynamism.RATE_TABLE)
  §4 belief           updated per frame (a running log-odds), not re-solved over a
                      whole video; the frame discount (Kish, rho_f) restarts at every
                      new look and whenever the evidence flips sign, so an object
                      removed while the robot watches is not discounted as a
                      "repeat" of the frames that showed it present
  §6 evidence         evidence.classify_frame's signed residual and colour test on the
                      committed objects' voxels and the background around them; voxel
                      colours are running means over the frames seen so far (causal).
                      One change: the exposure gain is the median of per-voxel colour
                      ratios, not the ratio of per-channel medians (see classify_frame
                      below for the failure that showed it)
  §7 gate             noisy-OR over nearby objects (next-to) and the local background,
                      as covis; objects with a furniture-like rate are anchors (rho 1)
  §8 decision         Chow's rule + coverage, committed after commit_frames evidence
                      frames in a row. An absent object leaves the map and waits in a
                      pool; an object first seen after the absent one was last
                      confirmed, with the same look and shape (0.3 shape + 0.7 cosine
                      >= delta, Hungarian), takes over its identity: MOVED. Unmatched
                      at the end of the session: REMOVED.
  carving (added,     voxels of a present object that are depth-through in several
  off by default)     looks in a row leave it, so a small push that fusion merged into
                      the old object (containment >= 0.3) does not leave a smear. Off:
                      on monocular depth it also eats unmoved objects (README.md)

Nothing in fusion is changed: the monitor edits fusion.objects under fusion's
lock, the same way fusion's own re-match does (delete an entry, merge two).
"""
from __future__ import annotations

import json
import logging
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / "covis_gate", HERE.parent / "projection_method"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import theory as T  # noqa: E402  (covis_gate)
from decide import shape_overlap  # noqa: E402
from dynamism import table_rate  # noqa: E402

logger = logging.getLogger("in_session")

SECONDS_PER_DAY = 86400.0

DEFAULT_CFG = {
    # time
    "source_fps": 0.0,              # > 0: frame time = capture.json frame_names[i] / source_fps
    "frame_dt_s": 0.1,              # otherwise: i x frame_dt_s
    "session_time_days": 0.0,       # when this session is, on the dynamism clock that case 2 reads
    "evidence_frame_stride": 2,     # every Nth fused frame gives evidence
    # §6 residual (covis_gate defaults)
    "residual": "signed",
    "sigma0_m": 0.005,
    "sigma_k1": 0.06,
    "sigma_k2": 0.01,
    "max_depth_m": 6.0,
    "colour_refine": True,
    "colour_thresh": 0.45,
    "gain_min_voxels": 200,         # hits needed to estimate the frame's exposure gain
    "edge_rel": 0.03,               # edge-free depth mask: local depth range < edge_rel x depth ...
    "edge_k": 5,                    # ... in a edge_k x edge_k window
    "min_informative": 30,          # hit + through voxels an object needs in a frame to count as looked at
    # §4 belief
    "p_hit_present": 0.85,
    "p_hit_absent": 0.08,
    "rho_c": 0.2,
    "rho_f": 0.1,
    "l_max": 8.0,
    "visit_gap_frames": 10,         # unseen this long: the next look is a new visit (frame discount restarts)
    "confirm_hit_share": 0.6,       # a look with this share of hits confirms the object (t_conf, coverage reset)
    # §3 rates
    "rate_prior": "table",          # "table": dynamism.RATE_TABLE by name; "uniform": rate_default
    "rate_default": 1.0,            # moves per day, for objects not named yet
    "kappa": 2.0,
    "anchor_rate": 0.05,            # rate below this: anchor (rho = 1)
    "anchor_extent_m": 1.0,         # an unnamed object this large is treated as furniture
    # §7 gate
    "gate": True,
    "update": "tempered",
    "next_to_weight": 0.6,
    "next_to_max_gap_m": 0.3,
    "background_weight": 0.7,
    "background_radius_m": 0.15,
    "background_min_voxels": 50,
    "background_voxel_m": 0.02,     # background is thinned to this grid before the radius search
    "context_refresh_frames": 20,   # neighbours / background / colours recomputed at least this often
    # §8 decision
    "cost_false_removal": 1.0,
    "cost_missed_change": 1.0,
    "cost_defer": 0.2,
    "v_min": 0.3,
    "commit_frames": 3,             # evidence frames in a row with the same label before it is acted on
    "delta": 0.75,                  # 0.3 shape + 0.7 cosine for "the same object, somewhere else"
    "shape_distance_m": 0.05,
    "move_min_distance_m": 0.10,    # closer than this: "reappeared" (seen again in place), not "moved"
    # carving: off by default. On lap_in_1 replayed against itself (nothing moved) it still took 17 % of the table
    # and 34 % of a cup with depth alone (monocular surfaces are layers several cm thick); see README.md
    "carve": False,
    "carve_min_votes": 4,           # consecutive depth-throughs (a depth hit resets the run)
    "carve_max_share": 0.5,         # more than this is a belief question, not carving
    "carve_min_rho": 0.5,
    "carve_min_voxels": 10,
    # dynamism export (dynamism.Dynamism.learn)
    "forgetting": 1.0,
    "rate_update": "moment",
}


# ─── frames ───

def edge_free_mask(depth: np.ndarray, valid: np.ndarray, rel: float, k: int) -> np.ndarray:
    """Valid pixels whose depth is locally smooth (gpu_evidence.edge_free_mask_gpu, in numpy)."""
    from scipy.ndimage import maximum_filter, minimum_filter

    z = np.where(valid, depth, 0.0)
    zmax = maximum_filter(z, size=k, mode="nearest")
    zmin = minimum_filter(np.where(valid, depth, 1e6), size=k, mode="nearest")
    return valid & ((zmax - zmin) < rel * np.maximum(depth, 1e-6))


class DatasetFrames:
    """A processed capture (data/processed/<scene>/): rgb, point (camera-frame XYZ), mask, poses, metadata."""

    def __init__(self, dataset_dir: Path, cfg: dict):
        self.dir, self.cfg = Path(dataset_dir), cfg
        meta = json.loads((self.dir / "metadata.json").read_text())
        self.K = np.asarray(meta["K"], dtype=np.float64).reshape(3, 3)
        self.length = int(meta["length"])
        cap = self.dir / "capture.json"
        names = json.loads(cap.read_text()).get("frame_names") if cap.exists() else None
        if cfg["source_fps"] > 0 and names:
            self.times_s = np.array([int(n) for n in names], dtype=np.float64) / cfg["source_fps"]
        else:
            self.times_s = np.arange(self.length, dtype=np.float64) * cfg["frame_dt_s"]

    def load_rgb(self, i: int) -> np.ndarray:
        from PIL import Image

        return np.asarray(Image.open(self.dir / "rgb" / f"{i:06d}.jpg"), dtype=np.float32) / 255.0

    def load(self, i: int) -> dict:
        rgb = self.load_rgb(i)
        point = np.load(self.dir / "point" / f"{i:06d}.npy")
        mask = np.load(self.dir / "mask" / f"{i:06d}.npy").astype(bool)
        depth = point[..., 2].astype(np.float64)
        valid = mask & np.isfinite(depth) & (depth > 0)
        valid = edge_free_mask(depth, valid, self.cfg["edge_rel"], self.cfg["edge_k"])
        return {"rgb": rgb, "depth": depth, "valid": valid, "pose": np.loadtxt(self.dir / "poses" / f"{i:06d}.txt"),
                "intrinsic": self.K}


# ─── §6 one frame ───

def classify_frame(o: dict, pts: np.ndarray, cols: np.ndarray, c: dict):
    """covis_gate evidence.classify_frame (signed residual, sigma(z), colour turns a hit into a through), with a
    robust exposure gain. covis takes median(new colour) / median(stored colour) per channel over all hits. When a
    moved object's voxels still pass the depth test (its bottom touches the floor it stood on), the hits mix two
    colours in different proportions on the two sides: on the test scene 648 stored red vs 510 observed red, so the
    stored median was red, the observed median grey, the gain (0.56, 2, 2), and every floor voxel became a colour
    "through". The median of per-voxel ratios is ~1 for unchanged voxels and ignores the changed ones.
    Also returns which throughs are colour-only (depth agreed): carving ignores those."""
    from change_detection import project

    h, w = o["valid"].shape
    ii, r, cc, z = project(pts, o["pose"], o["intrinsic"], h, w)
    keep = o["valid"][r, cc] & (z <= c["max_depth_m"])
    ii, r, cc, z = ii[keep], r[keep], cc[keep], z[keep]
    res = o["depth"][r, cc] - z
    out = T.classify_residual(res, T.depth_sigma(z, c["sigma0_m"], c["sigma_k1"], c["sigma_k2"]),
                              signed=c["residual"] == "signed")
    by_colour = np.zeros(len(out), bool)
    if c["colour_refine"]:
        hit = np.where(out == T.HIT)[0]
        new_rgb, mem_rgb = o["rgb"][r[hit], cc[hit]], cols[ii[hit]]
        gain = np.ones(3)
        lit = mem_rgb.min(1) > 0.05
        if lit.sum() >= c["gain_min_voxels"]:
            gain = np.clip(np.median(new_rgb[lit] / mem_rgb[lit], axis=0), 0.5, 2.0)
        dist = np.linalg.norm(new_rgb - np.clip(mem_rgb * gain, 0, 1), axis=1)
        flip = hit[dist > c["colour_thresh"]]
        out[flip] = T.THROUGH
        by_colour[flip] = True
    return ii, r, cc, out, by_colour


# ─── voxels seen so far ───

class SeenVoxels:
    """Every voxel observed so far, with its running mean colour and the last frame that observed it.
    Sorted keys; a frame's new voxels are inserted in place (np.insert is linear)."""

    def __init__(self):
        self.keys = np.zeros(0, np.int64)
        self.sum = np.zeros((0, 3), np.float64)
        self.cnt = np.zeros(0, np.int64)
        self.last = np.zeros(0, np.int64)

    def add(self, frame: int, pixel_indexes: np.ndarray, pixel_mask: np.ndarray, rgb: np.ndarray) -> None:
        sel = pixel_mask & (pixel_indexes >= 0)
        idx = pixel_indexes[sel].astype(np.int64)
        if not len(idx):
            return
        col = rgb[sel].astype(np.float64)
        u, inv = np.unique(idx, return_inverse=True)
        s = np.stack([np.bincount(inv, weights=col[:, c], minlength=len(u)) for c in range(3)], 1)
        c = np.bincount(inv, minlength=len(u))
        pos = np.searchsorted(self.keys, u)
        known = np.zeros(len(u), bool)
        if len(self.keys):
            known = (pos < len(self.keys)) & (self.keys[np.minimum(pos, len(self.keys) - 1)] == u)
        p = pos[known]
        self.sum[p] += s[known]
        self.cnt[p] += c[known]
        self.last[p] = frame
        new = ~known
        if new.any():
            at = pos[new]
            self.keys = np.insert(self.keys, at, u[new])
            self.sum = np.insert(self.sum, at, s[new], axis=0)
            self.cnt = np.insert(self.cnt, at, c[new])
            self.last = np.insert(self.last, at, np.full(int(new.sum()), frame, np.int64))

    def lookup(self, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(rows, found) for voxel indexes; rows are only meaningful where found."""
        idx = np.asarray(idx, np.int64)
        if not len(self.keys):
            return np.zeros(len(idx), np.int64), np.zeros(len(idx), bool)
        pos = np.minimum(np.searchsorted(self.keys, idx), len(self.keys) - 1)
        return pos, self.keys[pos] == idx

    def colours(self, idx: np.ndarray, default: float = 0.5) -> np.ndarray:
        pos, found = self.lookup(idx)
        out = np.full((len(idx), 3), default)
        if found.any():
            out[found] = self.sum[pos[found]] / np.maximum(self.cnt[pos[found]], 1)[:, None]
        return out

    def last_seen(self, idx: np.ndarray) -> np.ndarray:
        pos, found = self.lookup(idx)
        return np.where(found, self.last[pos] if len(self.last) else -1, -1)


# ─── per-object state ───

@dataclass
class ObjState:
    uid: int
    obj: dict
    idx: np.ndarray                 # sorted voxel indexes
    pts: np.ndarray                 # voxel centres
    birth_frame: int                # earliest frame any of its detections came from
    L: float
    t_conf_s: float                 # last confirmed present
    conf_frame: int
    t_upd_s: float                  # last belief update
    a: float = 2.0
    b: float = 2.0
    name: str | None = None
    label: str = "present"
    streak_label: str = "present"
    streak: int = 0
    m_visit: int = 0
    last_sign: int = 0
    last_informative: int = -10 ** 9
    covered: np.ndarray = None      # per voxel: largest rho of a through since t_conf
    thr_votes: np.ndarray = None    # carving: per voxel run of consecutive depth-throughs / depth looks
    judged_votes: np.ndarray = None
    carved: int = 0
    n_original: int = 0
    nbrs: list = field(default_factory=list)   # [(uid, weight)]
    bg_idx: np.ndarray = None       # background voxels that certify it
    history: list = field(default_factory=list)
    trajectory: list = field(default_factory=list)  # (frame, P, rho, coverage)

    @property
    def P(self) -> float:
        return float(T.sigmoid(self.L))

    @property
    def centroid(self) -> list:
        return np.round(self.pts.mean(0), 3).tolist() if len(self.pts) else [float("nan")] * 3


def _neff(m: int, rho_f: float) -> float:
    return 0.0 if m <= 0 else m / (1 + (m - 1) * rho_f)


def _embedding(obj) -> np.ndarray:
    ft = obj.get("clip_ft")
    ft = ft.detach().cpu().numpy() if hasattr(ft, "detach") else np.asarray(ft)
    ft = ft.astype(np.float32).ravel()
    return ft / max(float(np.linalg.norm(ft)), 1e-8)


def _first_frame(obj) -> int:
    frames = []
    for n in obj.get("image_name") or []:
        try:
            frames.append(int(n))
        except (TypeError, ValueError):
            continue
    return min(frames) if frames else -1


def _object_name(obj) -> str | None:
    for r in reversed(obj.get("track_names") or []):
        if r.get("label"):
            return r["label"]
    name = obj.get("class_name")
    return None if name in (None, "", "object") else name


class SessionChangeMonitor:
    """Call start() once the voxel map exists (fusion's prepare), on_frame() after every fusion.add_frame(),
    finish() after fusion.finish(). All three run on the fusion thread."""

    def __init__(self, cfg: dict | None = None, frames: DatasetFrames | None = None):
        self.cfg = {**DEFAULT_CFG, **(cfg or {})}
        unknown = set(cfg or {}) - set(DEFAULT_CFG)
        if unknown:
            raise ValueError(f"unknown session_changes settings: {sorted(unknown)}")
        self.frames = frames
        self.fusion = self.vd = None
        self.seen = SeenVoxels()
        self.states: dict[int, ObjState] = {}
        self.by_id: dict[int, int] = {}       # id(fusion object dict) -> uid
        self.pool: dict[int, ObjState] = {}   # absent, not yet explained
        self.removed: dict[int, ObjState] = {}
        self.events: list[dict] = []
        self.stale_voxels: list[tuple[int, np.ndarray]] = []  # (frame decided, voxel indexes no longer occupied)
        self._next_uid = 0
        self._dirty = True
        self._last_refresh = -10 ** 9
        self._ctx = None
        self.ell = T.voxel_llr(self.cfg["p_hit_present"], self.cfg["p_hit_absent"])
        self.chow = T.chow_thresholds(self.cfg["cost_false_removal"], self.cfg["cost_missed_change"],
                                      self.cfg["cost_defer"])
        self.timings = {"evidence_s": 0.0, "frames_judged": 0}

    # ── wiring ──

    def start(self, fusion, view_dataset) -> None:
        self.fusion, self.vd = fusion, view_dataset

    def time_s(self, f: int) -> float:
        if self.frames is not None and f < len(self.frames.times_s):
            return float(self.frames.times_s[f])
        return f * self.cfg["frame_dt_s"]

    # ── per frame ──

    def on_frame(self, f: int, pixel_indexes: np.ndarray, pixel_mask: np.ndarray, frame: dict | None = None) -> list:
        """One fused frame. frame: {rgb (H,W,3) [0,1], depth, valid, pose, intrinsic}; loaded from the dataset
        when not given. Returns this frame's events (moved / absent / reappeared / carved)."""
        import time

        n_before = len(self.events)
        self._sync(f)
        need_frame = (f % self.cfg["evidence_frame_stride"] == 0) and bool(self.states)
        if frame is None:
            frame = self.frames.load(f) if need_frame else {"rgb": self.frames.load_rgb(f)}
        self.seen.add(f, pixel_indexes, pixel_mask, frame["rgb"])
        if need_frame:
            if self._dirty or f - self._last_refresh >= self.cfg["context_refresh_frames"]:
                self._refresh_context(f)
            t = time.time()
            self._evidence(f, frame)
            self.timings["evidence_s"] += time.time() - t
            self.timings["frames_judged"] += 1
        if self.pool:
            self._associate(f)
        return self.events[n_before:]

    def finish(self, f: int) -> list:
        """End of the session: tracks committed by fusion.finish() may explain pooled objects; whatever is still
        absent is removed."""
        n_before = len(self.events)
        self._sync(f)
        if self.pool:
            self._associate(f)
        for uid, s in list(self.pool.items()):
            del self.pool[uid]
            self.removed[uid] = s
            self._event("removed", f, s, absent_since=s.history[-1]["frame"] if s.history else None)
        return self.events[n_before:]

    # ── object bookkeeping ──

    def _sync(self, f: int) -> None:
        """Match fusion.objects to states: same dict (merges are in place), else a new object."""
        with self.fusion._lock:
            objects = list(self.fusion.objects or [])
        alive = set()
        for obj in objects:
            uid = self.by_id.get(id(obj))
            s = self.states.get(uid) if uid is not None else None
            if s is None or s.obj is not obj:
                s = self._new_state(obj, f)
            elif len(obj["indexes"]) != len(s.idx):
                self._reload_voxels(s)
            alive.add(s.uid)
        for uid in [u for u in self.states if u not in alive]:  # merged into another object by fusion
            s = self.states.pop(uid)
            self.by_id.pop(id(s.obj), None)
            self._dirty = True

    def _new_state(self, obj: dict, f: int) -> ObjState:
        uid = self._next_uid
        self._next_uid += 1
        t = self.time_s(f)
        s = ObjState(uid=uid, obj=obj, idx=np.zeros(0, np.int64), pts=np.zeros((0, 3)),
                     birth_frame=_first_frame(obj) if _first_frame(obj) >= 0 else f,
                     L=self.cfg["l_max"], t_conf_s=t, conf_frame=f, t_upd_s=t)
        self._reload_voxels(s)
        s.n_original = len(s.idx)
        self._set_rate(s)
        self.states[uid] = s
        self.by_id[id(obj)] = uid
        self._dirty = True
        return s

    def _reload_voxels(self, s: ObjState) -> None:
        s.idx = np.unique(np.asarray(s.obj["indexes"], np.int64))
        s.pts = self.vd.index_to_point(s.idx) if len(s.idx) else np.zeros((0, 3))
        s.covered = np.zeros(len(s.idx))
        s.thr_votes = np.zeros(len(s.idx), np.int32)
        s.judged_votes = np.zeros(len(s.idx), np.int32)
        self._dirty = True

    def _set_rate(self, s: ObjState) -> None:
        c = self.cfg
        s.name = _object_name(s.obj)
        if s.name and c["rate_prior"] == "table":
            rate = table_rate(s.name, c["rate_default"])
        elif len(s.pts) and float(np.ptp(s.pts, axis=0).max()) >= c["anchor_extent_m"]:
            rate = table_rate("table", c["rate_default"])
        else:
            rate = c["rate_default"]
        s.a, s.b = T.init_rate(rate, c["kappa"])

    def _is_anchor(self, s: ObjState) -> bool:
        return s.a / s.b < self.cfg["anchor_rate"]

    # ── neighbours, background, colours ──

    def _refresh_context(self, f: int) -> None:
        from scipy.spatial import cKDTree

        c = self.cfg
        order = [u for u in self.states]
        for u in order:
            if self.states[u].name is None:
                self._set_rate(self.states[u])
        rng = np.random.default_rng(0)
        samples = {}
        for u in order:
            p = self.states[u].pts
            samples[u] = p[rng.choice(len(p), 2000, replace=False)] if len(p) > 2000 else p
        # next-to neighbours (§7): closest gap between the two voxel sets
        for u in order:
            self.states[u].nbrs = []
        trees = {u: cKDTree(samples[u]) for u in order if len(samples[u])}
        for a_i, u in enumerate(order):
            for v in order[a_i + 1:]:
                if u not in trees or v not in trees:
                    continue
                lo_u, hi_u = samples[u].min(0), samples[u].max(0)
                lo_v, hi_v = samples[v].min(0), samples[v].max(0)
                box_gap = np.maximum(0, np.maximum(lo_u - hi_v, lo_v - hi_u)).max()
                if box_gap > c["next_to_max_gap_m"]:
                    continue
                gap = float(trees[u].query(samples[v], k=1)[0].min())
                w = c["next_to_weight"] * max(0.0, 1 - gap / c["next_to_max_gap_m"])
                if w > 0:
                    self.states[u].nbrs.append((v, w))
                    self.states[v].nbrs.append((u, w))
        # local background: seen voxels in no object (and in no open track), thinned
        owned = [s.idx for s in self.states.values()]
        with self.fusion._lock:
            owned += [np.asarray(t["indexes"], np.int64) for t in getattr(self.fusion, "_pending", {}).values()]
        owned = np.unique(np.concatenate(owned)) if owned else np.zeros(0, np.int64)
        bg_keys = self.seen.keys[~np.isin(self.seen.keys, owned)]
        bg_tree, bg_sel = None, np.zeros(0, np.int64)
        if len(bg_keys) and c["background_weight"] > 0:
            bg_pts = self.vd.index_to_point(bg_keys)
            cell = np.floor(bg_pts / c["background_voxel_m"]).astype(np.int64)
            _, first = np.unique(cell, axis=0, return_index=True)
            bg_sel = bg_keys[first]
            bg_tree = cKDTree(bg_pts[first])
        for u in order:
            s = self.states[u]
            s.bg_idx = np.zeros(0, np.int64)
            if bg_tree is None or not len(samples[u]):
                continue
            hits = bg_tree.query_ball_point(samples[u][:3000], c["background_radius_m"])
            rows = np.unique(np.concatenate([np.asarray(h, np.int64) for h in hits])) if len(hits) else []
            if len(rows) >= c["background_min_voxels"]:
                s.bg_idx = bg_sel[rows]
        # one array of everything a frame judges: object voxels first, then each object's background
        obj_pts = [self.states[u].pts for u in order]
        n_obj = np.array([len(p) for p in obj_pts], np.int64)
        offsets = np.concatenate([[0], np.cumsum(n_obj)])
        all_obj_idx = np.concatenate([self.states[u].idx for u in order]) if order else np.zeros(0, np.int64)
        bg_lists = [self.states[u].bg_idx for u in order]
        bg_all = np.concatenate(bg_lists) if bg_lists else np.zeros(0, np.int64)
        bg_gid = np.concatenate([np.full(len(b), k, np.int64) for k, b in enumerate(bg_lists)]) if bg_lists \
            else np.zeros(0, np.int64)
        pts = np.concatenate(obj_pts + [self.vd.index_to_point(bg_all) if len(bg_all) else np.zeros((0, 3))])
        cols = self.seen.colours(np.concatenate([all_obj_idx, bg_all]))
        self._ctx = {"order": order, "k_of": {u: k for k, u in enumerate(order)}, "offsets": offsets,
                     "owner": np.repeat(np.arange(len(order)), n_obj), "n_obj_vox": int(offsets[-1]),
                     "bg_gid": bg_gid, "pts": pts, "cols": cols}
        self._dirty = False
        self._last_refresh = f

    # ── §4, §6, §7, §8 on one frame ──

    def _evidence(self, f: int, frame: dict) -> None:
        c, ctx = self.cfg, self._ctx
        order = ctx["order"]
        if not order or not len(ctx["pts"]):
            return
        nK = len(order)
        ii, _, _, out, by_colour = classify_frame(frame, ctx["pts"], ctx["cols"], c)
        n_ov = ctx["n_obj_vox"]
        is_obj = ii < n_ov
        oi, oo, ocol = ii[is_obj], out[is_obj], by_colour[is_obj]
        own = ctx["owner"][oi]
        n_valid = np.bincount(own, minlength=nK)
        n_hit = np.bincount(own[oo == T.HIT], minlength=nK)
        n_thr = np.bincount(own[oo == T.THROUGH], minlength=nK)
        g = ctx["bg_gid"][ii[~is_obj] - n_ov]
        bo = out[~is_obj]
        bg_valid = np.bincount(g, minlength=nK)
        bg_hit = np.bincount(g[bo == T.HIT], minlength=nK)
        h = np.where(n_valid > 0, n_hit / np.maximum(n_valid, 1), 0.0)
        h_bg = np.where(bg_valid > 0, bg_hit / np.maximum(bg_valid, 1), 0.0)
        thr_local = oi[oo == T.THROUGH] - ctx["offsets"][own[oo == T.THROUGH]]
        thr_owner = own[oo == T.THROUGH]
        # carving looks at depth only: a colour-only through (depth agreed) is how a glossy or angled surface
        # looks from another side; on lap_in_1 (nothing moved) carving on them took ~half of every object
        dthr = (oo == T.THROUGH) & ~ocol
        dthr_local, dthr_owner = oi[dthr] - ctx["offsets"][own[dthr]], own[dthr]
        dhit = (oo == T.HIT) | ((oo == T.THROUGH) & ocol)
        dhit_local, dhit_owner = oi[dhit] - ctx["offsets"][own[dhit]], own[dhit]
        t = self.time_s(f)
        changes = []
        for k, u in enumerate(order):
            s = self.states[u]
            inf = int(n_hit[k] + n_thr[k])
            if inf < c["min_informative"]:
                continue
            # §3 prediction: P(still there) decays with the time since it was last confirmed
            dt_now = (t - s.t_conf_s) / SECONDS_PER_DAY
            dt_prev = (s.t_upd_s - s.t_conf_s) / SECONDS_PER_DAY
            ratio = T.survival(s.a, s.b, dt_now) / max(T.survival(s.a, s.b, dt_prev), 1e-12)
            s.L = T.logit(float(T.sigmoid(s.L)) * ratio)
            # frame discount within one look; restarts on a new look or when the evidence flips
            sign = 1 if n_hit[k] >= n_thr[k] else -1
            if f - s.last_informative > c["visit_gap_frames"] or sign != s.last_sign:
                s.m_visit = 0
            s.m_visit += 1
            w = _neff(s.m_visit, c["rho_f"]) - _neff(s.m_visit - 1, c["rho_f"])
            alpha = float(T.kish_alpha(inf, c["rho_c"]))
            # §7 gate
            if not c["gate"] or self._is_anchor(s):
                rho = 1.0
            else:
                ws, Ps, hs = [], [], []
                for v, wv in s.nbrs:
                    kv = ctx["k_of"].get(v)
                    if kv is not None:
                        ws.append(wv); Ps.append(self.states[v].P); hs.append(h[kv])
                if bg_valid[k] > 0:
                    ws.append(c["background_weight"]); Ps.append(1.0); hs.append(h_bg[k])
                rho = float(T.noisy_or(np.array(ws), np.array(Ps), np.array(hs))) if ws else 0.0
            pos = w * alpha * n_hit[k] * self.ell
            neg = -w * alpha * n_thr[k] * self.ell
            s.L = float(T.clip_logodds(s.L + pos + float(T.gated_absence(neg, rho, c["update"])), c["l_max"]))
            s.t_upd_s, s.last_sign, s.last_informative = t, sign, f
            mine = thr_owner == k
            if mine.any():
                np.maximum.at(s.covered, thr_local[mine], rho)
            if n_hit[k] / inf >= c["confirm_hit_share"]:
                s.t_conf_s, s.conf_frame = t, f
                s.covered[:] = 0.0
            coverage = float(s.covered.sum() / max(len(s.covered), 1))
            s.trajectory.append((f, round(s.P, 4), round(rho, 3), round(coverage, 3)))
            # carving: a present object whose part keeps being seen through
            if c["carve"] and s.label == "present" and rho >= c["carve_min_rho"] and n_hit[k] / inf >= 0.3:
                t_rows = dthr_local[dthr_owner == k]
                h_rows = dhit_local[dhit_owner == k]
                s.thr_votes[t_rows] += 1            # consecutive depth-throughs ...
                s.thr_votes[h_rows] = 0             # ... a depth-hit starts the run again
                s.judged_votes[t_rows] += 1
                s.judged_votes[h_rows] += 1
            # §8 Chow + coverage, acted on after commit_frames in a row
            if s.P > self.chow[1]:
                lab = "present"
            elif s.P < self.chow[0] and coverage >= c["v_min"]:
                lab = "absent"
            else:
                lab = "deferred"
            s.streak = s.streak + 1 if lab == s.streak_label else 1
            s.streak_label = lab
            if s.streak >= c["commit_frames"] and lab != s.label:
                changes.append((s, lab, rho, coverage))
        for s, lab, rho, coverage in changes:
            old = s.label
            s.label = lab
            if lab == "absent":
                self._mark_absent(s, f, rho, coverage)
            else:
                logger.info(f"[in-session] frame {f}: {self._label(s)} {old} -> {lab} (P {s.P:.2f})")
        if c["carve"]:
            for u in order:
                if u in self.states:
                    self._carve(self.states[u], f)

    def _carve(self, s: ObjState, f: int) -> None:
        """thr_votes is the run of consecutive depth-throughs (reset by a hit); judged_votes counts every depth
        look. A pushed object's old part flips from hit to through and stays; monocular surface layers
        alternate with the viewpoint."""
        c = self.cfg
        cand = np.where(s.thr_votes >= c["carve_min_votes"])[0]
        if len(cand) < c["carve_min_voxels"] or (s.carved + len(cand)) > c["carve_max_share"] * max(s.n_original, 1):
            return
        gone = s.idx[cand]
        keep = np.setdiff1d(s.idx, gone)
        with self.fusion._lock:
            s.obj["indexes"] = list(keep)
            if hasattr(self.fusion, "get_bounding_box") and len(keep):
                s.obj["bbox"] = self.fusion.get_bounding_box(list(keep))
        s.carved += len(cand)
        self._reload_voxels(s)
        self.stale_voxels.append((f, gone))
        self._event("carved", f, s, voxels=int(len(gone)), remaining=int(len(keep)))

    # ── absent, moved, removed ──

    def _mark_absent(self, s: ObjState, f: int, rho: float, coverage: float) -> None:
        with self.fusion._lock:
            objs = self.fusion.objects
            for k in range(len(objs)):
                if objs[k] is s.obj:
                    del objs[k]
                    break
        del self.states[s.uid]
        self.by_id.pop(id(s.obj), None)
        self.pool[s.uid] = s
        self.stale_voxels.append((f, s.idx.copy()))
        self._dirty = True
        s.history.append({"frame": f, "event": "absent"})
        self._event("absent", f, s, P=round(s.P, 4), rho=round(rho, 3), coverage=round(coverage, 3),
                    last_confirmed_frame=s.conf_frame)

    def _associate(self, f: int) -> None:
        """Pooled (absent) objects x objects first seen after the pooled one was last confirmed."""
        from scipy.optimize import linear_sum_assignment

        c = self.cfg
        absent = list(self.pool.values())
        cands = [s for s in self.states.values() if len(s.pts)]
        if not absent or not cands:
            return
        S = np.full((len(absent), len(cands)), -1.0)
        info = {}
        for a, o in enumerate(absent):
            eo = _embedding(o.obj)
            for b, n in enumerate(cands):
                if n.birth_frame <= o.conf_frame:  # seen while o was still confirmed in place: another object
                    continue
                cos = float(eo @ _embedding(n.obj))
                shp = shape_overlap(o.pts, n.pts, c["shape_distance_m"])
                S[a, b] = 0.3 * shp + 0.7 * cos
                info[a, b] = (cos, shp)
        ra, cb = linear_sum_assignment(-S)
        for a, b in zip(ra, cb):
            if S[a, b] >= c["delta"]:
                self._transfer(absent[a], cands[b], f, S[a, b], *info[a, b])

    def _transfer(self, o: ObjState, n: ObjState, f: int, score: float, cos: float, shp: float) -> None:
        """o (absent) is n: o's dict takes n's voxels and detections and replaces n in fusion.objects, so the
        node keeps o's identity, names and history."""
        old_centroid = o.centroid
        with self.fusion._lock:
            objs = self.fusion.objects
            k = next(i for i in range(len(objs)) if objs[i] is n.obj)
            for key, val in o.obj.items():  # keys only one side has would make DoVSG's merge fail
                if key not in n.obj and isinstance(val, (list, int)) and not isinstance(val, bool):
                    n.obj[key] = [] if isinstance(val, list) else 0
            o.obj["indexes"] = []
            merged = self.fusion.merge_obj_to_obj(o.obj, n.obj, run_dbscan=False)
            objs[k] = merged
        del self.pool[o.uid]
        del self.states[n.uid]
        self.by_id.pop(id(n.obj), None)
        o.obj = merged
        self._reload_voxels(o)
        o.n_original, o.carved = len(o.idx), 0
        t = self.time_s(f)
        o.L, o.t_conf_s, o.conf_frame, o.t_upd_s = self.cfg["l_max"], t, f, t
        o.label = o.streak_label = "present"
        o.streak = o.m_visit = 0
        self.states[o.uid] = o
        self.by_id[id(merged)] = o.uid
        dist = float(np.linalg.norm(np.asarray(o.centroid) - np.asarray(old_centroid)))
        kind = "moved" if dist >= self.cfg["move_min_distance_m"] else "reappeared"
        o.history.append({"frame": f, "event": kind, "from": old_centroid, "to": o.centroid})
        self._event(kind, f, o, from_centroid=old_centroid, to_centroid=o.centroid, distance_m=round(dist, 3),
                    score=round(float(score), 3), cosine=round(cos, 3), shape=round(shp, 3),
                    seen_at_new_place_from=n.birth_frame)

    # ── output ──

    def _label(self, s: ObjState) -> str:
        return f"{s.name or 'object'}#{s.uid}"

    def _event(self, kind: str, f: int, s: ObjState, **extra) -> None:
        s.name = _object_name(s.obj) or s.name
        e = {"event": kind, "frame": int(f), "time_s": round(self.time_s(f), 2), "object": s.uid,
             "name": s.name, "centroid": s.centroid, **extra}
        self.events.append(e)
        logger.info(f"[in-session] frame {f}: {self._label(s)} {kind} "
                    + json.dumps({k: v for k, v in extra.items()}))

    def stale_free_voxels(self) -> np.ndarray:
        """Voxels that left an object (moved / removed / carved), not observed again after that, and in no object
        now: delete them from the voxel map so navigation does not keep a ghost obstacle."""
        if not self.stale_voxels:
            return np.zeros(0, np.int64)
        owned = np.unique(np.concatenate([s.idx for s in self.states.values()])) if self.states \
            else np.zeros(0, np.int64)
        out = []
        for f, idx in self.stale_voxels:
            idx = idx[~np.isin(idx, owned)]
            out.append(idx[self.seen.last_seen(idx) <= f])
        return np.unique(np.concatenate(out))

    def object_records(self) -> list[dict]:
        rows = []
        for s in list(self.states.values()) + list(self.removed.values()):
            rows.append({"object": s.uid, "name": _object_name(s.obj) or s.name,
                         "status": "removed" if s.uid in self.removed else s.label, "P": round(s.P, 4),
                         "rate_per_day": round(s.a / s.b, 4), "anchor": self._is_anchor(s),
                         "first_frame": s.birth_frame, "last_confirmed_frame": s.conf_frame,
                         "centroid": s.centroid, "voxels": int(len(s.idx)), "carved_voxels": int(s.carved),
                         "history": s.history,
                         "belief": [{"frame": int(f), "P": p, "rho": r, "coverage": cv}
                                    for f, p, r, cv in s.trajectory[-300:]]})
        return rows

    def summary(self) -> dict:
        counts = {}
        for e in self.events:
            counts[e["event"]] = counts.get(e["event"], 0) + 1
        return {"settings": self.cfg, "counts": counts, "events": self.events, "objects": self.object_records(),
                "timings": {**self.timings, "evidence_s": round(self.timings["evidence_s"], 2),
                            "ms_per_judged_frame": round(1000 * self.timings["evidence_s"]
                                                         / max(self.timings["frames_judged"], 1), 1)}}

    # ── hand-over to case 2 (covis_gate's next visit) ──

    def final_ids(self, final_objects: list) -> dict:
        """uid -> class_id of the final scene-graph object holding most of its voxels (>= 30%)."""
        out = {}
        sets = [(o["class_id"], np.unique(np.asarray(o["indexes"], np.int64))) for o in final_objects]
        for s in self.states.values():
            if not len(s.idx):
                continue
            best, share = None, 0.0
            for cid, idx in sets:
                sh = float(np.isin(s.idx, idx, assume_unique=True).mean())
                if sh > share:
                    best, share = cid, sh
            if best is not None and share >= 0.3:
                out[s.uid] = best
        return out

    def export_dynamism(self, final_objects: list, scene_graph, path: Path, scene_name: str) -> dict:
        """<scene>_dynamism.json in covis_gate's format (dynamism.Dynamism). Every final object starts from the
        §3.4 table; an object seen moving during the session is updated with that move (dt = from first seen to
        the move), the others with "stayed" over the session. covis_gate's next visit (--memory <scene>) reads it,
        so tomorrow's prior already knows what moved today."""
        from dynamism import Dynamism

        from scene_graph.storage.serializer import scene_graph_to_relations

        c = self.cfg
        parents = {r["child"]: r["parent"] for r in scene_graph_to_relations(scene_graph)}
        t0 = c["session_time_days"]
        day = lambda f: t0 + self.time_s(f) / SECONDS_PER_DAY  # noqa: E731
        start = {s.uid: s.birth_frame for s in self.states.values()}
        dyn = Dynamism({"visit_time_days": t0, "visits": [], "objects": {}, "archived": {}})
        ids = self.final_ids(final_objects)
        by_cid = {}
        for uid, cid in ids.items():
            by_cid.setdefault(cid, []).append(self.states[uid])
        end_frame = max([s.last_informative for s in self.states.values()] + [0])
        for o in final_objects:
            cid = o["class_id"]
            dyn.add(o, day(min([start[s.uid] for s in by_cid.get(cid, [])] or [0])), c, parent=parents.get(cid))
            moves = sorted(h["frame"] for s in by_cid.get(cid, []) for h in s.history if h["event"] == "moved")
            for mf in moves:
                dyn.learn(cid, "moved", day(mf), c, parent=parents.get(cid))
            dyn.learn(cid, "present", day(end_frame), c, parent=None)
        for s in self.removed.values():
            key = f"removed_in_session_{s.uid}"
            dyn.add({"class_name": _object_name(s.obj) or "object", "class_id": key}, day(s.birth_frame), c,
                    parent=None)
            dyn.learn(key, "removed", day(s.history[-1]["frame"] if s.history else end_frame), c)
            dyn.archive(key)
        dyn.state["visits"].append({"t_days": day(end_frame), "scene_name": scene_name, "kind": "in_session",
                                    "events": {k: v for k, v in self.summary()["counts"].items()}})
        dyn.state["visit_time_days"] = day(end_frame)
        dyn.save(Path(path))
        return dyn.state
