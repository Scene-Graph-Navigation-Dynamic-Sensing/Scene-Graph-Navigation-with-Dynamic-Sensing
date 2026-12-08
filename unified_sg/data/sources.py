"""Episode readers beyond the dynamic Infinigen scenes, with the same interface the cache builder uses
(n_frames, K, W, H, rgb, depth, pose, pass_of, nodes, object_masks, events, name).

  replica:<scene>              Replica (NICE-SLAM renders), static. Instance masks: each depth pixel takes the object id
                               of the nearest vertex of the habitat instance mesh (within 3 cm).
  3rscan:<scan>                one 3RScan capture (real RGB-D, Tango), static.
  video:<dir>                  a recorded phone video (live/prep_video.py), Mask2Former masks, no ground truth
  3rscan:<reference>+<rescan>  the reference capture followed by a rescan of the same room taken later, put in the
                               reference's coordinates: objects the 3RScan metadata lists as moved are "move" events,
                               objects gone from the rescan are "remove" events, at the first rescan frame.
                               The rescan -> reference alignment is fitted on the objects that did not move (object
                               ids are shared across a room's scans): centroid Kabsch with outlier trimming, then ICP.

3RScan frames are stored rotated 90 degrees; they are turned upright here (image, depth, intrinsics and camera pose), so
the backbone sees upright images. Depth (224 x 172) is resized to the colour size (960 x 540, same field of view);
instance masks come from the annotated mesh (labels.instances.annotated.v2.ply) at depth resolution, resized the same way.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from unified_sg.data.dynamic_scenes import DEFAULT_ROOT, Episode

REPLICA_ROOT = Path.home() / "SceneGraphNav/datasets/replica"
RSCAN_ROOT = Path("/mnt/ravindu/rvk_HDD/Ravindu/datasets/3rscan")

NYU40 = ["unlabeled", "wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door", "window", "bookshelf", "picture",
         "counter", "blinds", "desk", "shelves", "curtain", "dresser", "pillow", "mirror", "floor mat", "clothes", "ceiling",
         "books", "refrigerator", "television", "paper", "towel", "shower curtain", "box", "whiteboard", "person",
         "night stand", "toilet", "sink", "lamp", "bathtub", "bag", "otherstructure", "otherfurniture", "otherprop"]
STUFF = {"wall", "floor", "ceiling", "other", "window", "door", "beam", "pillar", "undefined", "stair", "stairs",
         "rug", "mat", "blinds", "curtain", "panel", "vent", "wall-plug", "switch", "handrail", "pipe", "doorframe",
         "door frame", "window frame", "windows", "carpet", "shower curtain", "radiator", "heater", "object", "column",
         "railing", "otherstructure", "wall frame", "ceiling light", "light", "floor mat", "wall /other room", "item", "decoration", "bar",
         "rack", "cable", "socket", "power socket", "stand", "frame"}


def open_episode(name: str):
    if name.startswith("replica:"):
        return ReplicaEpisode(name.split(":", 1)[1])
    if name.startswith("3rscan:"):
        ids = name.split(":", 1)[1].split("+")
        return RScanEpisode(*ids)
    if name.startswith("det:"):                    # simulator frames, depth, poses + our own detector's masks
        e, _, m = name.split(":", 1)[1].partition("@")
        return DetEpisode(e, m or "yoloe_sam2")
    if name.startswith("video:"):                  # a prepared recording: outputs/unified_sg/video/<name>
        from unified_sg.live.video import VideoEpisode
        v, _, m = name.split(":", 1)[1].partition("@")          # video:<dir>[@<mask set>], e.g. @yoloe_sam2
        return VideoEpisode(f"outputs/unified_sg/video/{v}", f"masks_{m}" if m else "masks")
    return Episode(f"{DEFAULT_ROOT}/{name}")


def file_name(name: str) -> str:
    return name.replace(":", "__").replace("+", "--")


DET_DIR = "outputs/unified_sg/det"


class DetEpisode:
    """A dynamic_scenes episode (its RGB, ground-truth depth, camera poses, events) with masks from our own detector
    (live/segment_yoloe.py, run on the RGB frames) instead of the ground-truth instance masks.

    Each detection gets an object id for evaluation only: the ground-truth instance covering >= GT_SHARE of its mask
    (countable objects), else a unique id >= UNMATCHED (a detection of no annotated object). The tracker never sees it.
    Class = the detector's label. Overlapping per-box masks are made disjoint as in VideoEpisode."""
    GT_SHARE = 0.5
    UNMATCHED = 1_000_000

    def __init__(self, episode: str, masks: str = "yoloe_sam2"):
        self.gt = Episode(f"{DEFAULT_ROOT}/{episode}")
        self.K, self.W, self.H, self.n_frames = self.gt.K, self.gt.W, self.gt.H, self.gt.n_frames
        self.events = self.gt.events
        self.name = f"det:{episode}@{masks}"
        self.path = Path(DET_DIR) / episode
        self.mask_file = f"masks_{masks}"
        self._masks = None

    def pass_of(self, i):
        return self.gt.pass_of(i)

    def rgb(self, i):
        return self.gt.rgb(i)

    def depth(self, i):
        return self.gt.depth(i)

    def pose(self, i):
        return self.gt.pose(i)

    def _load(self):
        if self._masks is None:
            z = np.load(self.path / f"{self.mask_file}.npz", allow_pickle=True)
            self._masks = dict(frame=z["frame"], bits=z["bits"], label=z["label"], score=z["score"])
            self._rows = {}
            for r, f in enumerate(self._masks["frame"]):
                self._rows.setdefault(int(f), []).append(r)
        return self._masks

    def _ids(self, i):
        """row -> (eval object id, mask) for frame i, masks made disjoint (smallest mask wins a shared pixel)."""
        if getattr(self, "_memo", (None,))[0] == i:
            return self._memo[1]
        m = self._load()
        rows = self._rows.get(i, [])
        full = [np.unpackbits(m["bits"][r])[: self.H * self.W].reshape(self.H, self.W).astype(bool) for r in rows]
        if len(full) > 1:
            lab = np.full((self.H, self.W), -1, np.int32)
            for k in np.argsort([-f.sum() for f in full]):
                lab[full[k]] = k
            full = [(lab == k) if (lab == k).sum() >= 0.3 * f.sum() else np.zeros_like(f) for k, f in enumerate(full)]
        inst, gn = self.gt.instance(i), self.gt.nodes(i)
        out, used = [], set()
        for k in np.argsort([-f.sum() for f in full]) if full else []:   # larger mask first claims the object
            r, mk = rows[k], full[k]
            o = self.UNMATCHED + r
            if mk.any():
                v, c = np.unique(inst[mk], return_counts=True)
                j = int(np.argmax(c))
                g = int(v[j])
                if g != 0 and g not in used and g in gn and gn[g]["kind"] == "countable" and c[j] >= self.GT_SHARE * mk.sum():
                    o = g; used.add(g)
            out.append((r, o, mk))
        self._memo = (i, out)
        return out

    def nodes(self, i):
        m = self._load()
        return {o: {"class": str(m["label"][r]), "kind": "countable"} for r, o, _ in self._ids(i)}

    def object_masks(self, i, kinds=("countable",), min_px: int = 300):
        ids, masks = [], []
        for r, o, mk in self._ids(i):              # a second detection on one object keeps its own (unmatched) id
            if mk.sum() >= min_px:
                ids.append(o); masks.append(mk)
        return np.array(ids, np.int64), (np.stack(masks) if masks else np.zeros((0, self.H, self.W), bool))


class _Base:
    events: list = []

    def pass_of(self, i: int) -> int:
        return 0

    def object_masks(self, i: int, kinds=("countable",), min_px: int = 300):
        lab = self.labels(i)
        nodes = self.nodes(i)
        ids, masks = [], []
        for o in np.unique(lab):
            o = int(o)
            if o <= 0 or o not in nodes or nodes[o]["kind"] not in kinds:
                continue
            m = lab == o
            if m.sum() >= min_px:
                ids.append(o); masks.append(m)
        return np.array(ids, np.int64), (np.stack(masks) if masks else np.zeros((0, self.H, self.W), bool))


# ---------------------------------------------------------------- Replica
class ReplicaEpisode(_Base):
    W, H = 1200, 680
    FX = FY = 600.0
    CX, CY, DEPTH_SCALE, MAX_DIST = 599.5, 339.5, 6553.5, 0.03

    def __init__(self, scene: str):
        from plyfile import PlyData
        self.scene, self.name = scene, f"replica:{scene}"
        self.seq = REPLICA_ROOT / "nice_slam/Replica" / scene.replace("_", "")
        self.poses = np.loadtxt(self.seq / "traj.txt").reshape(-1, 4, 4)
        self.n_frames = len(self.poses)
        self.K = np.array([[self.FX, 0, self.CX], [0, self.FY, self.CY], [0, 0, 1]])
        base = REPLICA_ROOT / "extracted" / scene / "habitat"
        ply = PlyData.read(str(base / "mesh_semantic.ply"))
        v = ply["vertex"]
        xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
        lab = np.full(len(xyz), -1, np.int32)
        for idx, o in zip(ply["face"]["vertex_indices"], np.asarray(ply["face"]["object_id"], np.int32)):
            lab[idx] = o
        self.vlabel, self.tree = lab, cKDTree(xyz)
        info = json.load(open(base / "info_semantic.json"))
        cls = {c["id"]: c["name"] for c in info["classes"]}
        self._nodes = {o["id"]: {"class": cls.get(o["class_id"], "undefined")} for o in info["objects"]}
        for n in self._nodes.values():
            n["kind"] = "structural" if n["class"] in STUFF else "countable"
        self.events = []

    def rgb(self, i):
        return cv2.cvtColor(cv2.imread(str(self.seq / "results" / f"frame{i:06d}.jpg")), cv2.COLOR_BGR2RGB)

    def depth(self, i):
        d = cv2.imread(str(self.seq / "results" / f"depth{i:06d}.png"), cv2.IMREAD_UNCHANGED)
        return d.astype(np.float32) / self.DEPTH_SCALE

    def pose(self, i):
        return self.poses[i]

    def nodes(self, i):
        return self._nodes

    def labels(self, i, stride: int = 2):
        d = self.depth(i)[::stride, ::stride]
        v, u = np.mgrid[0:self.H:stride, 0:self.W:stride].astype(np.float32)
        p = np.stack([(u - self.CX) / self.FX * d, (v - self.CY) / self.FY * d, d], -1).reshape(-1, 3)
        c2w = self.poses[i]
        p = p @ c2w[:3, :3].T + c2w[:3, 3]
        ok = d.reshape(-1) > 0
        out = np.full(len(p), -1, np.int32)
        dist, nn = self.tree.query(p[ok], distance_upper_bound=self.MAX_DIST, workers=8)
        hit = np.isfinite(dist)
        sub = np.full(ok.sum(), -1, np.int32); sub[hit] = self.vlabel[nn[hit]]
        out[ok] = sub
        return cv2.resize(out.reshape(d.shape), (self.W, self.H), interpolation=cv2.INTER_NEAREST)


# ---------------------------------------------------------------- 3RScan
RZ = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], np.float64)   # camera axes after a 90 deg clockwise image turn


def _info(seq: Path) -> dict:
    d = {}
    for line in open(seq / "_info.txt"):
        if "=" in line:
            k, v = line.split("=", 1)
            d[k.strip()] = v.strip()
    return d


@lru_cache(maxsize=8)
def _scan(scan: str):
    """Mesh vertices + object ids, object classes, frames, intrinsics of one 3RScan capture."""
    d = RSCAN_ROOT / "3rscan_data" / scan
    with open(d / "labels.instances.annotated.v2.ply", "rb") as f:
        header, nv = [], 0
        while True:
            line = f.readline().decode().strip()
            header.append(line)
            if line.startswith("element vertex"):
                nv = int(line.split()[-1])
            if line == "end_header":
                break
        props = [h.split()[-1] for h in header if h.startswith("property") and "list" not in h]
        props = props[:props.index("RIO27") + 1] if "RIO27" in props else props
        arr = np.loadtxt(f, max_rows=nv)
    xyz = arr[:, :3].astype(np.float32)
    oid = arr[:, props.index("objectId")].astype(np.int32)
    try:
        seg = json.load(open(d / "semseg.v2.json"))
        cls = {g["objectId"]: g["label"] for g in seg["segGroups"]}
    except (json.JSONDecodeError, FileNotFoundError):       # some downloads have an empty semseg file: use the mesh's NYU40 labels
        nyu = arr[:, props.index("NYU40")].astype(np.int32)
        cls = {}
        for o in np.unique(oid):
            if o > 0:
                v = np.bincount(nyu[oid == o]).argmax()
                cls[int(o)] = NYU40[v] if 0 < v < len(NYU40) else "object"
    seq = d / "sequence"
    info = _info(seq)
    Kc = np.array([float(x) for x in info["m_calibrationColorIntrinsic"].split()]).reshape(4, 4)[:3, :3]
    Kd = np.array([float(x) for x in info["m_calibrationDepthIntrinsic"].split()]).reshape(4, 4)[:3, :3]
    frames = sorted(int(p.name.split("-")[1].split(".")[0]) for p in seq.glob("frame-*.color.jpg"))
    ok = lambda f: all((seq / f"frame-{f:06d}.{x}").exists() and (seq / f"frame-{f:06d}.{x}").stat().st_size > 0
                       for x in ("color.jpg", "depth.pgm", "pose.txt"))
    frames = [f for f in frames if ok(f)]           # partial downloads leave 0-byte files
    readable = lambda f: cv2.imread(str(seq / f"frame-{f:06d}.depth.pgm"), cv2.IMREAD_UNCHANGED) is not None \
        and cv2.imread(str(seq / f"frame-{f:06d}.color.jpg")) is not None
    while frames and not readable(frames[-1]):     # ... and a truncated file where the extraction stopped
        frames.pop()
    return dict(xyz=xyz, oid=oid, tree=cKDTree(xyz), cls=cls, seq=seq, Kc=Kc, Kd=Kd, frames=frames,
                Wc=int(info["m_colorWidth"]), Hc=int(info["m_colorHeight"]), shift=float(info["m_depthShift"]))


def _kind(label: str) -> str:
    return "structural" if label in STUFF else "countable"


def _kabsch(A, B):
    """R, t minimising |R A + t - B|."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def align_rescan(ref: str, rescan: str, moved: set):
    """4x4 rescan -> reference transform from the objects that did not move, and the median residual (m)."""
    a, b = _scan(ref), _scan(rescan)
    ids = [o for o in set(np.unique(a["oid"])) & set(np.unique(b["oid"])) if o > 0 and o not in moved]
    ca = np.array([a["xyz"][a["oid"] == o].mean(0) for o in ids])
    cb = np.array([b["xyz"][b["oid"] == o].mean(0) for o in ids])
    keep = np.ones(len(ids), bool)
    for _ in range(5):
        R, t = _kabsch(cb[keep], ca[keep])
        res = np.linalg.norm(cb @ R.T + t - ca, axis=1)
        keep = res < max(0.3, np.median(res) * 2)
    # ICP on the vertices of the static objects
    sa = np.isin(a["oid"], np.array(ids)[keep]); sb = np.isin(b["oid"], np.array(ids)[keep])
    rng = np.random.default_rng(0)
    A = a["xyz"][sa]; Bp = b["xyz"][sb]
    Bp = Bp[rng.choice(len(Bp), min(len(Bp), 20000), replace=False)]
    tree = cKDTree(A)
    for _ in range(15):
        X = Bp @ R.T + t
        dist, nn = tree.query(X)
        ok = dist < max(0.05, np.percentile(dist, 80))
        dR, dt = _kabsch(X[ok], A[nn[ok]])
        R, t = dR @ R, dR @ t + dt
    dist, _ = tree.query(Bp @ R.T + t)
    T = np.eye(4); T[:3, :3], T[:3, 3] = R, t
    return T, float(np.median(dist)), int(keep.sum())


@lru_cache(maxsize=1)
def rscan_meta():
    m = json.load(open(RSCAN_ROOT / "meta" / "3RScan.json"))
    moved, split, rescans = {}, {}, {}
    for r in m:
        split[r["reference"]] = r.get("type")
        rescans[r["reference"]] = [s["reference"] for s in r["scans"]]
        for s in r["scans"]:
            moved[(r["reference"], s["reference"])] = {int(x) if not isinstance(x, dict) else
                                                       int(x.get("instance_reference", -1)) for x in s.get("rigid", [])}
            split[s["reference"]] = r.get("type")
    return moved, split, rescans


class RScanEpisode(_Base):
    def __init__(self, ref: str, rescan: str | None = None):
        self.name = f"3rscan:{ref}" + (f"+{rescan}" if rescan else "")
        self.parts = [(ref, np.eye(4))]
        self.events = []
        if rescan:
            moved = rscan_meta()[0].get((ref, rescan), set())
            T, self.align_residual, self.align_objects = align_rescan(ref, rescan, moved)
            self.parts.append((rescan, T))
        self.index = [(p, f) for p, (s, _) in enumerate(self.parts) for f in _scan(s)["frames"]]
        self.n_frames = len(self.index)
        s0 = _scan(ref)
        self.W, self.H = s0["Hc"], s0["Wc"]                  # upright: width and height swap
        Kc = s0["Kc"]
        self.K = np.array([[Kc[1, 1], 0, (s0["Hc"] - 1) - Kc[1, 2]], [0, Kc[0, 0], Kc[0, 2]], [0, 0, 1]])
        self.parts_start = [next(i for i, (p, _) in enumerate(self.index) if p == k) for k in range(len(self.parts))]
        if rescan:
            a, b = _scan(ref), _scan(rescan)
            countable = lambda s: {o for o in np.unique(s["oid"]) if o > 0 and _kind(s["cls"].get(o, "object")) == "countable"}
            ca, cb = countable(a), countable(b)
            f0 = self.parts_start[1]
            mv = sorted(int(o) for o in moved if o in ca and o in cb)
            rm = sorted(int(o) for o in ca - cb)
            self.events = ([{"frame": f0, "type": "move", "objects": mv}] if mv else []) + \
                          ([{"frame": f0, "type": "remove", "objects": rm}] if rm else [])

    def _sf(self, i):
        p, f = self.index[i]
        return _scan(self.parts[p][0]), f, self.parts[p][1]

    def pass_of(self, i):
        return self.index[i][0]

    def rgb(self, i):
        s, f, _ = self._sf(i)
        im = cv2.cvtColor(cv2.imread(str(s["seq"] / f"frame-{f:06d}.color.jpg")), cv2.COLOR_BGR2RGB)
        return cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)

    def _depth_native(self, s, f):
        d = cv2.imread(str(s["seq"] / f"frame-{f:06d}.depth.pgm"), cv2.IMREAD_UNCHANGED).astype(np.float32)
        return d / s["shift"]

    def depth(self, i):
        s, f, _ = self._sf(i)
        d = cv2.resize(self._depth_native(s, f), (s["Wc"], s["Hc"]), interpolation=cv2.INTER_NEAREST)
        return cv2.rotate(d, cv2.ROTATE_90_CLOCKWISE)

    def pose(self, i):
        s, f, T = self._sf(i)
        c2w = np.loadtxt(s["seq"] / f"frame-{f:06d}.pose.txt").reshape(4, 4)
        out = T @ c2w
        out[:3, :3] = out[:3, :3] @ RZ.T
        return out

    def nodes(self, i):
        s, _, _ = self._sf(i)
        return {o: {"class": c, "kind": _kind(c)} for o, c in s["cls"].items()}

    def labels(self, i, max_dist: float = 0.05):
        s, f, _ = self._sf(i)
        d = self._depth_native(s, f)
        h, w = d.shape
        v, u = np.mgrid[0:h, 0:w].astype(np.float32)
        Kd = s["Kd"]
        p = np.stack([(u - Kd[0, 2]) / Kd[0, 0] * d, (v - Kd[1, 2]) / Kd[1, 1] * d, d], -1).reshape(-1, 3)
        c2w = np.loadtxt(s["seq"] / f"frame-{f:06d}.pose.txt").reshape(4, 4)     # the scan's own coordinates
        p = p @ c2w[:3, :3].T + c2w[:3, 3]
        ok = d.reshape(-1) > 0
        out = np.full(len(p), -1, np.int32)
        dist, nn = s["tree"].query(p[ok], distance_upper_bound=max_dist, workers=8)
        hit = np.isfinite(dist)
        sub = np.full(ok.sum(), -1, np.int32); sub[hit] = s["oid"][nn[hit]]
        out[ok] = sub
        lab = cv2.resize(out.reshape(h, w), (s["Wc"], s["Hc"]), interpolation=cv2.INTER_NEAREST)
        return cv2.rotate(lab, cv2.ROTATE_90_CLOCKWISE)
