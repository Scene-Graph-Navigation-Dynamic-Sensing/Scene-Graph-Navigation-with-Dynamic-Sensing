"""Frontier exploration for the first mapping run (FUEL-style, on a 2-D grid).

The robot starts in a room it has never seen. It must cover the floor and see
every object from close enough for the offline mapping to name it. Each round:

1. ExplorationGrid.integrate() adds the depth frames seen since the last
   round. Every cell keeps a log-odds value: unknown, free or occupied. Rays
   to floor points carve free space up to and including the hit; rays to
   obstacle points (height band) carve free space up to the hit and mark the
   hit occupied. Occupied hits closer than close_range also mark the cell
   "seen close".
2. Targets. First the frontiers: free cells next to unknown ones, grouped into
   clusters (frontier_clusters()). When no frontier is left, the quality
   pass: occupied cells facing free space that were never seen close.
3. One viewpoint (x, y, yaw) per cluster (best_viewpoint()): positions on
   rings around the cluster, reachable through traversable cells; the gain
   is how many target cells the camera's view cone would see.
4. The visiting order of the viewpoints is an open travelling-salesman tour
   from the robot (order_viewpoints()): edge cost max(path / speed,
   turn / turn rate), as in FUEL (Zhou et al., 2021). The robot walks to the
   first viewpoint only, then everything is planned again with the new frames
   (receding horizon).
5. Done when no target has a reachable viewpoint with enough gain.

Traversable cells keep hard_radius from occupied cells; cells closer than
soft_radius cost more to cross, so paths keep to the middle of gaps but
narrow gaps stay usable.

Pure numpy / scipy / scikit-image. plan_next() is the entry point;
scripts/explore_replay.py runs it on recorded frames.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from skimage.graph import MCP_Geometric

UNKNOWN, FREE, OCCUPIED = -1, 0, 1


def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------- the grid --

@dataclass
class ExplorationGrid:
    """Log-odds occupancy grid in the world (sim) frame. Cell (iy, ix) covers
    x in [x0 + ix*res, x0 + (ix+1)*res), likewise y."""

    origin: tuple[float, float]
    resolution: float
    logodds: np.ndarray
    close_seen: np.ndarray
    l_free: float = -0.7
    l_occ: float = 0.9
    l_min: float = -4.0
    l_max: float = 4.0
    threshold: float = 0.5
    floor_max: float = 0.08
    band: tuple[float, float] = (0.15, 1.4)
    max_range: float = 4.0
    close_range: float = 2.5
    footprint: float = 0.3

    @classmethod
    def around(cls, center_xy, half_size: float = 10.0, resolution: float = 0.05, **kw) -> "ExplorationGrid":
        n = int(math.ceil(2 * half_size / resolution))
        origin = (center_xy[0] - half_size, center_xy[1] - half_size)
        return cls(origin=origin, resolution=resolution, logodds=np.zeros((n, n), np.float32),
                   close_seen=np.zeros((n, n), bool), **kw)

    @property
    def shape(self):
        return self.logodds.shape

    def to_cell(self, xy) -> np.ndarray:
        """(N, 2) world x, y -> (N, 2) integer (ix, iy)."""
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        return np.floor((xy - np.asarray(self.origin)) / self.resolution).astype(np.int64)

    def to_xy(self, cells) -> np.ndarray:
        """(N, 2) integer (ix, iy) -> (N, 2) world x, y of the cell centres."""
        cells = np.atleast_2d(np.asarray(cells, dtype=float))
        return (cells + 0.5) * self.resolution + np.asarray(self.origin)

    def inside(self, cells) -> np.ndarray:
        cells = np.atleast_2d(cells)
        return (cells[:, 0] >= 0) & (cells[:, 0] < self.shape[1]) & (cells[:, 1] >= 0) & (cells[:, 1] < self.shape[0])

    def state(self) -> np.ndarray:
        """int8 grid: UNKNOWN, FREE or OCCUPIED."""
        s = np.full(self.shape, UNKNOWN, np.int8)
        s[self.logodds < -self.threshold] = FREE
        s[self.logodds > self.threshold] = OCCUPIED
        return s

    def integrate(self, camera_xyz, points, robot_xy=None) -> None:
        """Adds one depth frame. camera_xyz: the camera centre in the world;
        points (N, 3): world points the depth hit (task_planning.object_search
        camera_points_to_world). Each cell changes at most once per frame, and
        an occupied hit wins over a ray that passes through the same cell."""
        cam = np.asarray(camera_xyz, dtype=float)
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        is_floor = p[:, 2] <= self.floor_max
        is_obst = (p[:, 2] >= self.band[0]) & (p[:, 2] <= self.band[1])
        p, is_obst = p[is_floor | is_obst], is_obst[is_floor | is_obst]
        free_cells, occ_cells, close_cells = [], [], []
        if len(p):
            d = p[:, :2] - cam[:2]
            dist = np.linalg.norm(d, axis=1)
            far = dist > self.max_range
            scale = np.where(far, self.max_range / np.maximum(dist, 1e-9), 1.0)
            end = cam[:2] + d * scale[:, None]
            end_cell = self.to_cell(end)
            # one ray per (end cell, kind): rays to the same cell are the same in 2-D
            kind = np.where(far, 0, np.where(is_obst, 1, 0))     # 1 = ends on an obstacle
            key, first = np.unique(np.c_[end_cell, kind], axis=0, return_index=True)
            end, kind, dist = end[first], kind[first], np.minimum(dist[first], self.max_range)
            occ = end_cell[first][kind == 1]
            occ_cells.append(occ)
            close_cells.append(occ[dist[kind == 1] <= self.close_range])
            free_cells.append(self._ray_cells(cam[:2], end, stop_before_end=kind == 1))
        if robot_xy is not None:
            free_cells.append(self._disc_cells(robot_xy, self.footprint))
        flat = lambda cs: np.unique(self._flat(np.concatenate(cs))) if cs else np.zeros(0, np.int64)
        occ_f, free_f = flat(occ_cells), flat(free_cells)
        free_f = np.setdiff1d(free_f, occ_f, assume_unique=True)
        lo = self.logodds.reshape(-1)
        lo[free_f] = np.maximum(lo[free_f] + self.l_free, self.l_min)
        lo[occ_f] = np.minimum(lo[occ_f] + self.l_occ, self.l_max)
        if close_cells:
            self.close_seen.reshape(-1)[flat(close_cells)] = True

    def _flat(self, cells) -> np.ndarray:
        cells = np.asarray(cells, dtype=np.int64).reshape(-1, 2)
        cells = cells[self.inside(cells)]
        return cells[:, 1] * self.shape[1] + cells[:, 0]

    def _ray_cells(self, start_xy, ends, stop_before_end) -> np.ndarray:
        """Cells crossed by the rays start -> ends (sampled at res/2). With
        stop_before_end, the end's own cell is left out."""
        d = ends - start_xy
        length = np.linalg.norm(d, axis=1)
        n = int(np.ceil(length.max() / (0.5 * self.resolution))) + 1 if len(length) else 0
        if n == 0:
            return np.zeros((0, 2), np.int64)
        t = np.linspace(0.0, 1.0, n)
        pts = start_xy + d[:, None, :] * t[None, :, None]                      # (R, n, 2)
        cells = self.to_cell(pts.reshape(-1, 2)).reshape(len(ends), n, 2)
        same_as_end = np.all(cells == self.to_cell(ends)[:, None, :], axis=2)
        return cells[~(same_as_end & np.asarray(stop_before_end)[:, None])]

    def _disc_cells(self, xy, radius) -> np.ndarray:
        r = int(math.ceil(radius / self.resolution))
        c = self.to_cell(xy)[0]
        dx, dy = np.mgrid[-r:r + 1, -r:r + 1]
        m = dx ** 2 + dy ** 2 <= r ** 2
        return np.c_[c[0] + dx[m], c[1] + dy[m]]


def frame_to_grid(grid: ExplorationGrid, pose, depth, K, stride: int = 8, min_range: float = 0.3,
                  mount=None) -> None:
    """Adds one recorded frame (pose = (x, y, yaw, z[, roll, pitch]), depth in
    m along the optical axis, K = (fx, fy, cx, cy)) to the grid."""
    from task_planning.object_search import GO2_LEFT_CAMERA, base_rotation, camera_points_to_world
    mount = GO2_LEFT_CAMERA if mount is None else mount
    v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    d = depth[v, u]
    ok = np.isfinite(d) & (d > min_range)
    pts = camera_points_to_world(u[ok], v[ok], d[ok], pose, K, mount)
    cam = base_rotation(pose) @ np.asarray(mount, float) + np.array([pose[0], pose[1], pose[3]])
    grid.integrate(cam, pts, robot_xy=pose[:2])


# ---------------------------------------------------- where the robot can go --

@dataclass
class Traversability:
    """traversable: cells the robot centre may stand on; cost: per-cell cost
    (inf where not traversable); clearance: metres to the nearest occupied cell."""
    traversable: np.ndarray
    cost: np.ndarray
    clearance: np.ndarray


def traversability(state: np.ndarray, resolution: float, hard_radius: float = 0.25,
                   soft_radius: float = 0.45, soft_weight: float = 4.0) -> Traversability:
    """Free cells at least hard_radius from any occupied cell. Between
    hard_radius and soft_radius the cost rises linearly from 1 to
    1 + soft_weight, so a path keeps to the middle of a gap when it can.
    Unknown cells are not traversable, but they do not push the robot away:
    it must walk up to a frontier to see past it."""
    clearance = ndimage.distance_transform_edt(state != OCCUPIED) * resolution
    trav = (state == FREE) & (clearance >= hard_radius)
    span = max(soft_radius - hard_radius, 1e-6)
    cost = 1.0 + soft_weight * np.clip((soft_radius - clearance) / span, 0.0, 1.0)
    cost = np.where(trav, cost, np.inf)
    return Traversability(trav, cost, clearance)


def _snap(trav: np.ndarray, cell, max_cells: int = 20):
    """The traversable cell nearest to cell (ix, iy), within max_cells, or None."""
    ix, iy = int(cell[0]), int(cell[1])
    h, w = trav.shape
    if 0 <= iy < h and 0 <= ix < w and trav[iy, ix]:
        return ix, iy
    y0, y1, x0, x1 = max(iy - max_cells, 0), min(iy + max_cells + 1, h), max(ix - max_cells, 0), min(ix + max_cells + 1, w)
    sub = trav[y0:y1, x0:x1]
    if not sub.any():
        return None
    ys, xs = np.nonzero(sub)
    k = np.argmin((xs + x0 - ix) ** 2 + (ys + y0 - iy) ** 2)
    if (xs[k] + x0 - ix) ** 2 + (ys[k] + y0 - iy) ** 2 > max_cells ** 2:
        return None
    return int(xs[k] + x0), int(ys[k] + y0)


class PathField:
    """Shortest paths from one start cell over the traversability cost
    (skimage MCP: 8-connected, diagonal steps cost sqrt(2))."""

    def __init__(self, tr: Traversability, start_cell, resolution: float):
        self.resolution = resolution
        self.start = _snap(tr.traversable, start_cell)
        if self.start is None:
            self.dist = np.full(tr.cost.shape, np.inf)
            self._mcp = None
            return
        self._mcp = MCP_Geometric(tr.cost)
        cum, _ = self._mcp.find_costs([(self.start[1], self.start[0])])
        self.dist = cum * resolution         # weighted metres

    def path(self, cell) -> list[tuple[int, int]]:
        """Cells (ix, iy) from the start to cell, or [] when unreachable."""
        if self._mcp is None or not np.isfinite(self.dist[cell[1], cell[0]]):
            return []
        return [(c, r) for r, c in self._mcp.traceback((cell[1], cell[0]))]


# --------------------------------------------------------------- targets --

def frontier_mask(state: np.ndarray, min_hole_cells: int = 20) -> np.ndarray:
    """Free cells with an unknown 4-neighbour. Unknown holes of fewer than
    min_hole_cells cells (gaps between sparse depth rays far away) are not
    worth a trip and do not count."""
    unknown = state == UNKNOWN
    lab, n = ndimage.label(unknown)
    if n:
        sizes = np.bincount(lab.reshape(-1))
        small = sizes < min_hole_cells
        small[0] = False
        unknown = unknown & ~small[lab]
    near = ndimage.binary_dilation(unknown, structure=ndimage.generate_binary_structure(2, 1))
    return (state == FREE) & near


def quality_mask(state: np.ndarray, close_seen: np.ndarray) -> np.ndarray:
    """Occupied cells next to free space (a surface the camera can face) that
    were never seen from within close_range."""
    free_near = ndimage.binary_dilation(state == FREE, structure=np.ones((3, 3), bool))
    return (state == OCCUPIED) & free_near & ~close_seen


def clusters(mask: np.ndarray, min_cells: int = 8, max_extent_cells: int = 30) -> list[np.ndarray]:
    """8-connected groups of mask cells, each an (N, 2) array of (ix, iy).
    Groups smaller than min_cells are dropped. Groups longer than
    max_extent_cells along their main axis are split in two at the mean,
    again and again (FUEL does the same), so one long frontier along a wall
    gets several viewpoints."""
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), bool))
    out = []
    stack = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        stack.append(np.c_[xs, ys])
    while stack:
        c = stack.pop()
        if len(c) < min_cells:
            continue
        centred = c - c.mean(axis=0)
        if len(c) > 2:
            _, _, vt = np.linalg.svd(centred.astype(float), full_matrices=False)
            proj = centred @ vt[0]
        else:
            proj = centred[:, 0].astype(float)
        if proj.max() - proj.min() > max_extent_cells:
            stack += [c[proj < 0], c[proj >= 0]]
        else:
            out.append(c)
    return out


# ------------------------------------------------------------- viewpoints --

def visible_cells(state: np.ndarray, cell_xy, yaw: float, resolution: float, fov: float = math.radians(100),
                  max_range: float = 4.0, peek: float = 1.0, n_rays: int | None = None) -> np.ndarray:
    """Flat indices of the cells a camera at cell_xy (position in cell units:
    (ix + 0.5, iy + 0.5) is a cell centre) facing yaw would see in 2-D. A ray stops at the first occupied cell (which is
    seen). Unknown cells do not stop it, but it goes on for at most peek m
    after the first unknown cell: that is the area a frontier can reveal
    with some confidence."""
    if n_rays is None:
        n_rays = max(16, int(math.degrees(fov)))
    angles = yaw + np.linspace(-fov / 2, fov / 2, n_rays)
    step = 0.5 * resolution
    n = int(max_range / step)
    t = (np.arange(1, n + 1) * step)
    x = cell_xy[0] + np.cos(angles)[:, None] * t / resolution
    y = cell_xy[1] + np.sin(angles)[:, None] * t / resolution
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    h, w = state.shape
    inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    s = np.full(ix.shape, OCCUPIED, np.int8)
    s[inside] = state[iy[inside], ix[inside]]
    occ = s == OCCUPIED
    # visible up to and including the first occupied sample
    before_occ = np.cumsum(occ, axis=1) - occ == 0
    unk = s == UNKNOWN
    first_unk = np.where(unk.any(axis=1), unk.argmax(axis=1), n)
    within_peek = np.arange(n)[None, :] <= (first_unk + int(peek / step))[:, None]
    vis = before_occ & within_peek & inside
    return np.unique(iy[vis] * w + ix[vis])


@dataclass
class Viewpoint:
    cell: tuple[int, int]            # (ix, iy)
    xy: tuple[float, float]          # world
    yaw: float
    gain: int                        # target cells it sees
    cost: float                      # weighted path metres from the robot
    cluster: int = -1


def best_viewpoint(target_cells: np.ndarray, target_flat: np.ndarray, state: np.ndarray, tr: Traversability,
                   field_from_robot: PathField, grid: ExplorationGrid, radii=(0.8, 1.2, 1.6, 2.0, 2.5),
                   n_angles: int = 24, fov: float = math.radians(100), max_range: float = 4.0,
                   peek: float = 1.0, keep_ratio: float = 0.7, min_gain: int = 10) -> Viewpoint | None:
    """Best viewpoint for one cluster (target_cells (N, 2) ix, iy). Candidates
    sit on rings around the cluster centre, on reachable traversable cells,
    and face the centre. Of those whose gain (cluster-related target cells
    seen, target_flat = flat indices of all current targets) is at least
    keep_ratio of the best gain, the cheapest to reach wins."""
    res = grid.resolution
    centre = target_cells.mean(axis=0) + 0.5
    cands = []
    for r in radii:
        for a in np.linspace(0, 2 * np.pi, n_angles, endpoint=False):
            c = (int(centre[0] + np.cos(a) * r / res), int(centre[1] + np.sin(a) * r / res))
            if not (0 <= c[0] < state.shape[1] and 0 <= c[1] < state.shape[0]):
                continue
            if not tr.traversable[c[1], c[0]] or not np.isfinite(field_from_robot.dist[c[1], c[0]]):
                continue
            cands.append(c)
    if not cands:
        return None
    cands = list(dict.fromkeys(cands))
    best = []
    for c in cands:
        yaw = math.atan2(centre[1] - (c[1] + 0.5), centre[0] - (c[0] + 0.5))
        seen = visible_cells(state, (c[0] + 0.5, c[1] + 0.5), yaw, res, fov=fov, max_range=max_range, peek=peek)
        gain = int(np.intersect1d(seen, target_flat, assume_unique=True).size)
        best.append((gain, float(field_from_robot.dist[c[1], c[0]]), c, yaw))
    top = max(b[0] for b in best)
    if top < min_gain:
        return None
    gain, cost, c, yaw = min((b for b in best if b[0] >= keep_ratio * top), key=lambda b: b[1])
    xy = tuple(float(v) for v in grid.to_xy(c)[0])
    return Viewpoint(cell=c, xy=xy, yaw=float(yaw), gain=gain, cost=cost)


# ----------------------------------------------------------------- order --

def _edge_time(dist: float, yaw_a: float, yaw_b: float, speed: float, turn_rate: float) -> float:
    return max(dist / speed, abs(float(_wrap(yaw_b - yaw_a))) / turn_rate)


def order_viewpoints(robot_yaw: float, vps: list[Viewpoint], pair_dist: np.ndarray, speed: float = 0.4,
                     turn_rate: float = 0.8, exact_up_to: int = 10) -> list[int]:
    """Visiting order (indices into vps) of an open tour that starts at the
    robot. pair_dist[i, j]: path metres from viewpoint i to j; the robot's
    own distances are vps[i].cost. Exact (Held-Karp) up to exact_up_to
    viewpoints, else nearest neighbour + 2-opt."""
    n = len(vps)
    if n <= 1:
        return list(range(n))
    start = np.array([_edge_time(v.cost, robot_yaw, v.yaw, speed, turn_rate) for v in vps])
    T = np.array([[_edge_time(pair_dist[i, j], vps[i].yaw, vps[j].yaw, speed, turn_rate) if i != j else 0.0
                   for j in range(n)] for i in range(n)])
    if n <= exact_up_to:
        return _held_karp(start, T)
    return _two_opt(start, T, _nearest_neighbour(start, T))


def _held_karp(start: np.ndarray, T: np.ndarray) -> list[int]:
    n = len(start)
    full = 1 << n
    dp = np.full((full, n), np.inf)
    parent = np.full((full, n), -1, dtype=int)
    for j in range(n):
        dp[1 << j, j] = start[j]
    for mask in range(full):
        for j in range(n):
            if not (mask >> j) & 1 or not np.isfinite(dp[mask, j]):
                continue
            for k in range(n):
                if (mask >> k) & 1:
                    continue
                m2, c = mask | (1 << k), dp[mask, j] + T[j, k]
                if c < dp[m2, k]:
                    dp[m2, k], parent[m2, k] = c, j
    mask, j = full - 1, int(np.argmin(dp[full - 1]))
    order = []
    while j >= 0:
        order.append(j)
        mask, j = mask ^ (1 << j), parent[mask, j]
    return order[::-1]


def _tour_time(order, start, T) -> float:
    return start[order[0]] + sum(T[a, b] for a, b in zip(order, order[1:]))


def _nearest_neighbour(start, T) -> list[int]:
    left = set(range(len(start)))
    cur = int(np.argmin(start))
    order = [cur]
    left.remove(cur)
    while left:
        cur = min(left, key=lambda k: T[cur, k])
        order.append(cur)
        left.remove(cur)
    return order


def _two_opt(start, T, order) -> list[int]:
    best, improved = list(order), True
    while improved:
        improved = False
        for i, j in itertools.combinations(range(len(best)), 2):
            cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
            if _tour_time(cand, start, T) < _tour_time(best, start, T) - 1e-9:
                best, improved = cand, True
    return best


# ------------------------------------------------------------------ plan --

@dataclass
class Plan:
    phase: str                               # "frontier" or "quality"
    goal: Viewpoint
    path_xy: list[tuple[float, float]]       # world waypoints, robot -> goal (simplified)
    tour: list[Viewpoint]                    # all viewpoints in visiting order (goal first)
    n_clusters: int
    debug: dict = field(default_factory=dict)


@dataclass
class ExploreParams:
    hard_radius: float = 0.25
    soft_radius: float = 0.45
    min_cluster_m: float = 0.4           # frontier clusters shorter than this are noise
    max_cluster_m: float = 1.5
    min_gain: int = 40                   # unknown cells (0.1 m2 at 5 cm) a frontier viewpoint must reveal
    quality_min_gain: int = 6            # unseen surface cells (0.3 m of surface)
    fov_deg: float = 100.0               # ZED 2i left camera: 110 deg, minus a margin
    max_range: float = 4.0
    close_range: float = 2.5
    peek: float = 1.0
    speed: float = 0.4
    turn_rate: float = 0.8
    quality: bool = True
    skip_xy: list = field(default_factory=list)   # viewpoints already tried and failed
    skip_radius: float = 0.4


def _simplify(cells: list[tuple[int, int]], trav: np.ndarray) -> list[tuple[int, int]]:
    """Keeps a cell only where the straight line from the last kept one would
    leave the traversable cells."""
    if len(cells) <= 2:
        return list(cells)

    def clear(a, b):
        n = max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 2 + 1
        xs = np.round(np.linspace(a[0], b[0], n)).astype(int)
        ys = np.round(np.linspace(a[1], b[1], n)).astype(int)
        return bool(trav[ys, xs].all())

    out, i = [cells[0]], 0
    while i < len(cells) - 1:
        j = len(cells) - 1
        while j > i + 1 and not clear(cells[i], cells[j]):
            j -= 1
        out.append(cells[j])
        i = j
    return out


def plan_next(grid: ExplorationGrid, robot_pose, params: ExploreParams | None = None) -> Plan | None:
    """The next viewpoint to walk to, with the path there and the whole tour,
    or None when exploration is done. robot_pose = (x, y, yaw, ...)."""
    p = params or ExploreParams()
    res = grid.resolution
    state = grid.state()
    tr = traversability(state, res, p.hard_radius, p.soft_radius)
    robot_cell = grid.to_cell(robot_pose[:2])[0]
    field_r = PathField(tr, robot_cell, res)
    if field_r.start is None:
        return None
    fov = math.radians(p.fov_deg)
    min_cells = max(2, int(p.min_cluster_m / res))
    max_cells = max(min_cells + 1, int(p.max_cluster_m / res))

    phases = [("frontier", frontier_mask(state), p.min_gain, p.peek)]
    if p.quality:
        phases.append(("quality", quality_mask(state, grid.close_seen), p.quality_min_gain, 0.0))
    skip = np.asarray(p.skip_xy, float).reshape(-1, 2)
    for phase, mask, min_gain, peek in phases:
        if phase == "frontier":
            # gain counts the unknown cells a viewpoint would see, not the frontier cells
            target_flat = np.flatnonzero(state.reshape(-1) == UNKNOWN)
            rng = p.max_range
        else:
            target_flat = np.flatnonzero(mask.reshape(-1))
            rng = p.close_range
        groups = clusters(mask, min_cells=min_cells if phase == "frontier" else 3, max_extent_cells=max_cells)
        vps = []
        for k, g in enumerate(groups):
            # targets of this cluster: its own cells for quality; for a frontier,
            # the unknown cells within peek of it
            if phase == "frontier":
                near = np.zeros(state.shape, bool)
                near[g[:, 1], g[:, 0]] = True
                near = ndimage.binary_dilation(near, iterations=max(1, int(p.peek / res)))
                tf = np.intersect1d(target_flat, np.flatnonzero(near.reshape(-1)), assume_unique=True)
            else:
                tf = g[:, 1] * state.shape[1] + g[:, 0]
            vp = best_viewpoint(g, np.sort(tf), state, tr, field_r, grid, fov=fov, max_range=rng, peek=peek,
                                min_gain=min_gain)
            if vp is None:
                continue
            if len(skip) and np.min(np.linalg.norm(skip - np.asarray(vp.xy), axis=1)) < p.skip_radius:
                continue
            vp.cluster = k
            vps.append(vp)
        if not vps:
            continue
        pair = np.zeros((len(vps), len(vps)))
        for i, v in enumerate(vps):
            f = PathField(tr, v.cell, res)
            for j, w in enumerate(vps):
                pair[i, j] = f.dist[w.cell[1], w.cell[0]]
        pair = np.where(np.isfinite(pair), pair, 1e6)
        order = order_viewpoints(robot_pose[2], vps, pair, p.speed, p.turn_rate)
        goal = vps[order[0]]
        cells = _simplify(field_r.path(goal.cell), tr.traversable)
        path_xy = [tuple(float(v) for v in grid.to_xy(c)[0]) for c in cells]
        return Plan(phase=phase, goal=goal, path_xy=path_xy, tour=[vps[i] for i in order], n_clusters=len(groups),
                    debug={"mask": mask, "state": state, "traversable": tr.traversable})
    return None


def coverage(grid: ExplorationGrid) -> dict:
    """Known area (m2) and the share of occupied cells seen close."""
    s = grid.state()
    a = grid.resolution ** 2
    occ = s == OCCUPIED
    return {"free_m2": float((s == FREE).sum() * a), "occupied_m2": float(occ.sum() * a),
            "known_m2": float((s != UNKNOWN).sum() * a),
            "occupied_seen_close": float((grid.close_seen & occ).sum() / max(occ.sum(), 1))}
