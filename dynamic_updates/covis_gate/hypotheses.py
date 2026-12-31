"""Recognition-free change hypotheses (docs/research_plan_unrecognised_changes.md, M1-M3).

The detector does not name everything. What it misses still sits in the memory's voxel map as "background", and
covis uses the background only as a certifier (P = 1), so a change to an unnamed thing is never tested. New
geometry the detector does not name is found (targeted.novel_regions) and then dropped. This module keeps both:

  M1  clutter_clusters()     background voxels minus floor, walls and ceiling, grouped into anonymous objects
                             ("unknown_k"): something is here, we do not know what
  M2  (run_covis_update)     each anonymous object gets the same hit / through evidence, belief and Chow decision as
                             a named one; absent -> a "vanished" hypothesis
  M3  unexplained_regions()  new-geometry regions that no new-video detection explains -> "appeared" hypotheses

Everything here is numpy / scipy, on a coarse grid (hyp_grid_m), so it runs on the CPU in a second or two for a room.
Coordinates are the memory map's (gravity aligned, floor at z = 0).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

DEFAULTS = {
    "hypotheses": False,             # on: anonymous objects, vanished and appeared hypotheses (M1-M3)
    "hyp_grid_m": 0.02,              # background voxels are grouped on this grid
    "hyp_floor_band_m": 0.04,        # cells below this height are floor
    "hyp_floor_fit": False,          # on: that height is above the floor plane fitted to the map, not above z = 0 (on the
                                     # robot's maps the floor lay at 5-10 cm, so none of it was removed)
    "hyp_ceiling_m": 2.2,            # cells above this height are ceiling / structure
    "hyp_plane_dist_m": 0.03,        # RANSAC inlier distance for walls
    "hyp_plane_min_area_m2": 0.6,    # a vertical plane at least this big is a wall
    "hyp_plane_max_planes": 24,
    "hyp_wall_min_height_m": 1.2,
    "hyp_wall_min_fill": 0.2,
    "hyp_wall_margin_m": 0.15,       # a group this close to a wall plane ...
    "hyp_wall_thin_m": 0.08,         # ... and thinner than this along its normal is wall trim, not a thing
    "hyp_plane_iters": 300,
    "hyp_link_m": 0.04,              # cells closer than this belong to one anonymous object
    "hyp_min_cells": 12,             # an anonymous object has at least this many grid cells ...
    "hyp_min_extent_m": 0.05,        # ... is at least this big in its largest dimension ...
    "hyp_max_extent_m": 1.6,         # ... and at most this big (larger: structure, e.g. a wall the planes missed)
    "hyp_max_objects": 400,          # the largest ones are kept if there are more
    "hyp_fragment_m": 0.04,          # a group with at least hyp_fragment_share of its cells this close to one named
    "hyp_fragment_share": 1.1,       # object's voxels is a leftover piece of that object (above 1: off; 0.5-0.8 lost
                                     # small things next to named ones on Infinigen, so off by default)
    "hyp_split_depth": 10,           # a too-big group loses its planes (shelf boards, table tops, side panels) ...
    "hyp_split_plane_min_m2": 0.04,  # ... of at least this area ...
    "hyp_split_plane_dist_m": 0.015, # ... (inliers this close), one at a time, at most this many
    "hyp_prior_P": 0.5,              # prior presence of an anonymous object (no move rate is known for it)
    "hyp_novel_points_per_frame": 60000,  # new geometry for "appeared": denser than the detection-window search
    "hyp_novel_frame_stride": 2,
    "hyp_novel_min_voxels": 25,      # 25 cells of 2 cm: a cup's visible side
    "hyp_novel_min_frames": 3,
    "hyp_seen_free_share": 0.5,      # an appeared region needs at least this share of its points seen THROUGH by
    "hyp_seen_free_slack_m": 0.10,   # some memory frame (memory depth beyond the point by this): it was empty then,
    "hyp_seen_free_stride": 2,       # not just never looked at (every n-th memory frame is checked)
    "hyp_vanish_regions": True,      # vanished REGIONS: background voxels the new visit saw through, grouped
    "hyp_vanish_min_frames": 3,      # a voxel seen through in at least this many frames ...
    "hyp_vanish_through_share": 0.7, # ... and through in at least this share of its hit + through frames
    "hyp_vanish_min_cells": 8,       # a region has at least this many 2 cm cells (a cup's visible side is ~20)
    "hyp_vanish_link_m": 0.04,
    "hyp_vanish_within_anonymous": True,  # only inside anonymous objects (structure already removed there)
    "hyp_vanish_colour": True,       # False: a surface still in place with another colour did not vanish (real lighting)
    "hyp_memory_share": 0.0,         # > 0: only voxels the memory's own frames confirm at least this often can vanish
    "hyp_drop_people": False,        # voxels that were a person in the memory's frames cannot vanish (people.py)
    "hyp_people_halo_m": 0.0,        # ... nor those this close to one: a mask misses the blurred edges of moving legs
    "hyp_absent_min_voxels": 0,      # an anonymous object is only "absent" when at least this many of its voxels were judged
    "hyp_explain_distance_m": 0.05,  # a new-geometry point this close to a new-video object is explained by it
    "hyp_explained_share": 0.3,      # a region with at least this share explained is not a hypothesis
    "hyp_support_gap_m": 0.08,       # support: what lies at most this far below the object's bottom
}


# ─── grid helpers ───

def _cells(pts: np.ndarray, grid: float) -> tuple[np.ndarray, np.ndarray]:
    """Unique grid cells of pts and, per point, the row of its cell."""
    keys = np.floor(pts / grid).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    return uniq, inv.ravel()


def _fit_plane(p: np.ndarray, rng, iters: int, dist: float):
    """Best plane by RANSAC: (normal, d, inlier mask) with normal . x + d = 0, or None."""
    if len(p) < 3:
        return None
    best, best_n = None, 0
    for _ in range(iters):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n = n / norm
        d = -float(n @ a)
        inl = np.abs(p @ n + d) < dist
        k = int(inl.sum())
        if k > best_n:
            best, best_n = (n, d, inl), k
    return best


def _plane_area(p: np.ndarray, n: np.ndarray, grid: float) -> tuple[float, float, float]:
    """(covered area, bounding area, height span) of points p on the plane with normal n, on the grid."""
    u = np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    uv = np.stack([p @ u, p @ v], 1)
    covered = len(np.unique(np.floor(uv / grid).astype(np.int64), axis=0)) * grid * grid
    span = uv.max(0) - uv.min(0) + grid
    return covered, float(span[0] * span[1]), float(p[:, 2].max() - p[:, 2].min() + grid)


def height_above_floor(xyz: np.ndarray, cfg: dict, seed: int = 0) -> np.ndarray:
    """(N,) height of each cell above the floor: the near-horizontal plane (at most 3 degrees) within 0.3 m of z = 0 with
    the most cells, if it covers hyp_plane_min_area_m2. Otherwise, or with hyp_floor_fit off, the cell's own z."""
    z = xyz[:, 2]
    low = xyz[np.abs(z) < 0.3]
    if not cfg.get("hyp_floor_fit") or len(low) < 100:
        return z
    grid, dist = cfg["hyp_grid_m"], cfg["hyp_split_plane_dist_m"]
    rng = np.random.default_rng(seed)
    some = low if len(low) <= 20000 else low[rng.choice(len(low), 20000, replace=False)]
    best, plane = 0, None
    for _ in range(cfg["hyp_plane_iters"]):
        a, b, c = some[rng.choice(len(some), 3, replace=False)]
        n = np.cross(b - a, c - a)
        size = np.linalg.norm(n)
        if size < 1e-6 or abs(n[2]) / size < np.cos(np.radians(3)):
            continue
        n = n * np.sign(n[2]) / size
        k = int((np.abs((some - a) @ n) < dist).sum())
        if k > best:
            best, plane = k, (n, a)
    if plane is None:
        return z
    n, a = plane
    on = low[np.abs((low - a) @ n) < dist]
    c = on.mean(0)
    n = np.linalg.svd((on - c).T @ (on - c))[2][2]          # refined on every inlier
    n = n * np.sign(n[2])
    if len(np.unique(np.floor(on[:, :2] / grid).astype(np.int64), axis=0)) * grid * grid < cfg["hyp_plane_min_area_m2"]:
        return z
    return (xyz - c) @ n


def structure_mask(cells_xyz: np.ndarray, cfg: dict, seed: int = 0, walls: list | None = None) -> np.ndarray:
    """Cells (centres, metres) that are floor, ceiling or a wall: a vertical plane that covers at least
    hyp_plane_min_area_m2, is at least hyp_wall_min_height_m tall, and fills at least hyp_wall_min_fill of its
    bounding rectangle (the front edges of a shelf's boards line up too, but fill little of theirs)."""
    grid = cfg["hyp_grid_m"]
    z = cells_xyz[:, 2]
    struct = (height_above_floor(cells_xyz, cfg, seed) < cfg["hyp_floor_band_m"]) | (z > cfg["hyp_ceiling_m"])
    rng = np.random.default_rng(seed)
    min_cells = cfg["hyp_plane_min_area_m2"] / (grid * grid)
    rest = np.where(~struct)[0]
    for _ in range(cfg["hyp_plane_max_planes"]):
        if len(rest) < min_cells:
            break
        sample = rest if len(rest) <= 20000 else rng.choice(rest, 20000, replace=False)
        fit = _fit_plane(cells_xyz[sample], rng, cfg["hyp_plane_iters"], cfg["hyp_plane_dist_m"])
        if fit is None:
            break
        n, d, _ = fit
        inl = np.abs(cells_xyz[rest] @ n + d) < cfg["hyp_plane_dist_m"]
        if inl.sum() < min_cells:
            break
        covered, bound, height = _plane_area(cells_xyz[rest[inl]], n, grid)
        if (abs(n[2]) < 0.3 and covered >= cfg["hyp_plane_min_area_m2"] and height >= cfg["hyp_wall_min_height_m"]
                and covered >= cfg["hyp_wall_min_fill"] * bound):
            struct[rest[inl]] = True             # a wall
            if walls is not None:
                walls.append((n, d))
        rest = rest[~inl]                        # else (a table top, a shelf's edges): not structure, look further
    return struct


def _on_wall(c: np.ndarray, walls: list, cfg: dict) -> bool:
    """A thin thing flat against a wall plane (window frame, skirting board, trim): at least 80% of its cells within
    hyp_wall_margin_m of the plane and less than hyp_wall_thin_m thick along its normal."""
    for n, d in walls:
        dist = c @ n + d
        if np.mean(np.abs(dist) <= cfg["hyp_wall_margin_m"]) >= 0.8 and np.ptp(dist) < cfg["hyp_wall_thin_m"]:
            return True
    return False


def _components(cells: np.ndarray, link_cells: int) -> np.ndarray:
    """Connected components of integer cells, linking cells up to link_cells apart. Returns a label per cell."""
    lo = cells.min(0)
    c = cells - lo
    shape = c.max(0) + 1
    occ = np.zeros(shape, bool)
    occ[tuple(c.T)] = True
    grown = ndimage.binary_dilation(occ, iterations=max(0, link_cells - 1)) if link_cells > 1 else occ
    lab, _ = ndimage.label(grown, structure=np.ones((3, 3, 3), bool))
    return lab[tuple(c.T)] - 1


# ─── M1: anonymous objects in the memory ───

def _strip_plane(centres: np.ndarray, cfg: dict, seed: int = 0) -> np.ndarray | None:
    """Mask of the cells NOT on the biggest plane, or None when no plane of hyp_split_plane_min_m2 is left."""
    grid = cfg["hyp_grid_m"]
    rng = np.random.default_rng(seed)
    sample = np.arange(len(centres)) if len(centres) <= 20000 else rng.choice(len(centres), 20000, replace=False)
    fit = _fit_plane(centres[sample], rng, cfg["hyp_plane_iters"], cfg["hyp_split_plane_dist_m"])
    if fit is None:
        return None
    n, d, _ = fit
    inl = np.abs(centres @ n + d) < cfg["hyp_split_plane_dist_m"]
    if inl.sum() * grid * grid < cfg["hyp_split_plane_min_m2"]:
        return None
    return ~inl


def _groups(cells: np.ndarray, centres: np.ndarray, rows: np.ndarray, cfg: dict, link: int, depth: int) -> list:
    """Connected groups (arrays of rows into cells) of at least hyp_min_cells and at most hyp_max_extent_m. A bigger
    group loses its biggest plane (a shelf board, a table top, a side panel) and is grouped again with a tight link,
    one plane at a time, at most `depth` planes deep: so it stops as soon as the pieces are object-sized."""
    if len(rows) == 0:
        return []
    lab = _components(cells[rows], link)
    out = []
    for k in np.unique(lab):
        mine = rows[lab == k]
        if len(mine) < cfg["hyp_min_cells"]:
            continue
        ext = centres[mine].max(0) - centres[mine].min(0) + cfg["hyp_grid_m"]
        if ext.max() <= cfg["hyp_max_extent_m"]:
            out.append(mine)
        elif depth > 0:
            keep = _strip_plane(centres[mine], cfg, seed=depth)
            if keep is not None:
                out += _groups(cells, centres, mine[keep], cfg, 1, depth - 1)
    return out


def clutter_clusters(pts: np.ndarray, owner: np.ndarray, cfg: dict, background_code: int = -1) -> list[dict]:
    """Anonymous objects from the background voxels.

    pts: (N, 3) memory voxel centres; owner: (N,) object index per voxel, background_code for voxels in no object.
    Returns [{"id", "rows" (voxel rows), "centroid", "extent", "bottom_z", "cells"}], largest first."""
    bg_rows = np.where(owner == background_code)[0]
    if len(bg_rows) == 0:
        return []
    grid = cfg["hyp_grid_m"]
    cells, inv = _cells(pts[bg_rows], grid)
    centres = (cells + 0.5) * grid
    walls = []
    struct = structure_mask(centres, cfg, walls=walls)
    keep = np.where(~struct)[0]
    if len(keep) == 0:
        return []
    groups = _groups(cells, centres, keep, cfg, max(1, int(round(cfg["hyp_link_m"] / grid))), cfg["hyp_split_depth"])
    named = np.where(owner >= 0)[0]
    tree = cKDTree(pts[named]) if len(named) and cfg["hyp_fragment_share"] <= 1 else None
    out = []
    for mine in groups:
        c = centres[mine]
        ext = c.max(0) - c.min(0) + grid
        if ext.max() < cfg["hyp_min_extent_m"] or _on_wall(c, walls, cfg):
            continue
        if tree is not None:
            d, j = tree.query(c, k=1, distance_upper_bound=cfg["hyp_fragment_m"])
            near = np.isfinite(d)
            if near.any() and np.bincount(owner[named[j[near]]]).max() >= cfg["hyp_fragment_share"] * len(c):
                continue
        rows = bg_rows[np.isin(inv, mine)]
        p = pts[rows]
        out.append({"rows": rows, "centroid": p.mean(0), "extent": ext, "bottom_z": float(p[:, 2].min()),
                    "cells": int(len(mine))})
    out.sort(key=lambda h: -len(h["rows"]))
    out = out[:cfg["hyp_max_objects"]]
    for k, h in enumerate(out):
        h["id"] = f"unknown_{k}"
    return out


def support_of(centroid, extent, bottom_z: float, object_pts: dict, cfg: dict, root_id: str = "floor_0") -> str:
    """What the thing rests on: the named object with most points just below its bottom, inside its footprint;
    the floor when it is near z = 0 or nothing is found."""
    if bottom_z < cfg["hyp_support_gap_m"]:
        return root_id
    c, half = np.asarray(centroid, float), np.asarray(extent, float) / 2 + 0.02
    best, best_n = root_id, 0
    for name, p in object_pts.items():
        if len(p) == 0:
            continue
        m = ((np.abs(p[:, 0] - c[0]) <= half[0]) & (np.abs(p[:, 1] - c[1]) <= half[1])
             & (p[:, 2] <= bottom_z + 0.02) & (p[:, 2] >= bottom_z - cfg["hyp_support_gap_m"]))
        k = int(m.sum())
        if k > best_n:
            best, best_n = name, k
    return best


def anonymous_owner(n_points: int, owner: np.ndarray, clusters: list[dict], background_code: int = -1) -> np.ndarray:
    """Owner array for the anonymous objects' evidence pass: k for cluster k's voxels, background_code for the
    remaining background (the certifier), -2 for named objects' voxels (no part of this pass)."""
    out = np.where(owner == background_code, background_code, -2).astype(np.int64)
    for k, h in enumerate(clusters):
        out[h["rows"]] = k
    return out


# ─── M3: new geometry no detection explains ───

def unexplained_regions(region_points: list[np.ndarray], regions: list[dict], obs_pts: list[np.ndarray],
                        cfg: dict) -> list[dict]:
    """regions: targeted.novel_regions()["regions"]; region_points: their points (same order), memory coordinates;
    obs_pts: every new-video object's points (memory coordinates). A region is explained when at least
    hyp_explained_share of its points lie within hyp_explain_distance_m of some new-video object."""
    tree = cKDTree(np.concatenate(obs_pts)) if obs_pts and sum(len(p) for p in obs_pts) else None
    out = []
    for r, p in zip(regions, region_points):
        if len(p) == 0:
            continue
        share = 0.0
        if tree is not None:
            d, _ = tree.query(p, k=1, distance_upper_bound=cfg["hyp_explain_distance_m"])
            share = float(np.isfinite(d).mean())
        if share >= cfg["hyp_explained_share"]:
            continue
        ext = p.max(0) - p.min(0) + cfg.get("novel_voxel_m", 0.02)
        out.append({"centroid": p.mean(0), "extent": ext, "bottom_z": float(p[:, 2].min()),
                    "voxels": int(r.get("voxels", len(p))), "frames_seeing": int(r.get("frames_seeing", 0)),
                    "best_frame": r.get("best_frame"), "explained_share": round(share, 3), "points": p})
    return out


def through_depth(point: np.ndarray, valid: np.ndarray, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Depth for the seen-through test: the nearest depth in each k x k window of the valid pixels. A flying pixel
    at a depth edge (half-way between foreground and background) cannot make a point look seen through, since the
    foreground is in its window; a slanted surface still counts. edge_free_mask drops slanted surfaces as well:
    from the Go2's 0.5 m camera the floor beyond about 1 m (5 x 5 depth spread ~7 % of the depth), so no floor
    cell of room_0 read as seen empty and nothing put on the floor could be "appeared"."""
    import cv2

    z = np.where(valid, point[..., 2], 1e6).astype(np.float32)
    zmin = cv2.erode(z, np.ones((k, k), np.uint8))
    return zmin, valid & (zmin < 1e5)


def seen_free_share(points: list[np.ndarray], frames, K: np.ndarray, slack: float) -> list[float]:
    """Per region (points in the memory map's frame): the share of its points that at least one memory frame saw
    through: in view, and the memory depth at that pixel is beyond the point by more than `slack`. New geometry in
    space the memory never observed (another room, behind furniture) is not evidence that something appeared.

    frames: iterable of (c2w 4x4 pose, depth HxW, valid HxW) in the memory map's frame; K: 3x3 for that depth."""
    if not points:
        return []
    allp = np.concatenate(points)
    seen = np.zeros(len(allp), bool)
    for pose, depth, valid in frames:
        c = (allp - pose[:3, 3]) @ pose[:3, :3]
        z = c[:, 2]
        ok = np.where((z > 0.05) & ~seen)[0]
        if len(ok) == 0:
            continue
        u = np.round(c[ok, 0] / z[ok] * K[0, 0] + K[0, 2]).astype(int)
        v = np.round(c[ok, 1] / z[ok] * K[1, 1] + K[1, 2]).astype(int)
        h, w = depth.shape
        inn = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        ok, u, v = ok[inn], u[inn], v[inn]
        through = valid[v, u] & (depth[v, u] > z[ok] + slack)
        seen[ok[through]] = True
    out, a = [], 0
    for p in points:
        out.append(float(seen[a:a + len(p)].mean()) if len(p) else 0.0)
        a += len(p)
    return out


def vanished_regions(pts: np.ndarray, owner: np.ndarray, totals: np.ndarray, reliable: np.ndarray, cfg: dict,
                     background_code: int = -1, taken: np.ndarray | None = None,
                     within: np.ndarray | None = None) -> list[dict]:
    """Memory geometry no named object owns that the new visit saw THROUGH: the voxel-scale mirror of appeared
    regions. A group (anonymous object) can stay "present" while a cup on it is gone; its voxels cannot.

    totals: (N, 3) per-voxel frame counts [hit, through, occluded] (evidence.gather "voxel_totals").
    taken: optional (N,) bool, voxels already explained (an anonymous object decided absent): left out.
    within: optional (N,) bool, the only voxels allowed: the anonymous objects' voxels, so floor, walls and windows
    (seen past at grazing angles and through glass: most of the false regions on Infinigen) are already out.
    Returns [{"rows", "centroid", "extent", "bottom_z", "through_frames", "through_share"}], largest first."""
    hit, thr = totals[:, 0].astype(float), totals[:, 1].astype(float)
    share = np.divide(thr, hit + thr, out=np.zeros_like(thr), where=(hit + thr) > 0)
    cand = (owner == background_code) & reliable & (thr >= cfg["hyp_vanish_min_frames"]) \
        & (share >= cfg["hyp_vanish_through_share"])
    if taken is not None:
        cand &= ~taken
    if within is not None:
        cand &= within
    rows = np.where(cand)[0]
    if len(rows) == 0:
        return []
    grid = cfg["hyp_grid_m"]
    cells, inv = _cells(pts[rows], grid)
    lab = _components(cells, max(1, int(round(cfg["hyp_vanish_link_m"] / grid))))
    out = []
    for k in np.unique(lab):
        mine = np.where(lab == k)[0]
        if len(mine) < cfg["hyp_vanish_min_cells"]:
            continue
        r = rows[np.isin(inv, mine)]
        p = pts[r]
        out.append({"rows": r, "centroid": p.mean(0), "extent": p.max(0) - p.min(0) + grid,
                    "bottom_z": float(p[:, 2].min()), "through_frames": float(np.median(thr[r])),
                    "through_share": float(share[r].mean()), "cells": int(len(mine))})
    out.sort(key=lambda h: -len(h["rows"]))
    return out


def near_any(pts: np.ndarray, others: np.ndarray, radius: float) -> np.ndarray:
    """(N,) bool: pts within radius of one of others."""
    from scipy.spatial import cKDTree

    if len(others) == 0 or radius <= 0:
        return np.zeros(len(pts), bool)
    return np.isfinite(cKDTree(others).query(pts, distance_upper_bound=radius)[0])


def judged_voxels(rows: np.ndarray, totals: np.ndarray, solid: np.ndarray, min_frames: int) -> int:
    """How many of an object's voxels count (solid) and were hit or seen through in at least min_frames frames."""
    return int((solid[rows] & (totals[rows, 0] + totals[rows, 1] >= min_frames)).sum())


def presence_from_support(frames_seeing: int, min_frames: int) -> float:
    """A rough presence probability for an appeared region from how many frames saw it: min_frames -> 0.6,
    twice that -> ~0.8, saturating at 0.95."""
    if frames_seeing <= 0:
        return 0.5
    return float(min(0.95, 1.0 - 0.4 * (min_frames / max(frames_seeing, min_frames)) ** 1.0))


def to_json(h: dict, kind: str, **extra) -> dict:
    """A hypothesis as stored in <scene>_hypotheses.json."""
    out = {"id": h.get("id"), "kind": kind,
           "centroid": np.round(np.asarray(h["centroid"], float), 3).tolist(),
           "extent": np.round(np.asarray(h["extent"], float), 3).tolist(),
           "size_m": round(float(np.max(h["extent"])), 3)}
    out.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in extra.items()})
    return out
