"""Geometric relations beyond the support tree: walls as anchors, plus
"attached to", "above" and "leaning against".

The tree built by dovsg_relations.py gives every object exactly one parent
(on / inside / belongs). The relations here are extra typed edges kept beside
the tree, in `graph.relations`, as {"subject", "predicate", "object", ...}.
An object can have any number of them. The tree is never changed, so the
support results stay exactly as before.

Everything assumes the gravity-aligned world the tree uses (z up, floor at
z = 0).

walls      Mask2Former drops walls before fusion, so they are found again here
           from the voxel map: RANSAC for vertical planes over the scene
           points that belong to no object instance. A plane is kept when its
           inliers span at least `wall_min_height_m` in height and cover at
           least `wall_min_area_m2`. Walls are ids "wall_0", "wall_1", ... in
           `graph.walls`; they are anchors for edges, not tree nodes.
           In a scene update the memory's walls are kept with their ids
           (`wall_update: keep`), or RANSAC runs again and the planes are
           matched to them (`refit`; relation_updates.match_walls), so an
           edge to "wall_2" means the same wall in every visit.

attached to
           For objects with no measured support from below: tree relation
           None ("support unknown"), or "on" the floor root while the object's
           lowest point is above `stand_floor_threshold` (DoVSG's "unseen
           legs" case). The object is attached to the wall or object that the
           largest share of its points lies within `contact_m` of, if that
           share is at least `attach_min_contact`, and that anchor reaches at
           least the object's mid-height (so it holds the object from the
           side or above, not from below). The object's lowest point must be
           at least `attach_min_height_m` up, and nothing may lie under its
           footprint closer than `attach_min_clearance_m`: a pillow or bag
           the tree left "support unknown" on a bed or sofa rests on it, a
           lamp whose base the camera missed stands on the floor; neither is
           attached. Contact with a wall is measured to its plane (within the
           wall's extent), not to its points: a scan has no wall surface
           behind a mirror or picture. A picture on a wall has
           nearly all its points at the wall; a table pushed against a wall
           has only its back edge there.
           Flush with a wall: an object on the floor (or with no support)
           that is at least `attach_flush_min_height_m` tall and has at least
           `attach_flush_min_share` of its points within
           `attach_flush_max_depth_m` of a wall plane is attached to that
           wall too: a door, window, curtain or blind reaches the floor but
           hangs on the wall. The tree keeps its "on floor"; this is a side
           edge. A nightstand or table by the wall is too deep to be flush.
           Against a wall (`attach_wall_share`, off by default): an object with
           at least that share of its points within `contact_m` of a wall is
           attached to it, and the tree drops its "on", unless its support's
           top is at its base (a socket behind a table hangs on the wall, a
           bottle on that table does not). `attach_ignore_beside_m`: things
           reaching more than this above the object's base stand beside it,
           not under it, for the "nothing may lie under" test.
           "hanging on" is not separated from
           "attached to": geometry cannot tell them apart, a semantic model
           can.

above      A is above B when their footprints overlap by more than
           `alpha_shape_overleaf_rate_threshold` of the smaller one and A's
           base is more than `support_max_gap_m` (not touching) and at most
           `above_max_gap_m` above B's top. Only the nearest B is kept, and
           never one of A's tree ancestors or descendants (that is already
           "on" / "inside"). With `above_skip_through_support`, never a B that
           A's support itself stands over: pillows on a bed over a rug are not
           "above the rug". With `above_not_standing`, never an object that
           stands on the floor itself (a chair on the rug). "below" is the
           same edge read backwards.

leaning against
           A has a measured support, is elongated (largest / second spread
           >= `leaning_min_elongation`) and tilted `leaning_min_tilt_deg` to
           `leaning_max_tilt_deg` from vertical, and its top quarter touches a
           wall or object (share within `contact_m` >= `leaning_min_contact`)
           at least twice as much as its bottom quarter does.
"""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

DEFAULTS = {
    "enabled": False,
    "contact_m": 0.05,
    "attach_min_contact": 0.15,
    "attach_min_height_m": 0.30,     # wall-mounted things hang above this; lower ones are support misses
    "attach_min_clearance_m": 0.25,  # an object right above another (closer than this) rests on it
    "attach_flush_max_depth_m": 0.15,   # flush with a wall: points within this of its plane ...
    "attach_flush_min_share": 0.8,      # ... for at least this share of them
    "attach_flush_min_height_m": 0.5,   # and at least this tall (a shoe by the wall is not attached)
    "attach_ignore_beside_m": None,     # a sofa or table reaching more than this above a socket's base is beside it,
                                        # not under it (None: it counts as under it)
    "attach_wall_share": None,          # at least this share of the points at a wall: attached to it and not "on"
                                        # anything, unless it stands on its support's top (None: off)
    "above_not_standing": False,        # nothing on the floor is "above" the rug it stands on
    "above_max_gap_m": 1.0,
    "above_skip_through_support": False,  # no "A above B" when A's support already stands over B (pillow, bed, rug)
    "leaning_min_tilt_deg": 10.0,
    "leaning_max_tilt_deg": 60.0,
    "leaning_min_elongation": 2.0,
    "leaning_min_contact": 0.10,
    "wall_voxel_m": 0.03,
    "wall_distance_m": 0.03,
    "wall_min_area_m2": 1.0,
    "wall_min_height_m": 1.0,
    "wall_max_planes": 8,
    "wall_ransac_iterations": 300,
    "wall_update": "keep",       # scene updates: "keep" the memory's walls, or "refit" and match them
    "wall_match_angle_deg": 10.0,
    "wall_match_offset_m": 0.10,
}
MAX_QUERY_POINTS = 3000          # contact shares are estimated on at most this many points


def _downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    """One point (the first) per occupied voxel."""
    keys = np.floor(points / voxel).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(first)]


def find_walls(points: np.ndarray, voxel_m: float = 0.03, distance_m: float = 0.03,
               min_area_m2: float = 1.0, min_height_m: float = 1.0, max_planes: int = 8,
               iterations: int = 300, seed: int = 0) -> list[dict]:
    """Vertical planes in `points` (the scene minus every object), largest
    first. Two points fix a vertical plane, so each RANSAC sample is a pair and
    the normal is horizontal by construction. Returns
    [{"id", "normal", "offset", "points"}] with normal . p + offset = 0."""
    if len(points) < 3:
        return []
    rng = np.random.default_rng(seed)
    remaining = _downsample(np.asarray(points, dtype=np.float64), voxel_m)
    walls: list[dict] = []
    for _ in range(max_planes):
        if len(remaining) < 3:
            break
        best_count, best_plane = 0, None
        for _ in range(iterations):
            i, j = rng.choice(len(remaining), 2, replace=False)
            dx, dy = remaining[j, :2] - remaining[i, :2]
            norm = np.hypot(dx, dy)
            if norm < 0.2:                     # too close to fix a direction
                continue
            n = np.array([-dy / norm, dx / norm, 0.0])
            d = -float(n @ remaining[i])
            count = int(np.count_nonzero(np.abs(remaining @ n + d) <= distance_m))
            if count > best_count:
                best_count, best_plane = count, (n, d)
        if best_plane is None:
            break
        n, d = best_plane
        inliers = np.abs(remaining @ n + d) <= distance_m
        # refine: fit the line through the inliers' XY, keep the plane vertical
        xy = remaining[inliers, :2]
        centre = xy.mean(axis=0)
        _, _, vt = np.linalg.svd(xy - centre, full_matrices=False)
        n = np.array([-vt[0, 1], vt[0, 0], 0.0])
        d = -float(n[:2] @ centre)
        inliers = np.abs(remaining @ n + d) <= distance_m
        pts = remaining[inliers]
        z = pts[:, 2]
        height = float(np.percentile(z, 95) - np.percentile(z, 5))
        area = len(pts) * voxel_m ** 2
        if height >= min_height_m and area >= min_area_m2:
            walls.append({"id": f"wall_{len(walls)}", "normal": n.tolist(), "offset": d, "points": pts})
        remaining = remaining[~inliers]
    return walls


def _tree(points):
    from scipy.spatial import cKDTree

    return cKDTree(points)


def _overlaps(sa, sb, threshold) -> bool:
    smaller = min(sa.area, sb.area)
    return smaller > 0 and sa.intersection(sb).area / smaller > threshold


def _contact_share(points: np.ndarray, tree, contact_m: float) -> float:
    """Share of `points` within contact_m of the points in `tree`."""
    if len(points) == 0:
        return 0.0
    if len(points) > MAX_QUERY_POINTS:
        points = points[np.linspace(0, len(points) - 1, MAX_QUERY_POINTS).astype(int)]
    dist, _ = tree.query(points, distance_upper_bound=contact_m)
    return float(np.mean(dist <= contact_m))


class _WallContact:
    """Contact with a wall plane, within the wall's extent along it and in
    height, with the same query() interface as a KD-tree."""

    def __init__(self, wall: dict):
        pts = np.asarray(wall["points"], dtype=np.float64)
        self.n = np.asarray(wall["normal"], dtype=np.float64)
        self.d = float(wall["offset"])
        self.u = np.array([-self.n[1], self.n[0], 0.0])
        t = pts @ self.u
        self.t_range = (float(np.percentile(t, 1)), float(np.percentile(t, 99)))
        self.z_range = (float(np.percentile(pts[:, 2], 1)), float(np.percentile(pts[:, 2], 99)))

    def query(self, points, distance_upper_bound=np.inf):
        points = np.asarray(points, dtype=np.float64)
        dist = np.abs(points @ self.n + self.d)
        t, z, m = points @ self.u, points[:, 2], distance_upper_bound
        inside = ((t >= self.t_range[0] - m) & (t <= self.t_range[1] + m)
                  & (z >= self.z_range[0] - m) & (z <= self.z_range[1] + m))
        return np.where(inside, dist, np.inf), None


def _tilt_and_elongation(points: np.ndarray) -> tuple[float, float]:
    """Angle (deg) of the main axis from vertical, and largest / second spread."""
    if len(points) < 4:
        return 0.0, 1.0
    evals, evecs = np.linalg.eigh(np.cov((points - points.mean(axis=0)).T))
    axis = evecs[:, -1]
    tilt = float(np.degrees(np.arccos(min(1.0, abs(axis[2])))))
    elongation = float(np.sqrt(max(evals[-1], 0) / max(evals[-2], 1e-12)))
    return tilt, elongation


def compute_extra_relations(mapping: dict, points_by_id: dict, parents: dict, ancestors: dict,
                            walls: list[dict], stand_floor_threshold: float = 0.15,
                            alpha_shape_overleaf_rate_threshold: float = 0.1,
                            support_max_gap_m: float = 0.10, root_id: str = "floor_0",
                            exclude=(), **params) -> list[dict]:
    """The extra edges for every object in `mapping` (dovsg_relations'
    per-object info: alpha_shape, lower_z, base_z, upper_z).

    points_by_id  object id -> (N, 3) points
    parents       object id -> (parent id, tree relation) for placed objects
    ancestors     object id -> set of its tree ancestors' ids
    walls         find_walls() output
    exclude       ids that take part in no edge (stale objects)
    """
    p = {**DEFAULTS, **params}
    contact_m = p["contact_m"]
    ids = [cid for cid in mapping if cid in parents and cid not in exclude]
    descendants: dict[str, set] = {cid: set() for cid in ids}
    for cid in ids:
        for anc in ancestors.get(cid, ()):
            descendants.setdefault(anc, set()).add(cid)

    trees = {w["id"]: _WallContact(w) for w in walls if len(w["points"]) >= 3}
    top_z = {w["id"]: float(np.percentile(np.asarray(w["points"])[:, 2], 95)) for w in walls if len(w["points"])}
    top_z.update({cid: mapping[cid]["upper_z"] for cid in ids})
    for cid in ids:
        if len(points_by_id[cid]):
            trees[cid] = _tree(points_by_id[cid])

    def related(a, b):
        return b in ancestors.get(a, ()) or b in descendants.get(a, ())

    def near_candidates(a):
        """Walls, plus objects whose footprint is within contact_m of a's."""
        out = [w["id"] for w in walls if w["id"] in trees]
        shape = mapping[a]["alpha_shape"]
        for b in ids:
            if b != a and b in trees and not related(a, b) \
                    and shape.distance(mapping[b]["alpha_shape"]) <= contact_m:
                out.append(b)
        return out

    def _rests_on_something(a):
        """Something under a's footprint whose top is less than attach_min_clearance_m below a's base."""
        sa = mapping[a]["alpha_shape"]
        for b in ids:
            if b == a or mapping[b]["base_z"] >= mapping[a]["base_z"]:
                continue
            sb = mapping[b]["alpha_shape"]
            smaller = min(sa.area, sb.area)
            if smaller <= 0 or sa.intersection(sb).area / smaller <= alpha_shape_overleaf_rate_threshold:
                continue
            gap = mapping[a]["base_z"] - mapping[b]["upper_z"]
            if p["attach_ignore_beside_m"] is not None and gap < -p["attach_ignore_beside_m"]:
                continue
            if gap < p["attach_min_clearance_m"]:
                return True
        return False

    edges: list[dict] = []
    for a in ids:
        info, (parent, relation) = mapping[a], parents[a]
        points = points_by_id[a]

        # ── attached to ──
        unsupported = relation is None or (parent == root_id and info["lower_z"] >= stand_floor_threshold)
        attached = False
        # a bottle on a table against the wall stands on the table; a socket behind it has the table top well above
        # its base
        beside = p["attach_ignore_beside_m"] if p["attach_ignore_beside_m"] is not None else 0.15
        carried = parent in mapping and mapping[parent]["upper_z"] - info["base_z"] <= beside
        if (p["attach_wall_share"] is not None and not carried
                and not info.get("stands") and info["lower_z"] >= p["attach_min_height_m"]):
            shares = {w["id"]: _contact_share(points, trees[w["id"]], contact_m) for w in walls if w["id"] in trees}
            best = max(shares, key=shares.get, default=None)
            if best is not None and shares[best] >= p["attach_wall_share"]:
                edges.append({"subject": a, "predicate": "attached to", "object": best,
                              "contact": round(shares[best], 3), "on_wall": True})
                attached = True
        if not attached and unsupported and not info.get("stands") and info["lower_z"] >= p["attach_min_height_m"] and not _rests_on_something(a):
            best, best_share = None, 0.0
            mid_z = 0.5 * (info["base_z"] + info["upper_z"])
            for b in near_candidates(a):
                if top_z.get(b, np.inf) < mid_z:   # it would hold the object from below: a support miss
                    continue
                share = _contact_share(points, trees[b], contact_m)
                if share > best_share:
                    best, best_share = b, share

            if best is not None and best_share >= p["attach_min_contact"]:
                edges.append({"subject": a, "predicate": "attached to", "object": best,
                              "contact": round(best_share, 3)})
                attached = True
        if (not attached and not info.get("stands") and parent == root_id
                and info["upper_z"] - info["base_z"] >= p["attach_flush_min_height_m"]):
            best, best_share = None, 0.0
            for w in walls:
                if w["id"] in trees:
                    share = _contact_share(points, trees[w["id"]], p["attach_flush_max_depth_m"])
                    if share > best_share:
                        best, best_share = w["id"], share
            if best is not None and best_share >= p["attach_flush_min_share"]:
                edges.append({"subject": a, "predicate": "attached to", "object": best,
                              "contact": round(best_share, 3), "flush": True})

        # ── above ──
        best, best_gap = None, None
        through = None
        if p["above_skip_through_support"] and parent != root_id and parent in mapping:
            through = mapping[parent]
        standing = (p["above_not_standing"] and parent == root_id
                    and (info["lower_z"] < stand_floor_threshold or info.get("stands")))
        for b in ids:
            if b == a or standing or related(a, b):
                continue
            if through is not None and _overlaps(through["alpha_shape"], mapping[b]["alpha_shape"],
                                                 alpha_shape_overleaf_rate_threshold) \
                    and through["base_z"] >= mapping[b]["base_z"]:
                continue    # pillows on a bed over a rug: above the rug only through the bed
            gap = info["base_z"] - mapping[b]["upper_z"]
            if not (support_max_gap_m < gap <= p["above_max_gap_m"]):
                continue
            sa, sb = info["alpha_shape"], mapping[b]["alpha_shape"]
            smaller = min(sa.area, sb.area)
            if smaller <= 0 or sa.intersection(sb).area / smaller <= alpha_shape_overleaf_rate_threshold:
                continue
            if best_gap is None or gap < best_gap:
                best, best_gap = b, gap
        if best is not None:
            edges.append({"subject": a, "predicate": "above", "object": best, "gap_m": round(best_gap, 3)})

        # ── leaning against ──
        if relation == "on" and not unsupported and len(points) >= 20:
            tilt, elongation = _tilt_and_elongation(points)
            if (p["leaning_min_tilt_deg"] <= tilt <= p["leaning_max_tilt_deg"]
                    and elongation >= p["leaning_min_elongation"]):
                z = points[:, 2]
                top, bottom = points[z >= np.percentile(z, 75)], points[z <= np.percentile(z, 25)]
                best, best_share = None, 0.0
                for b in near_candidates(a):
                    if b == parent:
                        continue
                    top_share = _contact_share(top, trees[b], contact_m)
                    if top_share > best_share and _contact_share(bottom, trees[b], contact_m) * 2 <= top_share:
                        best, best_share = b, top_share
                if best is not None and best_share >= p["leaning_min_contact"]:
                    edges.append({"subject": a, "predicate": "leaning against", "object": best,
                                  "contact": round(best_share, 3), "tilt_deg": round(tilt, 1)})
    return edges


def build_extra_relations(graph, mapping: dict, points_by_id: dict, scene_points, params: dict,
                          stand_floor_threshold: float, alpha_shape_overleaf_rate_threshold: float,
                          support_max_gap_m: float, node_status: dict | None = None) -> None:
    """Fills graph.walls and graph.relations. `scene_points` are all points of
    the voxel map (or None: then no walls are found). Points of every object
    in `points_by_id` are removed from them before the wall search. Walls
    already on `graph` (a scene update's memory) are kept, or matched to the
    new search with `wall_update: refit`. `node_status` ({id: "stale"}):
    stale objects get no edges."""
    from scene_graph.builder.relation_updates import match_walls

    p = {**DEFAULTS, **(params or {})}
    node_status = node_status or {}
    previous = list(getattr(graph, "walls", None) or [])
    walls: list[dict] = previous
    if previous and p["wall_update"] == "keep":
        pass
    elif scene_points is not None and len(scene_points):
        background = np.asarray(scene_points, dtype=np.float64)
        object_points = [v for v in points_by_id.values() if len(v)]
        if object_points:
            voxel = p["wall_voxel_m"]
            obj_keys = np.unique(np.floor(np.vstack(object_points) / voxel).astype(np.int64), axis=0)
            bg_keys = np.floor(background / voxel).astype(np.int64)
            # rows of bg_keys that are object voxels, via a structured view
            dtype = np.dtype([("x", np.int64), ("y", np.int64), ("z", np.int64)])
            is_obj = np.isin(np.ascontiguousarray(bg_keys).view(dtype).ravel(),
                             np.ascontiguousarray(obj_keys).view(dtype).ravel())
            background = background[~is_obj]
        walls = find_walls(background, voxel_m=p["wall_voxel_m"], distance_m=p["wall_distance_m"],
                           min_area_m2=p["wall_min_area_m2"], min_height_m=p["wall_min_height_m"],
                           max_planes=p["wall_max_planes"], iterations=p["wall_ransac_iterations"])
        if previous:
            walls = match_walls(previous, walls, p["wall_match_angle_deg"], p["wall_match_offset_m"])

    root_id = graph.root.node_id
    parents, ancestors = {}, {}
    for cid in mapping:
        node = graph.object_nodes.get(cid)
        if node is None or node.parent is None:
            continue
        parents[cid] = (node.parent.node_id, node.parent_relation)
        chain, n = set(), node
        while n.parent is not None:
            n = n.parent
            chain.add(n.node_id)
        ancestors[cid] = chain

    graph.walls = walls
    graph.relations = compute_extra_relations(
        mapping, points_by_id, parents, ancestors, walls,
        stand_floor_threshold=stand_floor_threshold,
        alpha_shape_overleaf_rate_threshold=alpha_shape_overleaf_rate_threshold,
        support_max_gap_m=support_max_gap_m, root_id=root_id,
        exclude={cid for cid, s in node_status.items() if s == "stale"},
        **{k: v for k, v in p.items() if k in DEFAULTS and k != "enabled"})
    for e in graph.relations:
        e.update(kind="spatial", source="geometry", status="current")
    counts: dict[str, int] = {}
    for e in graph.relations:
        counts[e["predicate"]] = counts.get(e["predicate"], 0) + 1
    logger.info("%d wall(s); extra relations: %s", len(walls), counts or "none")
