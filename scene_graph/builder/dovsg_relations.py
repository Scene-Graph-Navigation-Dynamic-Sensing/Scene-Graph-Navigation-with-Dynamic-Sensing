"""DoVSG's original relation logic — on / belong / inside — reimplemented here.

Why this file exists: the vendored Scene-Graph-Generation checkout has
uncommitted edits to `scene_graph_processer.py` that replace DoVSG's support
test with a two-stage ray-cast variant. This module reproduces the *committed*
DoVSG algorithm (`git show HEAD:dovsg/memory/scene_graph/scene_graph_processer.py`)
so the pipeline uses the published method and is unaffected by experiments in
that working tree.

The three relations, exactly as DoVSG defines them:

  on      Take each object's 2D footprint — the alpha shape (concave hull) of
          its points projected onto the ground. B supports A when
              area(A ∩ B) / area(A) > alpha_shape_overleaf_rate_threshold
          and B's lowest point is strictly below A's lowest point. Among all
          such B, the one whose base is closest to A's base wins. If no B
          qualifies, A rests on the floor. Objects whose base is already within
          stand_floor_threshold of z=0 go straight onto the floor.

  belong  A part-level object (handle, drawer, …) attaches to whichever object
          shares the most points with it, within resolution * 10 metres.

  inside  After the tree is built, a child is re-labelled "inside" its parent
          when at least inside_threshold of its points fall within the parent's
          3D convex hull (Delaunay), falling back to the parent's bounding box.
          Added here: the child's base must also sit more than
          support_max_penetration_m below the parent's top. A desk's hull
          spans its cables and edges, so it encloses a mouse or wallet lying
          flat on it; those rest on the top and stay "on".

One addition to DoVSG's "on": B's top (95th-percentile height) must also be
within `support_max_gap_m` below, or `support_max_penetration_m` above, A's
base (5th-percentile height; its single lowest point is too noisy), or A's
base must be within `support_max_gap_m` above B's base, i.e. A stands on B's
bottom, as a cup inside a box does. DoVSG only compares bases, so an object floating 20 cm above
another (a chair over a flip flop on the floor) or sunk 20 cm into it (a
laptop inside a person's footprint) was still "on" it. Among the B that pass,
the one whose top is nearest A's base wins. When objects lie beneath A but
none touches it, A is attached to the floor with no relation (support
unknown); with nothing beneath it at all, A is "on" the floor as in DoVSG
(legs and bases the camera never saw).

Second addition, for supports whose top is not where the object rests:
when no B passes, B's local top is taken instead -- its highest point under
A's footprint (3 cm XY cells) that is not above A's base +
`support_max_penetration_m`. If A's base is within
`support_occluded_max_gap_m` (at least `support_max_gap_m`) of it, B supports
A. The global 95th-percentile top misses these: a sofa's backrest or a bed's
headboard puts it far above the cushion on the seat or the pillow on the
mattress. With a larger gap the test also bridges surfaces the camera never
saw (the seat under a cushion), but it then pulls wall items onto the object
below them. 0 turns this off. On 3RScan (60 scans, 539 objects) it raises the
right support parent from 79.6% to 84.4%.

next_to  Added here; a lateral edge, not a tree edge (an object still has exactly
          one parent). Stored as `graph.next_to`, a list of
          {"a", "b", "gap_m"} with a < b (the relation is symmetric). A and B
          are next to each other when ALL of these hold:
            - same parent: they rest on / sit in the same support, so a cup on
              a desk is not "next to" the chair beside the desk;
            - side by side: the gap between their ground footprints (alpha
              shapes) is at most next_to_max_gap_m, and the footprints overlap
              by at most alpha_shape_overleaf_rate_threshold of the smaller
              one (an object tucked under or over another is not beside it);
            - same height band: their [base, top] ranges (5th / 95th
              percentile height) overlap by at least
              next_to_min_vertical_overlap of the shorter one, so a lamp on a
              shelf is not next to the sofa below it.
          Tree ancestors / descendants never qualify; part-level objects and
          stale objects (scene updates, relation_updates.py) are skipped.
          Each edge also carries kind "spatial", source "geometry" and status
          "current", like the extra edges.

One property worth naming: "B's base is strictly below A's base" is
antisymmetric, so A and B can never each support the other. The support graph
is therefore a DAG and resolution always terminates. The fork's variant
compares B's *top* against A's base plus a 0.15 m tolerance, which is not
antisymmetric — that is what let two objects each claim the other and spin the
resolution loop forever.
"""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def _footprint(points: np.ndarray, alpha: float):
    """DoVSG's 2D footprint: alpha shape of the unique XY points, jittered to
    avoid colinearity, taking the largest polygon of a MultiPolygon."""
    import alphashape
    from shapely.geometry import MultiPolygon

    xy = np.unique(points[:, :2], axis=0)
    xy = xy + np.random.normal(0, 4e-3, xy.shape)
    shape = alphashape.alphashape(xy, alpha=alpha)
    if isinstance(shape, MultiPolygon):
        shape = max(shape.geoms, key=lambda s: s.area)
    return shape


class _ConvexRegion:
    """The convex hull of a point set as half-spaces, for "how many of these
    points lie inside it". DoVSG triangulates the parent (scipy Delaunay) and
    counts find_simplex() >= 0; a Delaunay triangulation covers exactly the
    convex hull, so this is the same region. On voxel-grid points find_simplex
    is very slow for points outside the hull: 61 s for one 3,880-voxel object
    against a 73,702-voxel parent on lap_in. The hull is 0.02 s and the test
    one matrix product. Points on the hull's surface count as inside, as with
    find_simplex. Raises scipy's QhullError for flat or tiny sets, like Delaunay."""

    def __init__(self, points: np.ndarray):
        from scipy.spatial import ConvexHull

        hull = ConvexHull(points)
        self.normals, self.offsets = hull.equations[:, :3], hull.equations[:, 3]
        self.tolerance = 1e-9 * max(1.0, float(np.abs(points).max()))

    def count_inside(self, points: np.ndarray, chunk: int = 200_000) -> int:
        inside = 0
        for a in range(0, len(points), chunk):
            d = points[a:a + chunk] @ self.normals.T + self.offsets
            inside += int(np.all(d <= self.tolerance, axis=1).sum())
        return inside


SUPPORT_CELL_M = 0.03     # XY cell size for "under this object's footprint"


def _xy_keys(points: np.ndarray, cell: float = SUPPORT_CELL_M) -> np.ndarray:
    ij = np.floor(points[:, :2] / cell).astype(np.int64)
    return ij[:, 0] * 1_000_003 + ij[:, 1]


def _local_top(other: dict, info: dict, max_penetration_m: float) -> float | None:
    """`other`'s highest point under `info`'s footprint and not above its base +
    max_penetration_m (a backrest beside a cushion does not count); None if it
    has no point there."""
    pts = other.get("points")
    if pts is None or info.get("xy_cells") is None:
        return None
    sel = np.isin(other["xy_keys"], info["xy_cells"]) & (pts[:, 2] <= info["base_z"] + max_penetration_m)
    return float(pts[sel, 2].max()) if sel.any() else None


def _find_support(class_id, info, mapping, overlap_threshold, max_gap_m, max_penetration_m,
                  occluded_max_gap_m: float = 0.0):
    """DoVSG's support test plus a contact check. Returns (the instance
    beneath or None, whether anything lies beneath this object at all).
    When nothing passes, the local-top test (module docstring) with gaps up to
    occluded_max_gap_m."""
    alpha_shape, lower_z = info["alpha_shape"], info["lower_z"]
    candidates, local = [], []
    anything_beneath = False
    for other_id, other in mapping.items():
        if other_id == class_id:
            continue
        inter_rate = (alpha_shape.intersection(other["alpha_shape"]).area / alpha_shape.area
                      if alpha_shape.area > 0 else 0)
        if inter_rate <= overlap_threshold or other["lower_z"] >= lower_z:
            continue
        anything_beneath = True
        on_top = other["upper_z"] - info["base_z"]
        on_bottom = info["base_z"] - other["base_z"]
        distances = []
        if -max_gap_m <= on_top <= max_penetration_m:
            distances.append(abs(on_top))
        if 0.0 <= on_bottom <= max_gap_m:
            distances.append(on_bottom)
        if distances:
            candidates.append((other["ins_obj"], min(distances)))
        elif occluded_max_gap_m > 0 and not candidates:
            top = _local_top(other, info, max_penetration_m)
            if top is not None and info["base_z"] - top <= max(max_gap_m, occluded_max_gap_m):
                local.append((other["ins_obj"], abs(info["base_z"] - top)))
    if not candidates:
        candidates = local
    if not candidates:
        return None, anything_beneath
    return min(candidates, key=lambda x: x[1])[0], True


def is_kind(name: str, kinds) -> bool:
    """Whether an open-vocabulary name is one of `kinds`: the name itself or its last word(s) ("cocktail table" is a
    "table", "wall socket" a "socket", "table lamp" no table)."""
    words = str(name).lower().replace("_", " ").replace("-", " ").split()
    return any(words[-len(k.split()):] == k.split() for k in kinds or ())


def _support_under_unseen_base(class_id, info, mapping, overlap_threshold, max_gap_m):
    """For a lamp of which only the shade was seen: the highest object under it, up to max_gap_m below."""
    best, best_gap = None, None
    for other_id, other in mapping.items():
        gap = info["base_z"] - other["upper_z"]
        if other_id == class_id or not 0 <= gap <= max_gap_m or info["alpha_shape"].area <= 0:
            continue
        if info["alpha_shape"].intersection(other["alpha_shape"]).area / info["alpha_shape"].area <= overlap_threshold:
            continue
        if best_gap is None or gap < best_gap:
            best, best_gap = other["ins_obj"], gap
    return best


def _ancestor_ids(node) -> set[str]:
    ids = set()
    while node.parent is not None:
        node = node.parent
        ids.add(node.node_id)
    return ids


def compute_next_to(graph, mapping, max_gap_m, min_vertical_overlap, max_footprint_overlap, exclude=()):
    """The "next to" edges for every pair of placed, non-part objects in
    `mapping` except those in `exclude` (stale objects); see the module
    docstring for the rules."""
    ids = sorted(cid for cid in mapping if cid in graph.object_nodes and cid not in exclude)
    edges = []
    for i, a_id in enumerate(ids):
        a, a_node = mapping[a_id], graph.object_nodes[a_id]
        for b_id in ids[i + 1:]:
            b, b_node = mapping[b_id], graph.object_nodes[b_id]
            if a_node.parent is None or a_node.parent is not b_node.parent:
                continue
            if a_id in _ancestor_ids(b_node) or b_id in _ancestor_ids(a_node):
                continue
            gap = float(a["alpha_shape"].distance(b["alpha_shape"]))
            if gap > max_gap_m:
                continue
            smaller = min(a["alpha_shape"].area, b["alpha_shape"].area)
            if smaller > 0 and a["alpha_shape"].intersection(b["alpha_shape"]).area / smaller > max_footprint_overlap:
                continue
            overlap = min(a["upper_z"], b["upper_z"]) - max(a["base_z"], b["base_z"])
            shorter = min(a["upper_z"] - a["base_z"], b["upper_z"] - b["base_z"])
            if overlap <= 0 or overlap < min_vertical_overlap * max(shorter, 1e-6):
                continue
            edges.append({"a": a_id, "b": b_id, "gap_m": round(gap, 3),
                          "kind": "spatial", "source": "geometry", "status": "current"})
    return edges


def build_scene_graph_dovsg(
    view_dataset,
    instance_objects,
    scene_graph_generation_root: str,
    resolution: float = 0.01,
    stand_floor_threshold: float = 0.15,
    alphashape_alpha: float = 1.0,
    alpha_shape_overleaf_rate_threshold: float = 0.1,
    inside_threshold: float = 0.95,
    part_level_classes: list[str] | None = None,
    support_max_gap_m: float = 0.10,
    support_max_penetration_m: float = 0.15,
    next_to_max_gap_m: float = 0.30,
    next_to_min_vertical_overlap: float = 0.5,
    history_graph=None,
    support_occluded_max_gap_m: float = 0.0,
    hanging_not_on_floor: bool = False,
    hanging_min_height_m: float = 1.8,
    hanging_flush: bool = False,
    inside_needs_cover: bool = False,
    floor_standing_classes: list[str] | None = None,
    floor_standing_max_z: float = 1.0,
    unseen_base_classes: list[str] | None = None,
    unseen_base_max_gap_m: float = 0.5,
    extra_relations: dict | None = None,
    scene_points=None,
    node_status: dict | None = None,
):
    """With `history_graph`, only the instances that have no node in it yet
    are placed, onto the existing graph, and existing nodes are left exactly
    as they are -- DoVSG's update_scene_graph() (SceneGraphProcesser.
    build_scene_graph(instance_scene_graph=history)). Existing instances still
    count as supports. Remove changed nodes first with remove_nodes().

    `extra_relations` (config `scene_graph.extra_relations`) with
    enabled: true also fills graph.walls and graph.relations; see
    extra_relations.py. Walls are searched in `scene_points`, or, when that
    is None, in every voxel of view_dataset's map.

    `floor_standing_classes`: furniture that is put "on" the floor whatever
    was seen of it, when its lowest point is below floor_standing_max_z, and
    is never attached to a wall (a chair whose legs the map missed).
    `unseen_base_classes`: such an object without support goes on the highest
    object under it, up to unseen_base_max_gap_m below (a lamp of which only
    the shade was seen). Names match on their last word(s), see is_kind().

    `node_status` ({id: "stale"}, from
    scripts/update_scene_graph.update_scene_graph) marks objects a change
    touched but the video did not observe. A stale object that is placed
    here goes under the root with relation "unknown" (its support was
    removed or moved); stale objects get no "next to" or extra edges. See
    relation_updates.py."""
    from object_fusion._dovsg_import import ensure_dovsg_importable

    ensure_dovsg_importable(scene_graph_generation_root)
    from dovsg.memory.scene_graph.graph import ObjectNode, SceneGraph

    if part_level_classes is None:
        part_level_classes = ["handle", "drawer", "door", "knob", "button", "lid", "cover", "wheel"]

    if history_graph is None:
        root = ObjectNode(parent=None, node_class="floor", node_id="floor_0")
        graph = SceneGraph(root_node=root)
    else:
        graph, root = history_graph, history_graph.root
    new_ids = {o["class_id"] for o in instance_objects} - set(graph.object_nodes)
    by_class_id = {o["class_id"]: o for o in instance_objects}
    node_status = node_status or {}
    stale_ids = {cid for cid, s in node_status.items() if s == "stale"}
    for class_id in sorted(stale_ids & new_ids):  # support gone and not seen since: no geometric guess
        graph.add_node(parent=root, node_class=by_class_id[class_id]["class_name"], node_id=class_id,
                       parent_relation="unknown", is_part=False)

    # ── footprint + base height for every non-part object ──
    mapping = {}
    for obj in instance_objects:
        if obj["class_name"] in part_level_classes:
            continue
        points = view_dataset.index_to_point(obj["indexes"])
        mapping[obj["class_id"]] = {
            "ins_obj": obj,
            "lower_z": float(np.min(points, axis=0)[2]),
            "base_z": float(np.percentile(points[:, 2], 5)),
            "upper_z": float(np.percentile(points[:, 2], 95)),
            "alpha_shape": _footprint(points, alphashape_alpha),
        }
        if support_occluded_max_gap_m > 0:
            keys = _xy_keys(points)
            mapping[obj["class_id"]].update(points=points, xy_keys=keys, xy_cells=np.unique(keys))
    mapping = dict(sorted(mapping.items(), key=lambda kv: kv[1]["lower_z"]))

    # ── objects already at floor height rest on the floor ──
    for class_id, info in mapping.items():
        if class_id in graph.object_nodes:
            continue
        name = info["ins_obj"]["class_name"]
        # a chair of which only the back was seen stands on the floor all the same
        info["stands"] = is_kind(name, floor_standing_classes) and info["lower_z"] < floor_standing_max_z
        if info["lower_z"] < stand_floor_threshold or info["stands"]:
            graph.add_node(parent=root, node_class=info["ins_obj"]["class_name"],
                           node_id=class_id, parent_relation="on", is_part=False)

    # ── everything else: find what is beneath it ──
    # Strictly-lower-base makes this a DAG, and processing in ascending base
    # order means a support is always placed before the object it carries, so
    # one pass suffices. The guard is kept so a pathological input degrades to
    # "support unknown" rather than looping.
    pending = [cid for cid in mapping if cid not in graph.object_nodes]
    nothing_beneath: set[str] = set()
    while pending:
        progressed = False
        for class_id in list(pending):
            info = mapping[class_id]
            support, anything_beneath = _find_support(
                class_id, info, mapping, alpha_shape_overleaf_rate_threshold, support_max_gap_m,
                support_max_penetration_m, support_occluded_max_gap_m)
            if (support is None and info["lower_z"] < hanging_min_height_m
                    and is_kind(info["ins_obj"]["class_name"], unseen_base_classes)):
                support = _support_under_unseen_base(class_id, info, mapping, alpha_shape_overleaf_rate_threshold,
                                                     unseen_base_max_gap_m)
            if support is not None and support["class_id"] not in graph.object_nodes:
                continue  # its support is not placed yet; try again next pass
            if support is None and anything_beneath:
                logger.info("Objects lie beneath '%s' (base z=%.2f m) but none touches it; attached "
                            "to the floor with support unknown.", class_id, info["base_z"])
                parent, relation = root, None
            elif support is None:
                parent, relation = root, "on"
                nothing_beneath.add(class_id)
            else:
                parent, relation = graph.object_nodes[support["class_id"]], "on"
            graph.add_node(parent=parent, node_class=info["ins_obj"]["class_name"],
                           node_id=class_id, parent_relation=relation, is_part=False)
            pending.remove(class_id)
            progressed = True

        if not progressed:
            for class_id in pending:
                logger.warning("No resolvable support for '%s'; attached to the floor "
                               "with no relation claimed.", class_id)
                graph.add_node(parent=root, node_class=mapping[class_id]["ins_obj"]["class_name"],
                               node_id=class_id, parent_relation=None, is_part=False)
            break

    # ── part-level objects: "belong" to whatever they touch most ──
    for part in [o for o in instance_objects
                 if o["class_name"] in part_level_classes and o["class_id"] in new_ids - stale_ids]:
        from scipy.spatial import cKDTree

        # share of a candidate parent's points within `threshold` of the part. A KD-tree query bounded by the
        # threshold, and no query at all for a candidate whose box is farther than it: the brute-force faiss
        # search this replaces took 7.9 s for room_0's door against its 25 objects (same rates: d < threshold)
        part_points = np.asarray(view_dataset.index_to_point(part["indexes"]), dtype=np.float64)
        threshold = resolution * 10
        best, best_rate = None, 0.0
        if len(part_points):
            tree = cKDTree(part_points)
            plo, phi = part_points.min(0) - threshold, part_points.max(0) + threshold
            for class_id, info in mapping.items():
                parent_points = np.asarray(view_dataset.index_to_point(info["ins_obj"]["indexes"]), dtype=np.float64)
                if not len(parent_points):
                    continue
                if np.any(parent_points.min(0) > phi) or np.any(parent_points.max(0) < plo):
                    continue
                distances, _ = tree.query(parent_points, k=1, distance_upper_bound=threshold)
                rate = float(np.sum(distances < threshold) / len(distances))
                if rate > best_rate:
                    best, best_rate = class_id, rate

        if best is not None and best in graph.object_nodes:
            graph.add_node(parent=graph.object_nodes[best], node_class=part["class_name"],
                           node_id=part["class_id"], parent_relation="belong", is_part=True)
        else:
            logger.warning("Part-level object '%s' has no parent object; skipped.", part["class_id"])

    # ── re-label containment as "inside" ──
    for parent_node in [n for cid, n in list(graph.object_nodes.items())
                        if cid != root.node_id and not n.is_part and cid in by_class_id]:
        children = [c for c in parent_node.children.values()
                    if not c.is_part and c.node_id in by_class_id and c.node_id in new_ids]
        if not children:  # nothing to test: skip building the parent's hull
            continue
        parent_points = view_dataset.index_to_point(by_class_id[parent_node.node_id]["indexes"])
        if len(parent_points) < 4:
            continue
        try:
            hull = _ConvexRegion(parent_points)
        except Exception:
            hull = None
        lo, hi = np.min(parent_points, axis=0), np.max(parent_points, axis=0)

        for child in children:
            child_points = view_dataset.index_to_point(by_class_id[child.node_id]["indexes"])
            if len(child_points) == 0:
                continue
            if hull is not None:
                contained = hull.count_inside(child_points)
            else:
                contained = np.all((child_points >= lo) & (child_points <= hi), axis=1).sum()
            if contained >= inside_threshold * len(child_points):
                parent_info, child_info = mapping.get(parent_node.node_id), mapping.get(child.node_id)
                if parent_info is not None and child_info is not None:
                    depth = parent_info["upper_z"] - child_info["base_z"]
                    if depth <= support_max_penetration_m:
                        logger.info("'%s' lies within the hull of '%s' but rests on its top "
                                    "(%.2f m below it); kept as 'on'.", child.node_id, parent_node.node_id, depth)
                        continue
                    if inside_needs_cover:     # a shelf has a board over the child; a bed has only its headboard beside
                        over = parent_points[parent_points[:, 2] >= child_info["upper_z"]]
                        cells = np.unique(_xy_keys(child_points))
                        if np.isin(cells, _xy_keys(over)).mean() < 0.5:
                            continue
                child.parent_relation = "inside"
                logger.info("'%s' is inside '%s'", child.node_id, parent_node.node_id)

    # ── lateral "next to" edges, recomputed over every object so edges to
    #    removed nodes vanish and updated objects are re-measured ──
    graph.next_to = compute_next_to(graph, mapping, next_to_max_gap_m, next_to_min_vertical_overlap,
                                    alpha_shape_overleaf_rate_threshold, exclude=stale_ids)
    logger.info("%d 'next to' edges", len(graph.next_to))

    # ── extra typed edges beside the tree: walls, attached to, above, leaning against ──
    if extra_relations and extra_relations.get("enabled"):
        from scene_graph.builder.extra_relations import build_extra_relations

        if scene_points is None and hasattr(view_dataset, "voxel_arrays"):      # e.g. the change detection's map
            scene_points = view_dataset.index_to_point(view_dataset.voxel_arrays()[0])
        elif scene_points is None and hasattr(view_dataset, "indexes_colors_mapping_dict"):
            keys = view_dataset.indexes_colors_mapping_dict.keys()
            scene_points = view_dataset.index_to_point(np.fromiter(keys, dtype=np.int64, count=len(keys)))
        points_by_id = {o["class_id"]: view_dataset.index_to_point(o["indexes"]) for o in instance_objects}
        build_extra_relations(graph, mapping, points_by_id, scene_points, extra_relations,
                              node_status=node_status, stand_floor_threshold=stand_floor_threshold,
                              alpha_shape_overleaf_rate_threshold=alpha_shape_overleaf_rate_threshold,
                              support_max_gap_m=support_max_gap_m)
    else:
        graph.walls, graph.relations = [], []

    # ── hanging objects are not "on" the floor ──
    # DoVSG puts an object with nothing beneath it on the floor. That is right for furniture whose legs the map
    # missed (a chair whose lowest voxel is 16 cm up, a table seen only from above), wrong for a wall socket, a
    # window or a ceiling lamp. With hanging_not_on_floor, such an object keeps the floor root but no relation
    # when there is evidence it hangs: the extra relations attached it to a wall or an object, or its lowest
    # point is at ceiling height (>= hanging_min_height_m).
    # An object lying against a wall (extra_relations.attach_wall_share) hangs there: it is not "on" the table or
    # sofa in front of it either, and the side edges are measured again with its new parent.
    on_wall = [graph.object_nodes[e["subject"]] for e in getattr(graph, "relations", []) if e.get("on_wall")]
    moved = False
    for node in on_wall:
        if node.parent is not root:
            node.parent.children.pop(node.node_id, None)
            node.parent, root.children[node.node_id] = root, node
            moved = True
        node.parent_relation = None
    if moved:
        graph.next_to = compute_next_to(graph, mapping, next_to_max_gap_m, next_to_min_vertical_overlap,
                                        alpha_shape_overleaf_rate_threshold, exclude=stale_ids)

    if hanging_not_on_floor and nothing_beneath:
        attached = {e["subject"] for e in getattr(graph, "relations", []) if e["predicate"] == "attached to"}
        for cid in nothing_beneath:
            node = graph.object_nodes.get(cid)
            if node is None or node.parent is not root or node.parent_relation != "on":
                continue
            if cid in attached or mapping[cid]["lower_z"] >= hanging_min_height_m:
                node.parent_relation = None
    if hanging_not_on_floor and hanging_flush:
        # a window, blind or curtain flush with a wall hangs on it even where it reaches down to the floor
        for e in getattr(graph, "relations", []):
            node = graph.object_nodes.get(e["subject"])
            if (e["predicate"] == "attached to" and e.get("flush") and node is not None
                    and node.parent is root and node.parent_relation == "on"):
                node.parent_relation = None

    return graph


def remove_nodes(graph, class_ids) -> list[str]:
    """DoVSG's update_scene_graph() deletion step: removes the nodes of
    `class_ids` from `graph` together with everything they carried, and returns
    the ids of those carried nodes that were not themselves removed -- they
    lost their support and must be placed again
    (build_scene_graph_dovsg(history_graph=)). Upstream re-places only direct
    children; here every descendant is, so nothing is silently dropped."""
    removed = {cid for cid in class_ids if cid in graph.object_nodes}
    orphans = []
    for cid in removed:
        node = graph.object_nodes.get(cid)
        if node is None:  # already gone with an ancestor
            continue
        stack = list(node.children.values())
        while stack:
            n = stack.pop()
            stack.extend(n.children.values())
            if n.node_id not in removed:
                orphans.append(n.node_id)
            graph.object_nodes.pop(n.node_id, None)
        graph.object_nodes.pop(cid, None)
        node.delete()
    return orphans
