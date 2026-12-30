"""Search on when the target is not where the scene graph put it.

The scene graph is a memory, and things move between visits. When the robot
reaches the predicted place and does not see the target, it must not stop:

1. The visited id is marked "searched" in the room JSON
   (mark_searched()). Grounding runs again without that id, so the LLM
   falls through to the next instance of the class or, with no instance
   left, to prompts.py rule 3 (the most likely resting place).
2. At each place, the robot turns once in place, and the frames it sees are
   checked for the target (target_probs()): each detection crop is
   classified zero-shot against the target, the other classes of the scene
   graph and a fixed list of common indoor things (EXTRA_CLASSES), in
   NOVIC's CLIP space. A crop counts when the target wins with
   probability >= min_prob. The extra classes matter: an object the scene
   graph never named (a flower pot) would otherwise win as the target.
   When the memory holds instances of the target class, a crop must also
   look like one of them: in NOVIC's image space it must be nearer a target
   instance than any other node, by a margin (instance_match()). CLIP's text match alone
   calls lamp shades and flower pots "vase"; the remembered vase does not
   look like them.
3. Not found: every scene-graph node the camera saw during the turn
   (visible_nodes(): inside the image, in range, not hidden behind a nearer
   surface in the depth image) is searched too, not only the place visited.
   The next place is never one the robot has already looked at.
4. Found: the target's position is measured from the depth under its
   detections (localize()), and the robot walks to it.

scripts/verify_target.py runs steps 2-4 on recorded frames.
scripts/sim_go_to.sh --search N runs the loop in Isaac Sim.
"""
from __future__ import annotations

import copy
from typing import Iterable

import numpy as np

SEARCHED_NOTE = "searched: target not found here"

# Alternatives every crop is also scored against, besides the scene graph's
# own classes: things an indoor scene graph often leaves out. Without them a
# crop of an unnamed object can only be "the target" or a wrong class.
EXTRA_CLASSES = (
    "pot", "plant", "flower", "bowl", "cup", "mug", "bottle", "box", "basket", "bag", "book",
    "picture", "lamp", "pillow", "cushion", "blanket", "chair", "table", "sofa", "cabinet",
    "shelf", "wall", "floor", "ceiling", "window", "curtain", "door", "rug", "candle", "clock",
    "plate", "toy", "shoe", "person", "television", "laptop", "remote control", "towel",
)

# The name test and the instance test per embedding space (the saved graph's
# "embedding_space"). CLIP's values are the ones tuned on room_0 (see
# instance_match()); YOLOE's cosines and text scores sit on another scale, so
# its values are calibrated on Replica (scripts/calibrate_yoloe_embedding.py):
#   logit_scale      softmax temperature of target_probs()
#   min_prob         a crop names the target at this probability
#   weak_prob        not found, but this high: look again from closer
#   min_margin       instance_match(): nearer a target instance by this much
#   strong_margin    ... by this much: the target, whatever its name scores
#   moved_margin     min_margin once every remembered place of the target was seen without it: a moved
#                    target looks less like its memory. From two room_0 looks (2026-12-09): the vase on
#                    the floor -0.02..+0.04 (one poor crop -0.08), other crops named "vase" -0.10 or less
#                    but for one at -0.035.
# YOLOE's min_margin and moved_margin are measured on room_0 (2026-12-10, one object, three looks): the vase
# on the floor from 1 m, whole in view, -0.005..+0.044, cut off by the image edge -0.07..-0.05; its look-alikes
# (two white vases, the flowers) -0.078 or less. The value carried over from CLIP (0.062) rejected the right vase
# from 1 m: other vases in the memory narrow the margin. 0 means: nearer the target than any other node.
SEARCH_PARAMS = {
    "clip": {"logit_scale": 100.0, "min_prob": 0.5, "weak_prob": 0.3, "min_margin": 0.03, "strong_margin": 0.05,
             "moved_margin": -0.05},
    "yoloe": {"logit_scale": 84.1, "min_prob": 0.5, "weak_prob": 0.3, "min_margin": 0.0, "strong_margin": 0.116,
              "moved_margin": -0.03},
}


def search_params(space: str) -> dict:
    return dict(SEARCH_PARAMS[space])


# Left ZED camera of the sim Go2 in the robot base frame (x forward, y left,
# z up), metres: isaac-go2-ros2 go2/go2_sensors.py add_zed_camera()
# mount_translation (0.35, 0, 0.15) plus half the 0.12 m baseline.
GO2_LEFT_CAMERA = (0.35, 0.06, 0.15)


def mark_searched(room_json: dict, searched_ids: Iterable[str]) -> dict:
    """Returns a copy of room_json with every searched id marked. A
    searched receptacle gets "searched": true. A searched object entry
    keeps its id and class but gets status SEARCHED_NOTE, so the LLM knows
    the robot looked there and the target was not there."""
    searched = set(searched_ids)
    room = copy.deepcopy(room_json)
    for rec_id, rec in room.items():
        if rec_id in searched:
            rec["searched"] = True
        for entry in rec.get("contains", []):
            if entry.get("id") in searched:
                entry["status"] = SEARCHED_NOTE
                entry.pop("last_seen_on", None)
    return room


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def target_probs(crop_embeddings: np.ndarray, class_text_embeddings: np.ndarray,
                 target_index: int = 0, logit_scale: float = 100.0, must_win: bool = True) -> np.ndarray:
    """Zero-shot classification of each crop over the given classes (CLIP's
    softmax over scaled cosines). Returns, per crop, the target's
    probability, or 0 when another class scores higher than the target
    (must_win=False: its probability either way).

    crop_embeddings: (N, F) image embeddings. class_text_embeddings: (C, F)
    text embeddings of the class names, the target at target_index."""
    crops = np.asarray(crop_embeddings, dtype=np.float32)
    if crops.size == 0:
        return np.zeros(0, dtype=np.float32)
    logits = logit_scale * _unit(crops) @ _unit(class_text_embeddings).T
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    if not must_win:
        return probs[:, target_index].astype(np.float32)
    wins = probs.argmax(axis=1) == target_index
    return np.where(wins, probs[:, target_index], 0.0).astype(np.float32)


def instance_margin(crop_embeddings: np.ndarray, node_embeddings: np.ndarray, is_target: np.ndarray) -> np.ndarray:
    """Per crop: its best cosine to a target node (node_embeddings (M, F),
    is_target (M,) bool) minus its best cosine to any other node."""
    crops = np.asarray(crop_embeddings, dtype=np.float32)
    is_target = np.asarray(is_target, dtype=bool)
    if crops.size == 0:
        return np.zeros(0, dtype=np.float32)
    sims = _unit(crops) @ _unit(node_embeddings).T
    best_target = sims[:, is_target].max(axis=1) if is_target.any() else np.full(len(crops), -np.inf)
    best_other = sims[:, ~is_target].max(axis=1) if (~is_target).any() else np.full(len(crops), -np.inf)
    return best_target - best_other


def instance_match(crop_embeddings: np.ndarray, node_embeddings: np.ndarray, is_target: np.ndarray,
                   min_margin: float = 0.03) -> np.ndarray:
    """Per crop: does it look like one of the target's remembered instances?
    Its best cosine to a target node must beat its best cosine to any other
    node by min_margin (instance_margin). In Replica room_0 the real vase wins
    by 0.05-0.10 and a flower pot, nearest to the vase too, by under 0.01."""
    return instance_margin(crop_embeddings, node_embeddings, is_target) >= min_margin


def target_found(per_frame_probs: list[np.ndarray], min_prob: float = 0.5, min_frames: int = 2) -> bool:
    """True when at least min_frames frames have a crop with target
    probability >= min_prob. One frame is not enough: a single wrong crop
    must not end the search."""
    hits = sum(1 for p in per_frame_probs if len(p) and float(np.max(p)) >= min_prob)
    return hits >= min_frames


def candidate_classes(target: str, scene_classes: Iterable[str], extra: Iterable[str] = EXTRA_CLASSES) -> list[str]:
    """[target] + the other classes a crop is scored against. Classes that
    contain the target name or are contained in it ("coffee table" for
    "table") are left out: they would split the target's own probability."""
    t = target.strip().lower()
    others = set()
    for c in list(scene_classes) + list(extra):
        c = c.strip().lower()
        if c and c != t and t not in c and c not in t:
            others.add(c)
    return [t] + sorted(others)


def base_rotation(pose) -> np.ndarray:
    """World-from-base rotation of pose = (x, y, yaw, z[, roll, pitch]):
    Rz(yaw) Ry(pitch) Rx(roll). Roll and pitch default to 0. They matter: a
    Go2 turning in place tilts a few degrees, which lifts the floor 2 m away
    by ~0.2 m in a yaw-only projection."""
    yaw = pose[2]
    roll, pitch = (pose[4], pose[5]) if len(pose) >= 6 else (0.0, 0.0)
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def camera_points_to_world(u, v, depth, pose, K, mount=GO2_LEFT_CAMERA) -> np.ndarray:
    """Pixels (u, v) with depth along the optical axis (m) -> world points.
    pose = (x, y, yaw, z[, roll, pitch]) of the robot base in the world (sim)
    frame. The camera looks along the base's x axis; K = (fx, fy, cx, cy)."""
    u, v, d = (np.asarray(a, dtype=float) for a in (u, v, depth))
    fx, fy, cx, cy = K
    base = np.stack([d + mount[0], -(u - cx) * d / fx + mount[1], -(v - cy) * d / fy + mount[2]], axis=-1)
    return base @ base_rotation(pose).T + np.array([pose[0], pose[1], pose[3]])


def world_points_to_camera(points, pose, K, mount=GO2_LEFT_CAMERA):
    """Inverse of camera_points_to_world: world points (N, 3) -> (u, v, depth)."""
    p = np.atleast_2d(np.asarray(points, dtype=float))
    fx, fy, cx, cy = K
    base = (p - np.array([pose[0], pose[1], pose[3]])) @ base_rotation(pose)
    fwd, left, up = base[:, 0] - mount[0], base[:, 1] - mount[1], base[:, 2] - mount[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cx - fx * left / fwd
        v = cy - fy * up / fwd
    return u, v, fwd


def _visible(points, pose, depth, K, image_size, max_range, slack, margin) -> np.ndarray:
    """Per world point: inside the image, 0.2 m or more ahead, at most
    max_range m away, and not hidden (the depth there is not more than slack
    shorter than the point's)."""
    w, h = image_size
    u, v, d = world_points_to_camera(points, pose, K)
    rng = np.linalg.norm(points - np.array([pose[0], pose[1], pose[3]]), axis=1)
    ok = (d > 0.2) & (rng < max_range) & (u >= margin) & (u < w - margin) & (v >= margin) & (v < h - margin)
    out = np.zeros(len(points), dtype=bool)
    for k in np.flatnonzero(ok):
        ui, vi = int(u[k]), int(v[k])
        patch = depth[max(vi - 3, 0):vi + 4, max(ui - 3, 0):ui + 4]
        patch = patch[patch > 0]
        out[k] = patch.size == 0 or np.median(patch) >= d[k] - slack
    return out


RING_DIRS = 8


def visible_nodes(centroids: dict, views: list, K, image_size, max_range: float = 3.0,
                  slack: float = 0.3, margin: int = 20, near: float = 1.2,
                  ring_radius: float = 0.6, ring_height: float = 0.15, ring_min: int = 4) -> set:
    """Ids of the nodes the camera saw, together with the floor around them.

    centroids: id -> (x, y, z) in the world (sim) frame. views: list of
    (pose, depth) with depth an (H, W) array in metres (0 = no reading).
    A node is seen when (1) its centroid was visible in some view (see
    _visible()) and (2) at least ring_min of RING_DIRS floor points around
    it (ring_radius m out, ring_height m up: where a moved object would
    stand) were visible in some view. Without (2), a chair whose top shows
    over a table would count as searched while the floor next to it, where
    the target may now be, was hidden. A node within near m (floor plane)
    of the robot counts as seen too, hidden or not, when the camera was turned
    towards it: a look-around stopped by furniture has not seen what is behind it."""
    if not centroids:
        return set()
    ids = list(centroids)
    pts = np.array([centroids[i] for i in ids], dtype=float)
    a = np.arange(RING_DIRS) * 2 * np.pi / RING_DIRS
    ring = np.concatenate([np.stack([p[0] + ring_radius * np.cos(a), p[1] + ring_radius * np.sin(a),
                                     np.full(RING_DIRS, ring_height)], axis=1) for p in pts])
    centre_seen = np.zeros(len(ids), dtype=bool)
    ring_seen = np.zeros(len(ring), dtype=bool)
    seen = set()
    for pose, depth in views:
        dist = np.hypot(pts[:, 0] - pose[0], pts[:, 1] - pose[1])
        bearing = np.arctan2(pts[:, 1] - pose[1], pts[:, 0] - pose[0]) - pose[2]
        facing = np.abs(np.arctan2(np.sin(bearing), np.cos(bearing))) <= np.arctan2(image_size[0] / 2, K[0])
        seen.update(ids[k] for k in np.flatnonzero((dist < near) & (facing | (dist < 0.3))))
        centre_seen |= _visible(pts, pose, depth, K, image_size, max_range, slack, margin)
        ring_seen |= _visible(ring, pose, depth, K, image_size, max_range, slack, margin)
    ring_count = ring_seen.reshape(len(ids), RING_DIRS).sum(axis=1)
    seen.update(ids[k] for k in np.flatnonzero(centre_seen & (ring_count >= ring_min)))
    return seen


def localize(detections: list, K, mount=GO2_LEFT_CAMERA, max_range: float = 6.0):
    """World position of the target from its detections, or None.

    detections: list of (pose, depth, bbox) for the crops that won as the
    target, bbox = (x1, y1, x2, y2) in pixels. Each gives the point under the
    median depth of its box's centre half; the result is the median over
    detections, so a few wrong boxes do not move it."""
    pts = []
    for pose, depth, (x1, y1, x2, y2) in detections:
        cx_, cy_, hw, hh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 4, (y2 - y1) / 4
        patch = depth[int(max(cy_ - hh, 0)):int(cy_ + hh) + 1, int(max(cx_ - hw, 0)):int(cx_ + hw) + 1]
        patch = patch[(patch > 0) & (patch < max_range)]
        if patch.size == 0:     # depth kept on the object's mask only, and the mask misses the box's centre
            patch = depth[int(max(y1, 0)):int(y2) + 1, int(max(x1, 0)):int(x2) + 1]
            patch = patch[(patch > 0) & (patch < max_range)]
        if patch.size == 0:
            continue
        pts.append(camera_points_to_world(cx_, cy_, float(np.median(patch)), pose, K, mount))
    if not pts:
        return None
    return np.median(np.array(pts), axis=0)


def localize_clusters(detections: list, K, radius: float = 0.5, mount=GO2_LEFT_CAMERA, max_range: float = 6.0):
    """Like localize(), but the detections may be of different objects (a look-alike and the
    target): their points grouped greedily within radius m on the floor plane. Returns
    [(median point, detections in the group), ...], biggest group first."""
    pts = [p for p in (localize([d], K, mount, max_range) for d in detections) if p is not None]
    groups: list[list] = []
    for p in pts:
        for g in groups:
            if np.hypot(*(np.median(g, axis=0)[:2] - p[:2])) < radius:
                g.append(p)
                break
        else:
            groups.append([p])
    return sorted(((np.median(np.array(g), axis=0), len(g)) for g in groups), key=lambda t: -t[1])


def localize_views(detections: list, K, radius: float = 0.5, mount=GO2_LEFT_CAMERA, max_range: float = 6.0):
    """Like localize_clusters(), for detections = (frame id, pose, depth, bbox): returns
    [(median point, number of distinct frames in the group), ...], most frames first.
    The views of one object agree on where it is: two frames that each show a different
    look-alike are two groups of one frame (room_0 test R2_pot, 2026-12-09: a jar by the sofa
    and the pot on the coffee table, 2 m apart, counted as 2 views of the pot)."""
    groups: list[tuple[list, set]] = []
    for fid, *d in detections:
        p = localize([tuple(d)], K, mount, max_range)
        if p is None:
            continue
        for pts, frames in groups:
            if np.hypot(*(np.median(pts, axis=0)[:2] - p[:2])) < radius:
                pts.append(p)
                frames.add(fid)
                break
        else:
            groups.append(([p], {fid}))
    return sorted(((np.median(np.array(pts), axis=0), len(frames)) for pts, frames in groups), key=lambda t: -t[1])


def nearest_view(point, detections: list, radius: float = 0.5, K=None) -> float:
    """The shortest floor-plane distance from which one of the detections = (frame id, pose, depth, bbox)
    within radius of point was made."""
    d = [np.hypot(point[0] - pose[0], point[1] - pose[1]) for _, pose, depth, box in detections
         if (p := localize([(pose, depth, box)], K)) is not None and np.hypot(*(p[:2] - point[:2])) < radius]
    return float(min(d, default=np.inf))


def drop_rejected(groups: list, rejected: list, radius: float = 0.5) -> list:
    """The (point, n) groups not within radius (floor plane) of a place already looked at from close by
    and rejected. points and rejected places in the same frame."""
    return [(p, n) for p, n in groups
            if all(np.hypot(p[0] - r[0], p[1] - r[1]) >= radius for r in rejected)]


def near_regions(groups: list, regions: list, radius: float = 0.3, dz: float = 0.5) -> list:
    """The (point, n) groups at one of the regions (points in the same frame): within radius on the floor plane and
    dz in height. A region is a place where geometry appeared that no detection explains
    (task_planning/hypothesis_memory.py); its centroid is that of the part that is new, so dz is loose."""
    return [(p, n) for p, n in groups
            if any(np.hypot(p[0] - r[0], p[1] - r[1]) <= radius and abs(p[2] - r[2]) <= dz for r in regions)]


def neighbour_frames(names: list, scored: dict, min_prob: float = 0.1, reach: int = 2, most: int = 4) -> list:
    """The frames to score next to near misses. names: every usable frame in order; scored: name -> the
    target's best probability there (whether or not it won). Returns the unscored frames within reach of
    the (at most `most`) best scored frames of at least min_prob, in order."""
    at = {n: i for i, n in enumerate(names)}
    best = sorted((n for n, p in scored.items() if p >= min_prob and n in at), key=lambda n: -scored[n])[:most]
    near = {j for n in best for j in range(at[n] - reach, at[n] + reach + 1) if 0 <= j < len(names)}
    return [names[j] for j in sorted(near) if names[j] not in scored]


def next_place(centroids: dict, searched: Iterable[str], robot_xy, skip_classes: Iterable[str] = (),
               node_class: dict | None = None):
    """The nearest node not yet searched (floor-plane distance from the robot),
    or None. The fallback when the planner has no new place to offer:
    systematic coverage of the remaining memory."""
    searched, skip = set(searched), {c.lower() for c in skip_classes}
    node_class = node_class or {}
    best, best_d = None, np.inf
    for k, c in centroids.items():
        if k in searched or node_class.get(k, "").lower() in skip:
            continue
        d = float(np.hypot(c[0] - robot_xy[0], c[1] - robot_xy[1]))
        if d < best_d:
            best, best_d = k, d
    return best


def obstacle_points(views: list, K, stride: int = 8, min_range: float = 0.3, max_range: float = 2.5,
                    cell: float = 0.05, mount=GO2_LEFT_CAMERA) -> np.ndarray:
    """(N, 3) world points the depth camera hit, every stride-th pixel at
    min_range..max_range m, from views = [(pose, depth in m), ...]; nearer
    than min_range is the robot's own body. Each frame gives at most one
    point per cell-sized column and height band of 0.1 m, so a cell's count
    is the number of frames that hit it: the planner's extra_threshold is a
    vote of frames, not of pixels. The planner keeps the ones between its
    height limits as obstacles (run_navigation.py --extra_obstacles)."""
    out = []
    for pose, depth in views:
        v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
        d = depth[v, u]
        ok = (d > min_range) & (d < max_range)
        if not ok.any():
            continue
        p = camera_points_to_world(u[ok], v[ok], d[ok], pose, K, mount)
        key = np.stack([np.floor(p[:, 0] / cell), np.floor(p[:, 1] / cell), np.floor(p[:, 2] / 0.1)], axis=1)
        _, first = np.unique(key, axis=0, return_index=True)
        out.append(p[first])
    return np.concatenate(out) if out else np.zeros((0, 3))
