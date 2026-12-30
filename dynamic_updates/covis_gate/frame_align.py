"""Each new frame aligned to the memory's anchors on its own (cfg "frame_icp").

Step 2 of run_covis_update.py moves the whole visit by one rigid transform, which cannot take out what the robot's
pose drifts within the visit. On the real Go2 (ZED 2i, 2026-12-22) two views of one surface disagree by 15 / 24 cm at
1 / 2 m with the robot's poses and by 1.6 / 5.4 cm once aligned, against a tolerance of 3.4 / 6.6 cm.

Point-to-plane ICP with a Tukey loss, against anchor voxels only (walls, floor, objects that hardly move), so an object
that moved neither pulls the frame nor is explained away by it. A correction is taken only when it is small and more of
the frame then lies on the map.
"""
from __future__ import annotations

import numpy as np

DEFAULTS = {
    "frame_icp": False,
    "frame_icp_points": 6000,        # points of a frame that are matched
    "frame_icp_start_m": 0.20,       # matching distance of the first pass; then a third of it, then frame_fit_distance_m
    "frame_icp_max_m": 0.40,         # a larger correction is a wrong match, not drift
    "frame_icp_max_deg": 10.0,
    "pose_err_frames": 24,           # visit_pose_error(): evidence frames measured
    "pose_err_unknown_m": 0.10,      # ... and its answer when fewer than 5 of them can be
}


def anchor_cloud(pts: np.ndarray, voxel: float = 0.02):
    import open3d as o3d

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(pts, np.float64))).voxel_down_sample(voxel)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.08, max_nn=30))
    return pcd


def align_points(world: np.ndarray, anchors, fit_dist: float, cfg: dict) -> tuple[np.ndarray, dict]:
    """(4x4 world correction, report) for one frame's world points; the identity when no correction is taken."""
    import open3d as o3d

    reg = o3d.pipelines.registration
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(world, np.float64)))
    before = reg.evaluate_registration(src, anchors, fit_dist, np.eye(4)).fitness
    centre = np.asarray(world, np.float64).mean(0)
    T = np.eye(4)
    for d in (cfg["frame_icp_start_m"], cfg["frame_icp_start_m"] / 3, fit_dist):
        est = reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=d))
        T = reg.registration_icp(src, anchors, d, T, est, reg.ICPConvergenceCriteria(max_iteration=30)).transformation
    after = reg.evaluate_registration(src, anchors, fit_dist, T).fitness
    shift = float(np.linalg.norm(T[:3, :3] @ centre + T[:3, 3] - centre))       # where the frame looks, not at the origin
    deg = float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))))
    ok = after > before and shift <= cfg["frame_icp_max_m"] and deg <= cfg["frame_icp_max_deg"]
    return (np.array(T) if ok else np.eye(4)), {"used": bool(ok), "fit_before": round(before, 3), "fit_after": round(after, 3),
                                                "shift_m": round(shift, 3), "deg": round(deg, 2)}


def map_frame_poses(observations: dict) -> dict:
    """Instead of relocalize() when both visits share one metric frame: the recorded poses as they are."""
    for o in observations.values():
        o["pose"] = o["sim3_pose"] = np.array(o["c2b"], np.float64)
    return {"T": np.eye(4), "method": "map_frame", "demoted": [], "scale": 1.0, "rotation_deg": 0.0, "translation_m": 0.0}


def align_frames(observations: dict, anchor_pts: np.ndarray, cfg: dict) -> dict:
    """Corrects every observation's "pose" in place; returns the summary."""
    anchors = anchor_cloud(anchor_pts)
    rng = np.random.default_rng(0)
    rows = []
    for o in observations.values():
        p = o["point"][o["valid"]]
        if len(p) < 500:
            continue
        p = p[rng.choice(len(p), min(len(p), cfg["frame_icp_points"]), replace=False)].astype(np.float64)
        T, row = align_points(p @ o["pose"][:3, :3].T + o["pose"][:3, 3], anchors, cfg["frame_fit_distance_m"], cfg)
        o["pose"] = T @ o["pose"]
        rows.append(row)
    used = [r for r in rows if r["used"]]
    med = lambda k, rs: round(float(np.median([r[k] for r in rs])), 3) if rs else None
    return {"frames": len(rows), "corrected": len(used), "shift_m_median": med("shift_m", used), "deg_median": med("deg", used),
            "fit_before_median": med("fit_before", rows), "fit_after_median": med("fit_after", used)}


def feature_pose(o: dict, memory, matcher, neighbours: int = 8, inlier_m: float = 0.05, min_inliers: int = 60):
    """One frame's camera pose in the memory's map from image features (SuperPoint + LightGlue against the nearest memory
    frames, lifted to 3D on both sides, RANSAC), or None: independent of the surfaces align_frames() slides on.
    matcher: relocalize.AnchorMatcher. Returns {"pose", "points" (inliers, camera frame), "residual_m", "matches", "inliers"}."""
    from relocalize import ransac_umeyama
    from run_projection_update import lift, nearest_memory_frames

    f, S, D = matcher.new_feature(o), [], []
    for j in nearest_memory_frames(o["pose"], memory.poses, neighbours, 1.0):
        kn, km = matcher.match(f, int(j))
        if len(kn) < 20:
            continue
        s, vs = lift(kn, o["point"], o["valid"])
        d, vd = lift(km, *memory.geometry(int(j)))
        k = vs & vd & (s[:, 2] < 5) & (d[:, 2] < 5)
        M = memory.poses[int(j)]
        S.append(s[k]); D.append(d[k] @ M[:3, :3].T + M[:3, 3])
    n = int(sum(map(len, S)))
    if n < min_inliers:
        return None
    S, D = np.concatenate(S), np.concatenate(D)
    T, inl, _ = ransac_umeyama(S, D, inlier_m, False)
    if T is None or inl.sum() < max(min_inliers, 0.3 * n):
        return None
    T = np.asarray(T, float)
    res = np.linalg.norm(S[inl] @ T[:3, :3].T + T[:3, 3] - D[inl], axis=1)
    return {"pose": T, "points": S[inl], "residual_m": float(np.median(res)), "matches": n, "inliers": int(inl.sum())}


def pose_offset(points: np.ndarray, A: np.ndarray, B: np.ndarray) -> float:
    """Median distance between points (camera frame) placed by pose A and by pose B."""
    return float(np.median(np.linalg.norm(points @ (A[:3, :3] - B[:3, :3]).T + A[:3, 3] - B[:3, 3], axis=1)))


def visit_pose_error(frames: list, memory, cfg: dict) -> dict:
    """How far this visit's frames still are from the memory after alignment: the median offset from their feature poses."""
    from relocalize import AnchorMatcher

    pick = sorted(set(np.linspace(0, len(frames) - 1, min(cfg["pose_err_frames"], len(frames))).round().astype(int))) if frames else []
    matcher = AnchorMatcher(memory, None, None, cfg)
    off = []
    for i in pick:
        fp = feature_pose(frames[i], memory, matcher)
        if fp is not None:
            off.append(pose_offset(fp["points"], frames[i]["pose"], fp["pose"]))
    known = len(off) >= 5
    return {"pose_err_m": round(float(np.median(off)), 3) if known else cfg["pose_err_unknown_m"], "measured": known,
            "frames": len(pick), "with_feature_pose": len(off),
            "quartiles_m": [round(float(v), 3) for v in np.percentile(off, [25, 75])] if off else None}
