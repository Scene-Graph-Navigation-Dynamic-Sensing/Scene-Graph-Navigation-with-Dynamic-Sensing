"""Mesh video: how each object's 32-vertex model forms and moves over the video (rule v1 tracker).

Left:  the frame, with every node's vertex model drawn as a mesh (convex hull of its 32 vertices, wireframe) and its
       vertices, in the track's colour; bright = matched in this frame, thin = in memory but not detected now.
Right: a fixed 3D overview of the whole memory (all vertex models: confirmed in colour, tentative thin, dormant grey),
       the camera path so far and the current camera.

python -m unified_sg.live.render_mesh --video test_mp4@yoloe_sam2 --tag mesh [--same_place] [--continuity 0.1]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from unified_sg.live.run_video import colour

CONFIRMED_HITS = 2


def hull_edges(V):
    try:
        h = ConvexHull(V)
    except (QhullError, ValueError):
        return []
    e = set()
    for a, b, c in h.simplices:
        e |= {tuple(sorted((a, b))), tuple(sorted((b, c))), tuple(sorted((a, c)))}
    return list(e)


def project(P, w2c, K):
    p = P @ w2c[:3, :3].T + w2c[:3, 3]
    z = p[:, 2]
    uv = np.stack([K[0, 0] * p[:, 0] / np.maximum(z, 1e-3) + K[0, 2], K[1, 1] * p[:, 1] / np.maximum(z, 1e-3) + K[1, 2]], 1)
    return uv, z


def look_at(eye, target, up=np.array([0, 0, 1.0])):
    f = target - eye; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    R = np.stack([r, -u, f])                       # rows: camera x (right), y (down), z (forward), OpenCV axes
    w2c = np.eye(4); w2c[:3, :3] = R; w2c[:3, 3] = -R @ eye
    return w2c


def draw_mesh(img, V, w2c, K, col, thick, edges, min_z=0.05):
    uv, z = project(V, w2c, K)
    for a, b in edges:
        if z[a] > min_z and z[b] > min_z:
            cv2.line(img, tuple(np.int32(uv[a])), tuple(np.int32(uv[b])), col, thick, cv2.LINE_AA)
    for (x, y), zz in zip(uv, z):
        if zz > min_z:
            cv2.circle(img, (int(x), int(y)), 2 if thick > 1 else 1, col, -1, cv2.LINE_AA)
    return uv, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="test_mp4@yoloe_sam2")
    ap.add_argument("--tag", default="mesh")
    ap.add_argument("--continuity", type=float, default=0.0)
    ap.add_argument("--same_place", action="store_true")
    a = ap.parse_args()
    from unified_sg.data.sources import open_episode
    from unified_sg.tracker import PRESENCE, EpisodeCache, run
    from unified_sg.train_track import cache_path
    ep = EpisodeCache(cache_path("outputs/unified_sg/cache", f"video:{a.video}", "dinov3-vits16plus_672"))
    epv = open_episode(f"video:{a.video}")
    snaps = []
    pred, mem, _ = run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=PRESENCE, continuity=a.continuity,
                       same_place=a.same_place, snapshots=snaps)
    W, H, K = epv.W, epv.H, epv.K
    # overview camera: above and behind the scene, fixed for the whole video
    allV = np.concatenate([v for s in snaps[-1:] for v, *_ in s.values()] + [ep.poses[:, :3, 3]])
    lo, hi = np.percentile(allV, 2, 0), np.percentile(allV, 98, 0)
    c = (lo + hi) / 2; span = np.linalg.norm(hi - lo)
    fwd = ep.poses[0][:3, 2].copy(); fwd[2] = 0; fwd /= max(np.linalg.norm(fwd), 1e-6)
    eye = c - fwd * 0.9 * span + np.array([0, 0, 0.8 * span])
    w2c_o = look_at(eye, c)
    Ko = np.array([[W * 0.8, 0, W / 2], [0, W * 0.8, H / 2], [0, 0, 1]])
    out_dir = Path(f"outputs/unified_sg/video/{a.video.split('@')[0]}/{a.tag}"); out_dir.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out_dir / "mesh.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                         epv.meta["fps"] / epv.meta.get("frame_step", 1), (2 * W, H))
    edges_cache = {}
    for fi, snap in enumerate(snaps):
        img = cv2.cvtColor(epv.rgb(int(ep.frames[fi])), cv2.COLOR_RGB2BGR)
        img = (img * 0.6).astype(np.uint8)
        c2w = ep.poses[fi]; w2c = np.linalg.inv(c2w)
        ov = np.full((H, W, 3), 255, np.uint8)
        n_conf = 0
        for tid, (V, state, now, hits) in sorted(snap.items(), key=lambda x: x[1][2]):
            key = (tid, hash(V.tobytes()))
            edges = edges_cache.get(key) or hull_edges(V)
            edges_cache = {key: edges} if len(edges_cache) > 5000 else {**edges_cache, key: edges}
            conf = hits >= CONFIRMED_HITS and state != 2
            n_conf += conf
            col = colour(tid) if state != 2 else (170, 170, 170)
            # overview
            draw_mesh(ov, V, w2c_o, Ko, col, 2 if now else 1, edges)
            if conf or now:
                uv, z = project(V.mean(0, keepdims=True), w2c_o, Ko)
                if z[0] > 0:
                    cv2.putText(ov, str(tid), (int(uv[0, 0]) + 3, int(uv[0, 1])), 0, 0.35, (0, 0, 0), 1, cv2.LINE_AA)
            # frame: nodes in front of the camera
            if state == 2:
                continue
            uv, z = draw_mesh(img, V, w2c, K, col, 2 if now else 1, edges)
            m = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            if m.sum() >= 8 and now:
                x, y = np.int32(uv[m].mean(0))
                cv2.putText(img, f"{tid}", (x, y), 0, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, f"{tid}", (x, y), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        # camera path and frustum in the overview
        path, z = project(ep.poses[: fi + 1, :3, 3], w2c_o, Ko)
        for p0, p1 in zip(path[:-1], path[1:]):
            cv2.line(ov, tuple(np.int32(p0)), tuple(np.int32(p1)), (60, 60, 60), 1, cv2.LINE_AA)
        corners = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
        fr = np.concatenate([[c2w[:3, 3]], [(np.linalg.inv(K) @ np.array([u, v, 1])) * 0.3 @ c2w[:3, :3].T + c2w[:3, 3]
                                            for u, v in corners]])
        fuv, fz = project(fr, w2c_o, Ko)
        for k in range(1, 5):
            cv2.line(ov, tuple(np.int32(fuv[0])), tuple(np.int32(fuv[k])), (0, 0, 0), 1, cv2.LINE_AA)
            cv2.line(ov, tuple(np.int32(fuv[k])), tuple(np.int32(fuv[k % 4 + 1])), (0, 0, 0), 1, cv2.LINE_AA)
        cv2.rectangle(img, (0, 0), (W, 22), (0, 0, 0), -1)
        cv2.putText(img, f"frame {fi}  32-vertex models (bright = matched now)", (6, 16), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(ov, (0, 0), (W, 22), (235, 235, 235), -1)
        cv2.putText(ov, f"memory: {len(snap)} nodes, {n_conf} confirmed (colour), dormant grey", (6, 16), 0, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        vw.write(np.hstack([img, ov]))
    vw.release()
    print("wrote", out_dir / "mesh.mp4", "ids", len(set(pred.tolist())), flush=True)


if __name__ == "__main__":
    main()
