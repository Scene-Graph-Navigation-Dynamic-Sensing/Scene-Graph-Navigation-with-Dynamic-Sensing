"""Tracking with voxel models (<= 256 adaptive voxels per object) on our own detections, as a video.

Left: the camera frame with each detection's mask in its track's colour, labelled "track class".
Right: the room seen from outside (slow orbit): every track's voxel model as it stands after this frame, in the
track's colour; objects seen in this frame are bright and outlined, dormant ones dark; the camera is the white marker.
Bar: frame, number of tracks, and the episode's ground-truth change events as they happen (display only).

Ground truth is used only for the scores in stats.json (detections matched to an annotated object; see
sources.DetEpisode), never by the tracker.

python -m unified_sg.live.render_vox_track --episode det:living_room_s0_ep000@yoloe_sam2 --out dir
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("UNIFIED_SG_DEVICE", "cuda")      # batched cues on the GPU (75 ms/frame vs 1.3 s on the CPU)
from unified_sg.cues import unpack
from unified_sg.memory import DORMANT, TENTATIVE
from unified_sg.live.render_shapes import look_at
from unified_sg.live.run_video import colour

# exposed-face quads of a unit cube: (neighbour offset, 4 corners)
FACES = [((-1, 0, 0), [[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]]), ((1, 0, 0), [[1, 0, 0], [1, 0, 1], [1, 1, 1], [1, 1, 0]]),
         ((0, -1, 0), [[0, 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0]]), ((0, 1, 0), [[0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]]),
         ((0, 0, -1), [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]), ((0, 0, 1), [[0, 0, 1], [0, 1, 1], [1, 1, 1], [1, 0, 1]])]
LIGHT = np.array([0.35, 0.55, 0.75]) / np.linalg.norm([0.35, 0.55, 0.75])       # world, from above
STRUCT = ("wall", "floor", "ceiling", "window", "door", "atrium", "extrude", "room", "curtain", "rug", "carpet",
          "stair", "beam", "skylight", "panel", "tile", "parquet", "hardwood", "mat")
BIG_M = 2.6               # a track whose points (94 % of them) span more than this (m) on a side is room structure


def robust_span(cnt, sm, lo=0.03, hi=0.97):
    M = sm / cnt[:, None]
    out = 0.0
    for d in range(3):
        o = np.argsort(M[:, d]); c = np.cumsum(cnt[o]) / cnt.sum()
        out = max(out, float(np.interp(hi, c, M[o, d]) - np.interp(lo, c, M[o, d])))
    return out
SHADE = np.array([0.35 + 0.65 * max(0.0, float(np.dot(n, LIGHT))) for n, _ in FACES])


def _code(k):
    k = k.astype(np.int64) + (1 << 20)
    return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


def quads(keys, s):
    """Exposed faces of the occupied voxels -> corners [Q, 4, 3], face kind [Q]."""
    code = _code(keys)
    C, kind = [], []
    for f, (n, quad) in enumerate(FACES):
        free = ~np.isin(_code(keys + np.array(n)), code)
        if free.any():
            C.append((keys[free][:, None, :] + np.array(quad)[None]) * s); kind.append(np.full(free.sum(), f))
    if not C:
        return np.zeros((0, 4, 3)), np.zeros(0, int)
    return np.concatenate(C), np.concatenate(kind)


NEAR = 0.25               # m: faces nearer the virtual camera than this are not drawn


def draw_room(objs, w2c, K, size, cam_pos=None):
    """objs: (corners [Q,4,3], kind [Q], colour bgr, mode 0 dormant / 1 kept / 2 seen now). Painter's algorithm."""
    W, H = size
    img = np.zeros((H, W, 3), np.uint8)
    allc, allcol, alledge = [], [], []
    R, t = w2c[:3, :3], w2c[:3, 3]
    eye = -R.T @ t
    for C, kind, col, mode in objs:
        if not len(C):
            continue
        nrm = np.array([FACES[k][0] for k in kind], float)
        front = ((eye - C.mean(1)) * nrm).sum(1) > 0                     # back faces culled
        C, kind = C[front], kind[front]
        b = (0.35, 0.8, 1.0)[mode]
        cols = np.array(col, float)[None] * SHADE[kind][:, None] * b
        allc.append(C); allcol.append(cols); alledge += [mode == 2] * len(C)
    if not allc:
        return img
    C = np.concatenate(allc); cols = np.concatenate(allcol); edge = np.array(alledge)
    Cc = C @ R.T + t
    ok = (Cc[..., 2] > NEAR).all(1)
    Cc, cols, edge = Cc[ok], cols[ok], edge[ok]
    uv = Cc[..., :2] / Cc[..., 2:3] * K[0, 0] + K[:2, 2]
    for i in np.argsort(-Cc[..., 2].mean(1)):
        p = np.int32(np.round(uv[i] * 4))
        cv2.fillConvexPoly(img, p, tuple(int(v) for v in cols[i]), cv2.LINE_AA, shift=2)
        if edge[i]:
            cv2.polylines(img, [p], True, (235, 235, 235), 1, cv2.LINE_AA, shift=2)
        else:
            cv2.polylines(img, [p], True, tuple(int(v * 0.6) for v in cols[i]), 1, cv2.LINE_AA, shift=2)
    if cam_pos is not None:
        pc = R @ cam_pos + t
        if pc[2] > 0.05:
            x, y = np.int32(pc[:2] / pc[2] * K[0, 0] + K[:2, 2])
            cv2.circle(img, (x, y), 7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(img, "camera", (x + 9, y + 4), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", default="det:living_room_s0_ep000@yoloe_sam2")
    ap.add_argument("--n_vert", default="vox512")
    ap.add_argument("--view", default="auto", choices=["auto", "orbit", "follow"],
                    help="orbit: the whole room from outside; follow: behind and above the camera, looking where it "
                         "looks (auto: follow for recorded videos, orbit otherwise)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import unified_sg.tracker as T
    from unified_sg.data.sources import open_episode
    from unified_sg.metrics_track import evaluate
    from unified_sg.train_track import cache_path
    ep = T.EpisodeCache(cache_path("outputs/unified_sg/cache", a.episode, "dinov3-vits16plus_672"))
    snaps = []

    def hook(fi, mem):                     # keys arrays are replaced (not changed in place) on every add: keep refs
        snaps.append({n.tid: (n.av.keys, float(n.av.s), int(n.state), n.last_seen == fi, n.centroid.copy(), n.av.cnt, n.av.sum)
                      for n in mem.nodes if n.av is not None and n.state != TENTATIVE})

    t0 = time.perf_counter()
    pred, mem, _ = T.run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=T.PRESENCE, same_place=True, merge=True,
                         n_vert=a.n_vert, frame_hook=hook)
    t_run = time.perf_counter() - t0
    nF = len(ep.frames)
    # scores on the detections of annotated objects (ids < UNMATCHED); unmatched detections are left out
    from unified_sg.data.sources import DetEpisode
    events = ep.events if ep.events is not None else []
    has_gt = a.episode.startswith("det:") or not a.episode.startswith("video:")
    gt_ok = ep.obj < DetEpisode.UNMATCHED
    from unified_sg.metrics_track import idf1
    stats = dict(episode=a.episode, shape=a.n_vert, frames=nF, detections=int(len(pred)),
                 detections_on_annotated=int(gt_ok.sum()), run_s=round(t_run, 1),
                 ms_per_frame=round(1e3 * t_run / nF, 1), tracks=int(len(set(mem.resolve(int(t)) for t in pred))),
                 annotated_objects=int(len(set(ep.obj[gt_ok].tolist()))),
                 idf1_annotated=round(float(idf1(ep.obj[gt_ok], pred[gt_ok])), 4))
    if not has_gt:                          # a recorded video: no ground truth, no scores
        for k in ("detections_on_annotated", "annotated_objects", "idf1_annotated"):
            stats.pop(k)
    try:
        if not has_gt:
            raise ValueError("no ground truth")
        ev = evaluate(ep, pred, mem, events)
        stats["metrics_all"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ev.items()
                                if not isinstance(v, (list, dict))}
    except Exception as e:                  # the full metric set assumes every detection is an annotated object
        stats["metrics_all"] = f"skipped: {e!r}"
    sizes = [float(n.av.s) for n in mem.nodes if n.av is not None]
    stats["voxel_cm"] = dict(min=round(100 * min(sizes), 1), median=round(100 * float(np.median(sizes)), 1),
                             at_floor=round(float(np.mean(np.array(sizes) <= 0.0201)), 2))
    print(json.dumps(stats), flush=True)
    # class per track: the detector's most common label over its detections
    lab = defaultdict(Counter)
    for r, t in enumerate(pred):
        lab[mem.resolve(int(t))][str(ep.cls[r])] += 1
    name = {t: c.most_common(1)[0][0] for t, c in lab.items()}
    # structure (walls, floor, windows, doors, and anything bigger than BIG_M) is tracked but not drawn in the 3D view
    span_t = {}
    for sn in snaps:
        for tid, (keys, s, st, now, cen, cnt, sm) in sn.items():
            if now and len(cnt):
                t = mem.resolve(tid)
                span_t[t] = max(span_t.get(t, 0.0), robust_span(cnt, sm))
    hidden = {t for t in span_t if span_t[t] > BIG_M or any(w in name.get(t, "").lower() for w in STRUCT)}
    stats["hidden_structure_tracks"] = sorted(f"{t} {name.get(t, '')}" for t in hidden)
    # view: the room's objects from outside, slow orbit
    cents = np.array([n.centroid for n in mem.nodes if n.tid not in hidden] or [n.centroid for n in mem.nodes])
    c = np.median(cents, 0); c[2] = np.percentile(cents[:, 2], 30)
    span = max(float(np.percentile(np.linalg.norm(cents[:, :2] - c[:2], axis=1), 90)), 1.5)
    epv = open_episode(a.episode)
    H0, W0 = epv.H, epv.W
    Hh = 540; Wf = int(W0 * Hh / H0); Wr = 760
    Kr = np.array([[Wr * 0.75, 0, Wr / 2], [0, Wr * 0.75, Hh / 2], [0, 0, 1.0]])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out / "vox_track.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (Wf + Wr, Hh + 30))
    qcache = {}
    view = a.view if a.view != "auto" else ("follow" if a.episode.startswith("video:") else "orbit")
    sm_eye = sm_tgt = None
    ev_frames = [(e["frame"], f'{e["type"]} {",".join(str(o) for o in e["objects"])}') for e in events]
    for fi in range(nF):
        f = int(ep.frames[fi])
        img = cv2.cvtColor(epv.rgb(f), cv2.COLOR_RGB2BGR)
        over = img.copy()
        txt = []
        for r in ep.rows[fi]:
            t = mem.resolve(int(pred[r]))
            mk = cv2.resize(unpack(ep.keys["mask_q"][r], ep.shape).astype(np.uint8), (W0, H0),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
            over[mk] = colour(t)
            ys, xs = np.nonzero(mk)
            if len(xs):
                txt.append((f"{t} {ep.cls[r]}", int(xs.mean()), int(ys.mean())))
        img = cv2.addWeighted(over, 0.55, img, 0.45, 0)
        for s_, x, y in txt:
            cv2.putText(img, s_, (x - 25, y), 0, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, s_, (x - 25, y), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        img = cv2.resize(img, (Wf, Hh))
        objs, labels = [], []
        for tid, (keys, s, state, now, cen, _c, _s) in snaps[fi].items():
            k = (id(keys), s)
            if k not in qcache:
                qcache[k] = quads(keys, s)
            Cq, kind = qcache[k]
            t = mem.resolve(tid)
            if t in hidden:
                continue
            mode = 0 if state == DORMANT else (2 if now else 1)
            objs.append((Cq, kind, colour(t), mode))
            if mode == 2:
                labels.append((f"{t} {name.get(t, '')}", cen))
        if view == "orbit":
            ang = 2 * np.pi * fi / nF * 0.5 + 0.6
            eye = c + np.array([np.cos(ang) * span * 1.45, np.sin(ang) * span * 1.45, span * 1.1])
            w2c = look_at(eye, c)
        else:                                  # follow: what the camera looks at, from behind / above, smoothed
            c2w = ep.poses[fi].astype(float)
            dq = ep.depth_q[fi]
            d = float(np.clip(np.median(dq[dq > 0]) if (dq > 0).any() else 1.5, 0.6, 3.0))
            fwd = c2w[:3, 2]
            fh = np.array([fwd[0], fwd[1], 0.0]); fh /= max(np.linalg.norm(fh), 1e-6)
            tgt = c2w[:3, 3] + fwd * d
            sway = 0.45 * np.sin(2 * np.pi * fi / 120)
            Rz = np.array([[np.cos(sway), -np.sin(sway), 0], [np.sin(sway), np.cos(sway), 0], [0, 0, 1]])
            eye = tgt + Rz @ (-fh * d * 1.5) + np.array([0, 0, d * 1.1])
            sm_tgt = tgt if sm_tgt is None else 0.9 * sm_tgt + 0.1 * tgt
            sm_eye = eye if sm_eye is None else 0.9 * sm_eye + 0.1 * eye
            w2c = look_at(sm_eye, sm_tgt)
        room = draw_room(objs, w2c, Kr, (Wr, Hh), cam_pos=ep.poses[fi][:3, 3].astype(float))
        for s_, p in labels:
            pc = w2c[:3, :3] @ p + w2c[:3, 3]
            if pc[2] > 0.05:
                x, y = np.int32(pc[:2] / pc[2] * Kr[0, 0] + Kr[:2, 2])
                cv2.putText(room, s_, (x - 20, y - 10), 0, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(room, s_, (x - 20, y - 10), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(room, f"{view} view   voxel models (<= {a.n_vert[3:]} voxels each), {len(objs)} object tracks (walls/floor/windows/doors hidden)", (8, 20), 0, 0.5,
                    (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(room, "bright+outlined: seen now   dark: dormant", (8, Hh - 10), 0, 0.42, (170, 170, 170), 1, cv2.LINE_AA)
        bar = np.zeros((30, Wf + Wr, 3), np.uint8)
        msg = (f"frame {f}  YOLOE+SAM2 detections, " + ("GT depth + pose" if has_gt else "Depth Anything 3 + DROID-SLAM")
               + ", rule tracker with voxel models")
        cur = [e for fr, e in ev_frames if 0 <= f - fr < 60]
        cv2.putText(bar, msg, (8, 20), 0, 0.52, (220, 220, 220), 1, cv2.LINE_AA)
        if cur:
            cv2.putText(bar, "GT event: " + "; ".join(cur), (Wf + 200, 20), 0, 0.52, (80, 200, 255), 1, cv2.LINE_AA)
        vw.write(np.vstack([bar, np.hstack([img, room])]))
    vw.release()
    json.dump(stats, open(out / "stats.json", "w"), indent=1)
    print("video", out / "vox_track.mp4", flush=True)


if __name__ == "__main__":
    main()
