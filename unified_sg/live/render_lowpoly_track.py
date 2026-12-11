"""Low-poly shapes forming under the rule tracker (no ground truth used for tracking): every node keeps a carved solid
(lowpoly.SolidMap) updated from each matched view and reset when the node is judged moved; every STEP frames the chosen
objects' shapes are refitted (hybrid parts, <= 64 vertices) from their own solids.

Video: camera frame with the chosen tracks' masks | 3D view (slow orbit) of their current low-poly shapes, flat grey,
labelled "id class"; a move reset or a merge is flagged on the shape. Ground truth only picks which objects to show
(the track holding most of each chosen object's detections) and reports the tracker's switches for them.

python -m unified_sg.live.render_lowpoly_track --episode house_s7003_v2_ep000 --objects 481,182,468 --out dir
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from unified_sg import lowpoly as lp
from unified_sg.cues import unpack
from unified_sg.live.render_lowpoly import GREY, render_flat
from unified_sg.live.render_shapes import look_at
from unified_sg.live.run_video import colour


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", default="house_s7003_v2_ep000")
    ap.add_argument("--objects", required=True, help="ground-truth ids to show")
    ap.add_argument("--step", type=int, default=10, help="refit the shapes every STEP frames")
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import unified_sg.tracker as T
    from unified_sg.train_track import cache_path
    ep = T.EpisodeCache(cache_path("outputs/unified_sg/cache", a.episode, "dinov3-vits16plus_672"))
    want = [int(x) for x in a.objects.split(",")]
    shapes = defaultdict(dict)                 # fi -> tid -> (V, F, kind summary)
    last_fit = {}                              # tid -> solid views at the last fit
    resets = defaultdict(list)                 # tid -> frames where its solid restarted (move)
    fit_ms, carve_ms = [], []
    prev_solid = {}

    def hook(fi, mem):
        for n in mem.nodes:
            if n.solid is None:
                continue
            if n.tid in prev_solid and prev_solid[n.tid] is not n.solid and n.solid.views <= 1:
                resets[n.tid].append(fi)
            prev_solid[n.tid] = n.solid
        if fi % a.step:
            return
        for n in mem.nodes:
            if n.gt not in want or n.solid is None or n.solid.views < 2:
                continue
            if last_fit.get(n.tid) == n.solid.views:
                continue
            t0 = time.perf_counter()
            S = n.solid.solid()
            pieces, st, _ = lp.fit_hybrid(S, a.budget)
            fit_ms.append(1e3 * (time.perf_counter() - t0))
            V, F = lp.pieces_mesh(pieces)
            shapes[fi][n.tid] = (V, F, st)
            last_fit[n.tid] = n.solid.views

    # carve cost: time SolidMap.add during the run
    orig_add = lp.SolidMap.add

    def timed_add(self, P, cam=None):
        t0 = time.perf_counter(); orig_add(self, P, cam); carve_ms.append(1e3 * (time.perf_counter() - t0))
    lp.SolidMap.add = timed_add
    t0 = time.perf_counter()
    pred, mem, _ = T.run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=T.PRESENCE, same_place=True,
                         n_vert=32, solid=True, frame_hook=hook)
    t_run = time.perf_counter() - t0
    lp.SolidMap.add = orig_add
    # tracks per chosen object (after merges): the one with most of its detections; switches = other tracks it used
    from unified_sg.data.dynamic_scenes import DEFAULT_ROOT, Episode
    events = ep.events if ep.events is not None else Episode(f"{DEFAULT_ROOT}/{a.episode}").events
    moved = {int(o): e["frame"] for e in events if e["type"] in ("move", "carry") for o in e["objects"]}
    report = {}
    for o in want:
        c = Counter(pred[ep.obj == o].tolist())
        if c:
            report[o] = dict(cls=str(ep.cls[ep.obj == o][0]), main_track=int(c.most_common(1)[0][0]),
                             tracks=dict((int(k), int(v)) for k, v in c.most_common()), moved_at=moved.get(o),
                             solid_resets=resets.get(int(c.most_common(1)[0][0]), []))
            print(o, json.dumps(report[o]), flush=True)
    tracks_shown = {}
    for o, r in report.items():
        for t in r["tracks"]:
            tracks_shown[mem.resolve(t)] = (o, r["cls"])
    # render: camera frame | one tile per chosen object, centred on the shape of the track holding it now
    import pickle
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(shapes=dict(shapes), pred=pred, alias=mem.alias), open(out / "shapes.pkl", "wb"))
    from unified_sg.data.sources import open_episode
    epv = open_episode(a.episode)
    H0, W0 = epv.rgb(0).shape[:2]
    T_ = 240; cols = 4; rows_t = (len(want) + cols - 1) // cols
    Hh = T_ * rows_t; Wf = int(W0 * Hh / H0)
    vw = cv2.VideoWriter(str(out / "lowpoly_track.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (Wf + cols * T_, Hh + 28))
    Kr = np.array([[T_ * 1.0, 0, T_ / 2], [0, T_ * 1.0, T_ / 2], [0, 0, 1.0]])
    cur, holder, changed = {}, {}, {}
    nF = len(ep.frames)
    for fi in range(nF):
        for t, v in shapes.get(fi, {}).items():
            cur[mem.resolve(t)] = v
        img = cv2.cvtColor(epv.rgb(int(ep.frames[fi])), cv2.COLOR_RGB2BGR)
        over = img.copy()
        for r in ep.rows[fi]:
            o = int(ep.obj[r]); t = int(pred[r])
            if o not in want:
                continue
            if holder.get(o) != t:
                if o in holder:
                    changed[o] = fi
                holder[o] = t
            mk = cv2.resize(unpack(ep.keys["mask_q"][r], ep.shape).astype(np.uint8), (W0, H0),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
            over[mk] = colour(t)
            ys, xs = np.nonzero(mk)
            if len(xs):
                cv2.putText(over, f"{t} {ep.cls[r]}", (int(xs.mean()), int(ys.mean())), 0, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        img = cv2.resize(cv2.addWeighted(over, 0.5, img, 0.5, 0), (Wf, Hh))
        tiles = []
        for o in want:
            tile = np.zeros((T_, T_, 3), np.uint8)
            t = holder.get(o)
            if t is not None and t in cur and len(cur[t][1]):
                V, F, st = cur[t]
                c = (V.min(0) + V.max(0)) / 2
                rr = max(np.linalg.norm(V.max(0) - V.min(0)) * 1.3, 0.2)
                ang = 2 * np.pi * fi / nF * 1.5
                w2c = look_at(c + rr * np.array([np.cos(ang) * 0.87, np.sin(ang) * 0.87, 0.5]), c)
                tile = render_flat(V, F, w2c, Kr, size=T_)
            cl = report.get(o, {}).get("cls", "")
            cv2.putText(tile, f"{cl} (obj {o})", (5, 16), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            if t is not None:
                cv2.putText(tile, f"track {t}", (5, 34), 0, 0.45, colour(t), 1, cv2.LINE_AA)
                if t in cur:
                    cv2.putText(tile, f"{cur[t][2].get('vertices', 0)} v, {cur[t][2].get('parts', 0)} parts", (5, T_ - 8), 0, 0.4,
                                (180, 180, 180), 1, cv2.LINE_AA)
            if o in changed and fi - changed[o] < 30:
                cv2.putText(tile, "NEW TRACK", (T_ - 95, 16), 0, 0.45, (80, 80, 255), 1, cv2.LINE_AA)
            if any(fi - 20 <= f <= fi for f in resets.get(t, [])):
                cv2.putText(tile, "MOVED: reset", (T_ - 110, 34), 0, 0.45, (80, 200, 255), 1, cv2.LINE_AA)
            if report.get(o, {}).get("moved_at") is not None and ep.frames[fi] >= report[o]["moved_at"]:
                cv2.putText(tile, "(moved in GT)", (5, 52), 0, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
            cv2.rectangle(tile, (0, 0), (T_ - 1, T_ - 1), (60, 60, 60), 1)
            tiles.append(tile)
        while len(tiles) < rows_t * cols:
            tiles.append(np.zeros((T_, T_, 3), np.uint8))
        grid = np.vstack([np.hstack(tiles[k * cols:(k + 1) * cols]) for k in range(rows_t)])
        bar = np.zeros((28, Wf + cols * T_, 3), np.uint8)
        cv2.putText(bar, f"frame {fi}/{nF}  rule tracker + carved solids; each object's shape (<= {a.budget} vertices) "
                    f"refit every {a.step} frames", (8, 19), 0, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
        vw.write(np.vstack([bar, np.hstack([img, grid])]))
    vw.release()
    stats = dict(run_s=round(t_run, 1), frames=nF, carve_ms_per_view=round(float(np.mean(carve_ms)), 2),
                 carve_ms_per_frame=round(float(np.sum(carve_ms)) / nF, 2),
                 fit_ms_mean=round(float(np.mean(fit_ms)), 1) if fit_ms else None, fits=len(fit_ms), objects=report)
    json.dump(stats, open(out / "stats.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k != "objects"}), flush=True)


if __name__ == "__main__":
    main()
