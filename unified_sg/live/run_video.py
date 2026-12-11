"""Track a prepared phone video with rule v1 and the track head(s); render masked videos and GT-free statistics.

For every method: the Mask2Former masks of each frame coloured by track id, labelled "id class" (class = ADE label,
display only), dormant / revived / new markers, and a status line. A side-by-side video puts the methods together.

GT-free statistics (there is no ground truth for a phone video):
  tracks             nodes created;  short: nodes with < 3 hits (mostly noise or splits)
  revivals           dormant nodes matched again;  dormant_end: nodes dormant at the end
  frame_switch       consecutive frames, mask IoU >= 0.5 (almost surely the same object), but a different track id:
                     an id-switch proxy (label-free, so it compares segmenters); frame_switch_rate = per overlapping pair
  label_mix          tracks whose detections carry more than one ADE label in >= 30 % (possible wrong merges)

python -m unified_sg.live.run_video --video test_mp4 --head outputs/unified_sg/m2/track_head_....pt [--head ...]
"""
from __future__ import annotations

import argparse
import colorsys
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import cv2
import numpy as np


def colour(tid: int):
    h = (tid * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)


def track(arg):
    from unified_sg.checks.decisions import load_head
    from unified_sg.tracker import EpisodeCache, PRESENCE, run
    from unified_sg.train_track import cache_path
    name, label, mode, head_path, pres, kw = arg
    ep = EpisodeCache(cache_path("outputs/unified_sg/cache", f"video:{name}", "dinov3-vits16plus_672"))
    pc = PRESENCE if pres else None
    if mode == "rule":
        pred, mem, _ = run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=pc, **kw)
    else:
        kw = {k: v for k, v in kw.items() if k != "continuity"}          # continuity is a rule-score term
        pred, mem, _ = run(ep, "head", load_head(head_path), gate=1.0, presence_check=pc, **kw)
    ev = [(int(f), int(t), k) for f, t, k in mem.events]
    states = {n.tid: int(n.state) for n in mem.nodes}
    return label, pred, ev, states, sum(n.present for n in mem.nodes)


def stats(ep, cls, pred, ev, states):
    hits = Counter(pred.tolist())
    out = dict(tracks=len(hits), short=sum(v < 3 for v in hits.values()),
               revivals=sum(k == "revived" for _, _, k in ev), dormant_end=sum(s == 2 for s in states.values()))
    labs = defaultdict(Counter)
    for t, c in zip(pred, cls):
        labs[int(t)][c] += 1
    out["label_mix"] = sum(1 for c in labs.values() if sum(c.values()) >= 5 and 1 - c.most_common(1)[0][1] / sum(c.values()) >= 0.3)
    sw, pairs = 0, 0
    shape = ep.shape
    from unified_sg.cues import unpack
    for fi in range(1, len(ep.frames)):
        a, b = ep.rows[fi - 1], ep.rows[fi]
        if not len(a) or not len(b):
            continue
        ma = np.stack([unpack(ep.keys["mask_q"][r], shape) for r in a]).reshape(len(a), -1).astype(np.float32)
        mb = np.stack([unpack(ep.keys["mask_q"][r], shape) for r in b]).reshape(len(b), -1).astype(np.float32)
        inter = ma @ mb.T
        iou = inter / (ma.sum(1)[:, None] + mb.sum(1)[None] - inter + 1e-6)
        for i, j in zip(*np.nonzero(iou >= 0.5)):
            pairs += 1
            sw += pred[a[i]] != pred[b[j]]
    out["frame_switch"] = int(sw)                       # label-free: masks overlapping >= 0.5 in consecutive frames
    out["frame_switch_rate"] = round(sw / max(pairs, 1), 4)
    out["overlap_pairs"] = pairs
    return out


def render(ep_video, ep, results, out_dir: Path, fps: float):
    labels = list(results)
    W, H = ep_video.W, ep_video.H
    writers = {l: cv2.VideoWriter(str(out_dir / f"{l}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)) for l in labels}
    cols = 2 if len(labels) > 1 else 1
    rows_n = (len(labels) + cols - 1) // cols
    sw, sh = W // 2 * 2 // 2, H // 2
    sbs = cv2.VideoWriter(str(out_dir / "side_by_side.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (sw * cols, sh * rows_n))
    evs = {l: defaultdict(list) for l in labels}
    for l in labels:
        for f, t, k in results[l]["events"]:
            evs[l][f].append((t, k))
    masks = ep_video._load_masks()
    seen = {l: set() for l in labels}
    alive = {l: {} for l in labels}           # tid -> state (0 tentative, 1 confirmed, 2 dormant), replayed from events
    for fi in range(len(ep.frames)):
        rgb = ep_video.rgb(int(ep.frames[fi]))
        tiles = []
        for l in labels:
            pred = results[l]["pred"]
            img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            over = img.copy()
            revived = {t for t, k in evs[l][fi] if k == "revived"}
            texts = []
            for r in ep.rows[fi]:
                t = int(pred[r])
                mk = np.unpackbits(masks["bits"][int(ep.obj[r])])[: H * W].reshape(H, W).astype(bool)
                c = colour(t)
                over[mk] = c
                cnts, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img, cnts, -1, c, 2)
                ys, xs = np.nonzero(mk)
                tag = "NEW " if t not in seen[l] else ("REV " if t in revived else "")
                texts.append((int(xs.mean()), int(ys.mean()), f"{tag}{t} {ep.cls[r]}", c))
                seen[l].add(t)
            img = cv2.addWeighted(over, 0.45, img, 0.55, 0)
            for x, y, s, c in texts:                 # white label on a dark box, with the track colour as a swatch
                (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                x0, y0 = max(0, x - tw // 2), max(th + 4, y)
                cv2.rectangle(img, (x0 - 12, y0 - th - 4), (x0 + tw + 3, y0 + 4), (0, 0, 0), -1)
                cv2.rectangle(img, (x0 - 10, y0 - th - 2), (x0 - 3, y0 + 2), c, -1)
                cv2.putText(img, s, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            for t, k in evs[l][fi]:
                alive[l][t] = {"born": 0, "revived": 1, "dormant": 2, "deleted": -1}.get(k, alive[l].get(t, 0))
            st = Counter(v for v in alive[l].values() if v >= 0)
            line = f"{l}  frame {fi}  nodes {sum(st.values())}  dormant {st[2]}  tracks so far {len(seen[l])}"
            cv2.rectangle(img, (0, 0), (W, 22), (0, 0, 0), -1)
            cv2.putText(img, line, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            writers[l].write(img)
            tiles.append(cv2.resize(img, (sw, sh)))
        while len(tiles) < cols * rows_n:
            tiles.append(np.zeros((sh, sw, 3), np.uint8))
        grid = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows_n)])
        sbs.write(grid)
    for w in writers.values():
        w.release()
    sbs.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="test_mp4")
    ap.add_argument("--head", nargs="*", default=[], help="label=checkpoint")
    ap.add_argument("--no_presence", action="store_true")
    ap.add_argument("--continuity", type=float, default=0.0, help="rule: bonus for the node matched in the previous frame")
    ap.add_argument("--same_place", action="store_true", help="merge duplicate nodes of one object (same place)")
    ap.add_argument("--tag", default="tracked", help="output folder name under the video directory")
    a = ap.parse_args()
    from unified_sg.live.video import VideoEpisode
    from unified_sg.tracker import EpisodeCache
    from unified_sg.train_track import cache_path
    out_dir = Path(f"outputs/unified_sg/video/{a.video.split('@')[0]}/{a.tag}"); out_dir.mkdir(parents=True, exist_ok=True)
    pres = not a.no_presence
    kw = dict(continuity=a.continuity, same_place=a.same_place)
    jobs = [(a.video, "rule_v1", "rule", None, pres, kw)]
    for h in a.head:
        l, p = h.split("=", 1)
        jobs.append((a.video, l, "head", p, pres, kw))
    with ProcessPoolExecutor(len(jobs), mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(track, jobs))
    ep = EpisodeCache(cache_path("outputs/unified_sg/cache", f"video:{a.video}", "dinov3-vits16plus_672"))
    from unified_sg.data.sources import open_episode
    epv = open_episode(f"video:{a.video}")
    results, summary = {}, {}
    for label, pred, ev, states, present in res:
        results[label] = dict(pred=pred, events=ev)
        summary[label] = stats(ep, ep.cls, pred, ev, states)
        summary[label]["present_frames"] = int(present)
        print(label.ljust(16), json.dumps(summary[label]), flush=True)
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=1)
    np.savez_compressed(out_dir / "tracks.npz", **{l: r["pred"] for l, r in results.items()})
    fps = epv.meta["fps"] / epv.meta.get("frame_step", 1)
    render(epv, ep, results, out_dir, fps)
    print("videos in", out_dir, flush=True)


if __name__ == "__main__":
    main()
