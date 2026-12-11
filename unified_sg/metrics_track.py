"""Tracking metrics on an episode with ground-truth ids and change events (M2).

  IDF1            identity F1: detections assigned to the track best matched to their object (one-to-one)
  ID switches     times an object's track id changes between its consecutive detections
  tracks / objects   number of tracks made vs ground-truth objects (above 1 = duplicates)
  moved kept      for objects moved/carried during the episode: share of their detections after the move that keep
                  the track id they had before it (revival of the right memory node)
  removed dormant objects taken away: is their node dormant by the end?
  false dormant   dormancy events of objects that were never moved or removed
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment


def idf1(gt: np.ndarray, pred: np.ndarray) -> float:
    g, gi = np.unique(gt, return_inverse=True)
    p, pi = np.unique(pred, return_inverse=True)
    C = np.zeros((len(g), len(p)))
    np.add.at(C, (gi, pi), 1)
    r, c = linear_sum_assignment(-C)
    return float(C[r, c].sum() / len(gt))


def evaluate(cache, pred: np.ndarray, mem, events: list) -> dict:
    gt = cache.obj
    order = np.argsort(cache.det_frame, kind="stable")
    sw = 0
    last = {}
    for r in order:
        o = gt[r]
        if o in last and last[o] != pred[r]:
            sw += 1
        last[o] = pred[r]
    frame_of = cache.frames[cache.det_frame]                 # video frame number of each detection
    moved, removed, changed = {}, set(), set()
    for e in events:
        for o in e["objects"]:
            o = int(o)
            if e["type"] in ("move", "carry"):
                moved.setdefault(o, e["frame"]); changed.add(o)
            elif e["type"] == "remove":
                removed.add(o); changed.add(o)
    kept = []
    for o, fe in moved.items():
        before = pred[(gt == o) & (frame_of < fe)]
        after = pred[(gt == o) & (frame_of >= fe)]
        if len(before) and len(after):
            tid = Counter(before).most_common(1)[0][0]
            kept.append(float((after == tid).mean()))
    by_gt = {}
    for n in mem.nodes:
        by_gt.setdefault(n.gt, []).append(n)
    rem = [any(n.state == 2 for n in by_gt.get(o, [])) for o in removed if o in set(gt)]
    gt_of_tid = {n.tid: n.gt for n in mem.nodes}
    false_dorm = sum(1 for fi, tid, ev in mem.events if ev == "dormant" and gt_of_tid.get(tid, -1) not in changed)
    return {"idf1": idf1(gt, pred), "id_switches": sw, "n_det": int(len(gt)), "n_objects": int(len(np.unique(gt))),
            "n_tracks": int(len(np.unique(pred))),
            "moved_kept": float(np.mean(kept)) if kept else None, "n_moved_seen": len(kept),
            "removed_dormant": float(np.mean(rem)) if rem else None, "n_removed_seen": len(rem),
            "false_dormant": int(false_dorm),
            "revivals": int(sum(1 for e in mem.events if e[2] == "revived"))}
