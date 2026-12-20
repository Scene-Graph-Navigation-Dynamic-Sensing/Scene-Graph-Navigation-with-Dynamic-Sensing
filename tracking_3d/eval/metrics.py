"""Identity metrics on a sequence with ground-truth object ids and change events.

Inputs: per detection its ground-truth id, its frame (index into the processed frames) and the id the tracker gave it;
the processed frames' source frame numbers; the tracker's memory (nodes, events); the change events.

  idf1            identity F1: detections assigned to the track one-to-one matched to their object (Hungarian)
  id_switches     times an object's id changes between its consecutive detections
  n_tracks        ids used (n_objects: ground-truth objects; more tracks than objects = duplicates)
  moved_kept      objects moved or carried: share of their detections after the move that keep the id they had
                  before it (the right memory node was revived)
  removed_dormant objects taken away: share whose node is dormant at the end
  false_dormant   dormancy events of nodes whose object never moved nor was removed
Decisions (decisions()), for every detection in frame order:
  new_object_acc  first detection of an object -> a new node (not taken for an object already in memory)
  new_node_acc    every new node -> its object had no node yet (not a split)
  revival_acc     a dormant node matched again -> by its own object
  return_acc      first detection of an object after >= RETURN_GAP frames unseen -> the node that held it before
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

RETURN_GAP = 20


def idf1(gt: np.ndarray, pred: np.ndarray) -> float:
    g, gi = np.unique(gt, return_inverse=True)
    p, pi = np.unique(pred, return_inverse=True)
    C = np.zeros((len(g), len(p)))
    np.add.at(C, (gi, pi), 1)
    r, c = linear_sum_assignment(-C)
    return float(C[r, c].sum() / len(gt))


def evaluate(gt: np.ndarray, det_frame: np.ndarray, frame_numbers: np.ndarray, pred: np.ndarray,
             nodes=(), mem_events=(), events=()) -> dict:
    """nodes: objects with .gt, .state, .tid (the tracker's final memory); mem_events: (frame, tid, kind)."""
    order = np.argsort(det_frame, kind="stable")
    sw, last = 0, {}
    for r in order:
        o = gt[r]
        if o in last and last[o] != pred[r]:
            sw += 1
        last[o] = pred[r]
    frame_of = frame_numbers[det_frame]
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
        before, after = pred[(gt == o) & (frame_of < fe)], pred[(gt == o) & (frame_of >= fe)]
        if len(before) and len(after):
            kept.append(float((after == Counter(before).most_common(1)[0][0]).mean()))
    by_gt = defaultdict(list)
    for n in nodes:
        by_gt[n.gt].append(n)
    present = set(gt.tolist())
    rem = [any(n.state == 2 for n in by_gt.get(o, [])) for o in removed if o in present]
    gt_of = {n.tid: n.gt for n in nodes}
    false_dorm = sum(1 for _, tid, ev in mem_events if ev == "dormant" and gt_of.get(tid, -1) not in changed)
    return {"idf1": idf1(gt, pred), "id_switches": sw, "n_det": int(len(gt)), "n_objects": int(len(np.unique(gt))),
            "n_tracks": int(len(np.unique(pred))),
            "moved_kept": float(np.mean(kept)) if kept else None, "n_moved_seen": len(kept),
            "removed_dormant": float(np.mean(rem)) if rem else None, "n_removed_seen": len(rem),
            "false_dormant": int(false_dorm)}


def decisions(gt: np.ndarray, det_frame: np.ndarray, pred: np.ndarray, mem_events) -> dict:
    ev = defaultdict(list)
    for fi, tid, kind in mem_events:
        ev[fi].append((tid, kind))
    rows = defaultdict(list)
    for r in np.argsort(det_frame, kind="stable"):
        rows[int(det_frame[r])].append(r)
    votes = defaultdict(Counter)          # tid -> object counts so far
    owner, last, dormant = {}, {}, set()  # object -> its node so far; object -> last frame seen; dormant tids
    C = Counter()
    for fi in range(int(det_frame.max()) + 1 if len(det_frame) else 0):
        revived = {t for t, k in ev[fi] if k == "revived"}
        for r in rows[fi]:
            o, t = int(gt[r]), int(pred[r])
            born = t not in votes
            maj = votes[t].most_common(1)[0][0] if not born else None
            if o not in owner:
                C["new_object"] += 1; C["new_object_ok"] += born
            if born:
                C["new_node"] += 1; C["new_node_ok"] += o not in owner
            if t in revived:
                C["revival"] += 1; C["revival_ok"] += maj == o
            if o in last and fi - last[o] >= RETURN_GAP:
                C["return"] += 1; C["return_ok"] += owner.get(o) == t
            votes[t][o] += 1
            last[o] = fi
            if o not in owner or votes[t][o] > votes[owner[o]][o]:
                owner[o] = t
        for t, k in ev[fi]:
            if k == "dormant":
                dormant.add(t)
            elif k == "revived":
                dormant.discard(t)
    return {k + "_acc": (round(C[k + "_ok"] / C[k], 3) if C[k] else None)
            for k in ["new_object", "new_node", "revival", "return"]}
