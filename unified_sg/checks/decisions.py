"""How well a tracker run handles the decisions that matter for memory: new objects, revivals, returns after a gap.

For every detection, in frame order, with the identity the run gave it:
  new object       first detection of a ground-truth object. Right: a new node. Wrong: it joined an existing node
                   (the object was taken for one already in memory).
  new node         every node the run created. Right: its object had no node yet. Wrong: a split (the object
                   already had a node).
  revival          a dormant node matched again. Right: the node's object (majority so far) is the detection's.
  missed revival   the object's node was dormant, and the detection went to another node or a new one.
  return           first detection of an object after >= GAP cache frames unseen. Right: the node that held it before.

python -m unified_sg.checks.decisions [--head path.pt] episode ...
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

GAP = 20


def decisions(ep, pred, mem) -> dict:
    ev = defaultdict(list)
    for fi, tid, kind in mem.events:
        ev[fi].append((tid, kind))
    votes = defaultdict(Counter)          # tid -> object counts so far
    owner = {}                            # object -> its node so far (the node holding most of its detections)
    last = {}                             # object -> last cache frame seen
    dormant = set()
    C = Counter()
    for fi in range(len(ep.frames)):
        revived = {t for t, k in ev[fi] if k == "revived"}
        for r in ep.rows[fi]:
            o, t = int(ep.obj[r]), int(pred[r])
            born = t not in votes
            maj = votes[t].most_common(1)[0][0] if not born else None
            if o not in owner:
                C["new_object"] += 1; C["new_object_ok"] += born
            if born:
                C["new_node"] += 1; C["new_node_ok"] += o not in owner
            if t in revived:
                C["revival"] += 1; C["revival_ok"] += maj == o
            elif o in owner and owner[o] in dormant and owner[o] != t:
                C["missed_revival"] += 1
            if o in last and fi - last[o] >= GAP:
                C["return"] += 1; C["return_ok"] += owner.get(o) == t
            votes[t][o] += 1
            last[o] = fi
            if o not in owner or votes[t][o] > votes[owner[o]][o]:
                owner[o] = t
        for t, k in ev[fi]:               # dormancy is decided after the frame's assignments
            if k == "dormant":
                dormant.add(t)
            elif k == "revived":
                dormant.discard(t)
    out = dict(C)
    for k in ["new_object", "new_node", "revival", "return"]:
        out[k + "_acc"] = round(C[k + "_ok"] / C[k], 3) if C[k] else None
    return out


def load_head(path):
    import torch
    from unified_sg.cues import CUE_NAMES
    from unified_sg.heads.track import TrackHead
    ck = torch.load(path, map_location="cuda", weights_only=False)
    head = TrackHead(tok_dim=ck["tok_dim"], n_cue=len(CUE_NAMES), mode=ck["mode"],
                     edge_update=ck.get("edge_update", False)).cuda()
    head.load_state_dict(ck["state"]); head.eval()
    return head


def job(arg):
    from unified_sg.tracker import EpisodeCache, run
    from unified_sg.train_track import cache_path
    name, mode, head_path = arg
    ep = EpisodeCache(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))
    head = None
    if mode == "head":
        pred, mem, _ = run(ep, "head", load_head(head_path), gate=1.0)
    else:
        pred, mem, _ = run(ep, "rule", rule_version=1, rule_thr=0.3)
    return name, mode, decisions(ep, pred, mem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--head", default="outputs/unified_sg/m2/track_head_dinov3-vits16plus_672_mixed_pair_v32.pt")
    ap.add_argument("--out", default="outputs/unified_sg/m2/decisions.json")
    a = ap.parse_args()
    jobs = [(e, m, a.head) for e in a.episodes for m in ("rule", "head")]
    import multiprocessing as mp
    with ProcessPoolExecutor(len(jobs), mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(job, jobs))
    out = {}
    for name, mode, d in res:
        out.setdefault(name, {})[mode] = d
        print(name[:60].ljust(60), mode.ljust(5), json.dumps(d), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
