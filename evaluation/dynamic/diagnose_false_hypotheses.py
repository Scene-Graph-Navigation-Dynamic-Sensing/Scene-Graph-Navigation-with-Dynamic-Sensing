#!/usr/bin/env python3
"""What a false change hypothesis (vanished / appeared near no change) sits on: its evidence, the ground-truth
objects whose box holds its centre in the memory and the new state, whether they moved between the two without an
event, and the nearest change. Usage: python evaluation/dynamic/diagnose_false_hypotheses.py [TAG] (server paths;
TAG default covishyp_v5)."""
import json, sys, numpy as np
from pathlib import Path
R = Path.home()/"SceneGraphNav/worktrees/unrec"
sys.path.insert(0, str(R)); sys.path.insert(0, str(R/"evaluation/dynamic"))
import score_infinigen_update as S
W = Path("/mnt/ravindu/rvk_HDD/Ravindu/infinigen_benchmark_main3647"); D = Path("/mnt/ravindu/rvk_HDD/Ravindu/dynamic_scenes")
TAG = sys.argv[1] if len(sys.argv) > 1 else "covishyp_v5"


def inside(g, p, pad=0.05):
    c, e, yaw = np.asarray(g["obb"]["center"]), np.asarray(g["obb"]["extent"])/2 + pad, g["obb"]["yaw"]
    d = p - c; cs, sn = np.cos(-yaw), np.sin(-yaw)
    return abs(cs*d[0]-sn*d[1]) <= e[0] and abs(sn*d[0]+cs*d[1]) <= e[1] and abs(d[2]) <= e[2]


for f in sorted(W.glob(f"*_{TAG}.json")):
    r = json.loads(f.read_text())
    if not isinstance(r, dict) or not r["false"]:
        continue
    ep = D/r["episode"]
    hyp = {h["id"]: h for h in json.loads((R/"outputs/scene_graphs"/f"{r['updated']}_hypotheses.json").read_text())["hypotheses"]}
    tl = json.loads((ep/"scene_graphs"/"timeline.json").read_text())
    src = W/"raw"/f"{r['episode']}_memory"
    ms = max(json.loads((src/"source.json").read_text())["states"]); ns = tl["states"][-1]["state"]
    gm, _ = S.load_state(ep, ms); gn, _ = S.load_state(ep, ns)
    moved = {g for g in gm if g in gn and np.linalg.norm(np.asarray(gm[g]["obb"]["center"]) - np.asarray(gn[g]["obb"]["center"])) > 0.01}
    print(f"\n== {r['episode']}  (objects that moved > 1 cm between states: {len(moved)})")
    for x in r["false"]:
        h = hyp[x["id"]]; p = np.asarray(x["centroid"])
        ev = {k: h.get(k) for k in ("P", "voxels", "through_frames", "through_share", "coverage", "frames_with_evidence",
                                    "seen_free_share", "support") if h.get(k) is not None}
        inm = sorted({f"{gm[g]['class']}_{g}{'*' if g in moved else ''}" for g in gm if inside(gm[g], p)})
        inn = sorted({f"{gn[g]['class']}_{g}{'*' if g in moved else ''}" for g in gn if inside(gn[g], p)})
        print(f"  {x['id']:20s} {x['kind']:8s} c={x['centroid']} size={x['size_m']} {ev}")
        print(f"      mem boxes: {inm}\n      new boxes: {inn}")
