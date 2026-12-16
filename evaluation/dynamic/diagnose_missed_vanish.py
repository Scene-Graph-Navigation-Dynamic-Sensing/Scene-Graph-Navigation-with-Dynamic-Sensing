#!/usr/bin/env python3
"""Why a changed object the memory graph does not hold was not caught as vanished: the memory voxels inside its
ground-truth box at the old place, who owns them, how many are reliable, and the median frames the new visit hit,
saw through or found occluded (covis raw.npz). Usage: python evaluation/dynamic/diagnose_missed_vanish.py [TAG]
(server paths below; TAG default covishyp_v4)."""
import json, sys, numpy as np
from pathlib import Path
R = Path.home()/"SceneGraphNav/worktrees/unrec"
sys.path.insert(0, str(R)); sys.path.insert(0, str(R/"evaluation/dynamic"))
from object_fusion._dovsg_import import ensure_dovsg_importable
ensure_dovsg_importable("/home/ravindu/SceneGraphNav/external/Scene-Graph-Generation")
import score_infinigen_update as S
from scene_graph.storage.serializer import load_scene_graph
from navigation.voxel_map import PersistedVoxelMap
W = Path("/mnt/ravindu/rvk_HDD/Ravindu/infinigen_benchmark_main3647"); D = Path("/mnt/ravindu/rvk_HDD/Ravindu/dynamic_scenes")
print("episode | object | change | size | mem voxels in box | named-owned | reliable | median hit / through / occl frames")
TAG = sys.argv[1] if len(sys.argv) > 1 else "covishyp_v4"
for f in sorted(W.glob(f"*_{TAG}.json")):
    r = json.loads(f.read_text())
    if not isinstance(r, dict):
        continue
    ep = D/r["episode"]; n = r["memory"].replace("_memory", "")
    raw = np.load(R/f"outputs/covis_gate/{n}_{TAG}/raw.npz")
    mem = load_scene_graph(R/f"outputs/scene_graphs/{r['memory']}.pkl"); vm = PersistedVoxelMap.from_dict(mem["voxel_map"])
    pts = vm.index_to_point(raw["voxel_index"]) + vm.resolution/2
    align = json.loads((R/"data/processed"/r["memory"]/"gravity_alignment.json").read_text())
    pts[:, 2] += -float(np.asarray(align["transform"])[2, 3])
    src = W/"raw"/f"{r['episode']}_memory"
    ms = max(json.loads((src/"source.json").read_text())["states"])
    gt, _ = S.load_state(ep, ms)
    names = raw["names"]
    for x in r["rows"]:
        if x["in_memory"] or x["change"] not in ("remove", "group remove", "move", "carry"): continue
        g = gt.get(x["gt"])
        if g is None: continue
        c, e, yaw = np.asarray(g["obb"]["center"]), np.asarray(g["obb"]["extent"])/2 + 0.02, g["obb"]["yaw"]
        d = pts - c; cs, sn = np.cos(-yaw), np.sin(-yaw)
        inb = (np.abs(cs*d[:,0]-sn*d[:,1]) <= e[0]) & (np.abs(sn*d[:,0]+cs*d[:,1]) <= e[1]) & (np.abs(d[:,2]) <= e[2])
        rows = np.where(inb)[0]
        own = raw["voxel_owner"][rows]; tot = raw["voxel_totals_hit_through_occluded"][rows]
        named = {}
        for o in own[own >= 0]: named[str(names[o])] = named.get(str(names[o]), 0) + 1
        med = np.median(tot, 0).tolist() if len(rows) else "-"
        print(f"{r['episode'][-5:]} | {x['class']}_{x['gt']} | {x['change']} | {x['size_m']} | {len(rows)} | {named or 0} | "
              f"{raw['voxel_reliable'][rows].mean().round(2) if len(rows) else '-'} | {med} | caught={x['caught']}")
