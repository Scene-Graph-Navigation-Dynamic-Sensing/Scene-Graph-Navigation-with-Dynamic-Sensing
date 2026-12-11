"""M2 diagnostics: the trained head on each episode with / without the 3D gate, and why it fails (wrong merges vs splits)."""
import json
import sys

import numpy as np
import torch

from unified_sg.cues import CUE_NAMES
from unified_sg.data.dynamic_scenes import DEFAULT_ROOT, Episode
from unified_sg.heads.track import TrackHead
from unified_sg.metrics_track import evaluate
from unified_sg.tracker import EpisodeCache, run

tag = sys.argv[1] if len(sys.argv) > 1 else "dinov3-vits16plus_672_s3"
ck = torch.load(f"outputs/unified_sg/m2/track_head_{tag}.pt")
head = TrackHead(tok_dim=ck["tok_dim"], n_cue=len(CUE_NAMES)).cuda()
head.load_state_dict(ck["state"]); head.eval()
for n in ["living_room_s0_ep004", "house_s7003_ep000"]:
    ep = EpisodeCache(f"outputs/unified_sg/cache/{n}_{tag}.npz")
    ev = Episode(f"{DEFAULT_ROOT}/{n}").events
    for g in [None, 1.0, 0.5]:
        pred, mem, _ = run(ep, "head", head, gate=g)
        r = evaluate(ep, pred, mem, ev)
        # merges: tracks holding detections of >1 object (by majority share)
        merged = sum(1 for t in np.unique(pred) if len(np.unique(ep.obj[pred == t])) > 1)
        print(n, "gate", g, json.dumps({k: r[k] for k in ["idf1", "id_switches", "n_tracks", "n_objects", "moved_kept",
                                                          "removed_dormant", "false_dormant"]}), "mixed tracks", merged,
              flush=True)
