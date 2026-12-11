"""Contact sheet: one crop per track (its largest detection), labelled with id, label, frames seen and hit count,
grouped by label, so duplicate tracks of one physical object can be spotted by eye (no ground truth on a video)."""
import sys
from collections import Counter

import cv2
import numpy as np

from unified_sg.data.sources import open_episode
from unified_sg.tracker import PRESENCE, EpisodeCache, run
from unified_sg.train_track import cache_path

name, out = sys.argv[1], sys.argv[2]
import json
kw = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}          # tracker options, e.g. '{"same_place": true}' 
ep = EpisodeCache(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))
epv = open_episode(name)
pred, mem, _ = run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=PRESENCE, **kw)
m = epv._load_masks()
npx = ep.keys["n_px"]
tiles = []
for t in sorted(set(pred.tolist()), key=lambda t: (Counter(ep.cls[pred == t]).most_common(1)[0][0], t)):
    rows = np.nonzero(pred == t)[0]
    r = rows[np.argmax(npx[rows])]
    fi = int(ep.det_frame[r])
    img = epv.rgb(int(ep.frames[fi]))
    mk = np.unpackbits(m["bits"][int(ep.obj[r])])[: epv.H * epv.W].reshape(epv.H, epv.W).astype(bool)
    ys, xs = np.nonzero(mk)
    pad = 12
    y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + pad, epv.H), max(xs.min() - pad, 0), min(xs.max() + pad, epv.W)
    crop = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_RGB2BGR).copy()
    edge = cv2.morphologyEx(mk[y0:y1, x0:x1].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    crop[edge] = (0, 0, 255)
    h, w = crop.shape[:2]; s = 150 / max(h, w)
    crop = cv2.resize(crop, (max(1, int(w * s)), max(1, int(h * s))))
    tile = np.full((190, 160, 3), 255, np.uint8)
    tile[5:5 + crop.shape[0], 5:5 + crop.shape[1]] = crop
    lab = Counter(ep.cls[rows]).most_common(1)[0][0]
    f = ep.det_frame[rows]
    cv2.putText(tile, f"#{t} {lab[:14]}", (4, 170), 0, 0.42, (0, 0, 0), 1)
    cv2.putText(tile, f"f{f.min()}-{f.max()} n={len(rows)}", (4, 185), 0, 0.38, (80, 80, 80), 1)
    tiles.append(tile)
cols = 12
while len(tiles) % cols:
    tiles.append(np.full_like(tiles[0], 255))
cv2.imwrite(out, np.vstack([np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]))
print("tracks", len(set(pred.tolist())))
