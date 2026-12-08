"""Images of new-node events on a video: the new detection's mask (red) and the masks of the frame's other detections
(colour by track), with the track ids, for the births whose points lie on a node matched by another detection."""
import sys

import cv2
import numpy as np

import unified_sg.tracker as T
from unified_sg.data.sources import open_episode
from unified_sg.tracker import CI, PRESENCE, EpisodeCache, run
from unified_sg.train_track import cache_path

name, out = sys.argv[1], sys.argv[2]
ep = EpisodeCache(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))
epv = open_episode(name)
real, frames = T.pair_cues, {}


def spy(dets, nodes, fi, *a):
    E, nv = real(dets, nodes, fi, *a)
    frames[fi] = (E, [n.tid for n in nodes])
    return E, nv


T.pair_cues = spy
pred, mem, _ = run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=PRESENCE)
born = {}
for r in range(len(pred)):
    born.setdefault(int(pred[r]), r)
m = epv._load_masks()
tiles = []
for t, r in sorted(born.items(), key=lambda x: x[1]):
    fi = int(ep.det_frame[r])
    if fi not in frames or not frames[fi][1]:
        continue
    E, tids = frames[fi]
    rows = list(ep.rows[fi]); i = rows.index(r)
    fit = np.expm1(E[i, :, CI["shape_fit"]]); j = int(np.argmin(fit))
    img = cv2.cvtColor(epv.rgb(int(ep.frames[fi])), cv2.COLOR_RGB2BGR)
    over = img.copy()
    for q in rows:
        mk = np.unpackbits(m["bits"][int(ep.obj[q])])[: epv.H * epv.W].reshape(epv.H, epv.W).astype(bool)
        col = (0, 0, 255) if q == r else ((0, 255, 0) if int(pred[q]) == tids[j] else (255, 160, 0))
        over[mk] = col
        ys, xs = np.nonzero(mk)
        cv2.putText(over, f"{int(pred[q])} {ep.cls[q][:12]}", (int(xs.mean()) - 30, int(ys.mean())), 0, 0.45, (255, 255, 255), 1)
    img = cv2.addWeighted(over, 0.5, img, 0.5, 0)
    cv2.putText(img, f"f{fi} NEW {t} (red) {ep.cls[r]} | nearest node {tids[j]} (green) fit {fit[j]:.2f} cos {E[i, j, CI['cos_max']]:.2f}",
                (5, 18), 0, 0.5, (255, 255, 255), 1)
    tiles.append(cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2)))
tiles = tiles[int(sys.argv[3]) if len(sys.argv) > 3 else 0:][:24]
while len(tiles) % 4:
    tiles.append(np.zeros_like(tiles[0]))
grid = np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)])
cv2.imwrite(out, grid)
print("wrote", out, len(born), "births")
