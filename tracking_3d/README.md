# tracking_3d — persistent 3D object identities

Gives every object mask of a posed RGB-D sequence an identity that persists across the whole sequence: when the
object leaves the view and comes back, is occluded, or is **moved, carried or removed** while the camera walks
through. One module does what the repository's `perception/detection` (BoT-SORT), `object_fusion/` (DoVSG instance
fusion) and `dynamic_updates/in_session/` (change monitor) do separately.

Input per frame: RGB, metric depth, camera-to-world pose, intrinsics, and object masks (ground truth, or from a
segmenter). Output: an id per mask, the object memory (shape, appearance, state) and its events
(`confirmed`, `dormant`, `revived`, `merged`, `deleted`).

## Method

**Per detection** (`features/`, `geometry/lifting.py`)
- DINOv3 ViT-S+/16 object token: `unit(concat(unit(grid 4x4 RoIAlign), unit(mask-weighted mean)))`, image at 672.
- SigLIP so400m embedding of the box crop (+15 % context).
- 3D: depth back-projected inside the mask, largest cluster, centroid, extent, 256 farthest-point samples.

**Object memory** (`memory.py`), one node per object
- shape: adaptive voxel grid (at most 512 cells, cells >= 1 cm) of view-cleaned points; centroid and extent (EMA;
  extent only grows); a bank of the last 8 DINOv3 tokens and SigLIP embeddings.
- life cycle: *tentative* -> *confirmed* after 2 hits; existence `r` rises with hits (+0.35), falls with misses
  (x0.6); an unmatched confirmed node that should be visible goes *dormant*, a tentative one is deleted.

**Association per frame** (`association/`)
1. Cues for every (detection, node) pair: projected-shape-in-mask overlap, hull IoU, 3D distance, shape fit
   (mean distance of the detection's points to the node's shape / its spacing), appearance
   `A = 0.5 cos_DINO + 0.5 cos_SigLIP` (best over the banks), visibility of the node (depth-tested projection).
2. Score per pair, two forms:
   - *here*: the node is where it was — overlap, distance and fit gates (1 m, fit 1) with appearance;
   - *relocated* (dormant nodes): `0.45 A + 0.3 exp(-fit_aligned) + 0.25 exp(-size_diff)` with `A >= 0.8`,
     aligned fit <= 1, size diff <= 1 (fit after the best yaw + translation alignment).
3. One Hungarian problem over `-log score`, with a private "new object" column per detection at `-log 0.3`.
4. Relocation pass: detections left new vs confirmed or dormant nodes whose old place is empty (A >= 0.72,
   aligned fit <= 1.5, size diff <= 1.5, each detection's 8 best-looking candidates, Hungarian).
5. Presence check: a node that should be visible but was not matched keeps its existence if the image region where
   it should be still looks like it (pooled DINOv3 feature cosine >= 0.5, >= 50 % of its points on the depth surface).

**Merging** (`merging.py`, end of each frame)
- *moved objects*: an object moved out of view returns as a new track; when its old node goes dormant (or every
  10 frames) the pair is scored like a relocation (A >= 0.6, aligned fit <= 1, size <= 1) and merged if it beats
  each side's second choice by 0.03. Pairs seen together in one frame are never merged.
- *splits*: two active nodes close relative to their size (<= max(0.5 m, 0.5 x size)), alike (A >= 0.8, size diff
  <= 1.5), with overlapping shapes both ways (fit <= 1.5), never seen with separate masks in one frame, are merged.

Merged ids are rewritten at the end, so each object keeps the id it first got. All thresholds are in `config.py`.

## Results

8 sequences: 2 dynamic Infinigen houses, 2 dynamic living rooms (objects moved, carried, removed), 2 Replica rooms
(static), 2 3RScan reference + rescan pairs (real, objects moved between captures). Ground-truth masks, every 3rd
frame (Infinigen) / 10th (Replica, 3RScan). Same detections, frames, depth and poses for every method.

| method | mean IDF1 | id switches | moved objects kept |
|---|---|---|---|
| **tracking_3d** | **0.960** | **142** | **0.49** |
| repository: BoT-SORT -> instance fusion -> change monitor | 0.773 | 2270 | 0.27 |
| same, BoT-SORT settings for sparse frames | 0.721 | 2521 | 0.24 |
| BoT-SORT ids alone | 0.332 | 6364 | – |

The tracker run from the detection caches gives exactly the ids the evaluated configuration gave
(`tests/test_reproduction.py`; all 8 sequences, 24,048 detections). The full live pipeline (features extracted on the
fly) on `living_room_s0_ep005`: IDF1 0.975, 5 switches (cached: 0.990, 2). Tokens, SigLIP and feature maps are the same;
the caches were built with an earlier version of the 3D lifting, whose centroids differ by 1-2 cm.

On only the detections the repository's fusion keeps (6 sequences): tracking_3d 0.945 / 72 switches, repository
0.813 / 232. *moved objects kept*: share of a moved object's detections after the move that keep its earlier id.

## Running

From the repository root (`relateanything` env, plus `PYTHONPATH=<extra libs>:.`):

```bash
# full pipeline: sequence -> masks -> features -> tracking -> outputs/…/{tracks.npz, memory_events.json, summary.json}
python -m tracking_3d.tracker --source living_room_s0_ep005 --stride 3 --out outputs/tracking_3d/run
python -m tracking_3d.tracker --source replica:office_4 --stride 10 --detector panoptic --out ...   # repo's Mask2Former
python -m tracking_3d.tracker --source video:<dir>@yoloe_sam2 --out ...                           # a phone video
#   --save_cache <file.npz> keeps the extracted detections for replay

# tracking only, from a detection cache
python -m tracking_3d.tracker --cache outputs/unified_sg/cache/<seq>_dinov3-vits16plus_672_s3.npz --out ...

# benchmark (8 sequences, cached), and the comparison with the repository's tracking
python -m tracking_3d.eval.benchmark --save_ids outputs/tracking_3d/ids --out outputs/tracking_3d/benchmark.json
python -m tracking_3d.eval.main_baseline <seqs> --out outputs/tracking_3d/main/def__<seq>.json   # scene_graph env
python -m tracking_3d.eval.compare_main <seqs>

# tests
python -m tracking_3d.tests.test_units
python -m tracking_3d.tests.test_reproduction      # same ids as the evaluated configuration (needs caches, GPU)
```

As a library:

```python
from tracking_3d import Tracker, TrackerConfig
trk = Tracker(TrackerConfig(device="cuda"))
for frame, detections in stream:            # tracking_3d.structures.Frame / Detection (features/extract.py makes them)
    ids = trk.step(frame, detections)
final = trk.final_ids(all_ids)              # after merges
```

Data locations are set with `TRACKING_3D_DYNAMIC_ROOT`, `TRACKING_3D_REPLICA_ROOT`, `TRACKING_3D_RSCAN_ROOT`,
`TRACKING_3D_VIDEO_ROOT`, `TRACKING_3D_DET_ROOT`, `TRACKING_3D_CACHE`.

## Layout

```
tracking_3d/
  tracker.py           Tracker (per-frame loop), track_sequence, full-pipeline __main__
  config.py            every threshold, as dataclasses
  structures.py        Frame, Detection
  memory.py            object nodes, life cycle, merge bookkeeping
  merging.py           moved-object and split merges
  detection.py         mask sources: sequence masks, repository's panoptic / YOLOE detectors
  association/         cues.py, scoring.py, relocation.py, presence.py
  geometry/            shape.py (fit, alignment), batched.py (GPU), voxels.py, lifting.py
  features/            dino.py, siglip.py, extract.py
  data/                sources.py (Infinigen, Replica, 3RScan, video), cache.py
  eval/                metrics.py, benchmark.py, main_baseline.py, compare_main.py
  tests/
```
