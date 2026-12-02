# In-session change detection (case 1)

Objects that move **while the map is being built**. The robot sees an object, turns away, the object is moved,
the robot looks back. Without this, fusion keeps the object at its old place forever (nothing removes a committed
object) and adds a second copy where it now is: the graph has a ghost and a duplicate.

There are two update cases, and they need different things:

| | Case 1: same session (this folder) | Case 2: another day (`../covis_gate`) |
|---|---|---|
| World coordinates | shared: one DROID-SLAM trajectory | different: the new video must be relocalised (§5, Sim3) |
| Time between looks | seconds to minutes | days |
| Map | still growing; objects committed one track at a time | finished; loaded from `<memory>.pkl` |
| When it runs | inside the fusion loop, every fused frame | after the new video, or live on its keyframes |
| Output | the session's graph, already corrected; `<scene>_session_changes.json`; `<scene>_dynamism.json` | the updated graph; `<scene>_dynamism.json` |

Case 1 uses the same theory as case 2 (`covis-change-detection-theory.pdf`), minus the parts a shared frame makes
unnecessary, and its `<scene>_dynamism.json` is what case 2 reads next time. A move seen during the build therefore
raises that object's move rate for tomorrow's prior.

```bash
python scripts/run_static_scene_graph.py --config configs/pipeline_lap_videos.yaml \
    --dataset_dir data/processed/<run> --scene_name <run>_sc --session_changes
# next day, the usual covis update reads <run>_sc_dynamism.json:
python dynamic_updates/covis_gate/run_covis_update.py --config configs/pipeline_lap_videos.yaml \
    --memory <run>_sc --dataset_dir data/processed/<next_day_run> --scene_name <next_day_run>_covis --delta_t_days 1
```

It needs the streamed, track-level fusion (`object_fusion.match_level: track`, `streaming: true`, the defaults).

## The method, against the PDF

| PDF | Case 2 (covis_gate) | Case 1 (here) | Why |
|---|---|---|---|
| §5 relocalisation | LightGlue anchors → RANSAC Sim3 (+ ICP) | **none**: each frame's own DROID-SLAM pose, scale 1 | one trajectory, one world frame |
| §3 prior | S(Δt) once per visit, Δt in days | **prediction step of a recursive filter**: before each look, P ← P · S(t − t_conf) / S(t_prev − t_conf), with t_conf the last time the object was confirmed present | the gap between looks is seconds to minutes; a cup left for an hour is easier to call gone than a table, with the same rate table (`dynamism.RATE_TABLE`) |
| §4 belief | re-solved over all frames of the video | **running log-odds**, clipped at ±l_max | the object set grows while the map is built |
| §4 frame discount (Kish, `rho_f`) | across all frames that saw the object | **restarts at every new look** (`visit_gap_frames`) and **whenever the evidence flips sign** | an object taken away while the robot watches must not be discounted as a repeat of the frames that showed it there |
| §6 evidence | signed residual + colour, per memory voxel | the same test on the **committed** objects' voxels and their local background; voxel colours are running means of the frames seen so far | causal: only what the robot has seen up to now |
| §6 exposure gain | ratio of per-channel medians over all hits | **median of per-voxel ratios** | see below: the covis estimator breaks when a changed object makes up much of a frame's hits |
| §7 gate | noisy-OR over graph edges, next-to, local background | noisy-OR over **next-to** (from voxel gaps) and **local background**; anchors (rate < `anchor_rate`, or an unnamed object ≥ 1 m) get ρ = 1 | the support tree does not exist until the graph is built |
| §8.1 decision | Chow + coverage | Chow + coverage, **acted on after `commit_frames` evidence frames in a row** | as the live covis engine |
| §8.2 association | Hungarian, s = 0.3 shape + 0.7 cos ≥ δ | the same score, **across time**: an absent object waits in a pool; a candidate must be **first seen after the absent object was last confirmed** | a mug seen at B while it was still confirmed at A is a second mug, not the same one moved |
| §8.3 graph | only changed nodes rebuilt | fusion's own object list is corrected; the graph is built from it as usual | the graph is being built anyway |
| §9 rates | learned per visit | exported once at the end: `moved` with Δt = first seen → move, `stayed` for the rest of the session | case 2 continues from these |
| (added) carving, **off by default** | – | voxels of a *present* object that are depth-through in ≥ 4 looks in a row (a hit resets the run) leave it | a small push that fusion merged into the old object (containment ≥ 0.3) would otherwise leave a smear. Not safe on monocular depth yet: see "Checked on real data" |

What happens to the map:

- **moved**: the old object's dict takes the new object's voxels and detections (DoVSG `merge_obj_to_obj` onto an
  emptied voxel set) and replaces it in `fusion.objects`. The node keeps the old identity and names. Its history
  records `from` and `to`.
- **reappeared**: as moved, but less than `move_min_distance_m` from where it was (taken away, put back).
- **removed**: absent and never explained by the end of the session. It is left out of the graph and archived in
  the dynamism file.
- **stale voxels**: voxels a moved or removed object (or carving) left behind are deleted from the saved voxel map
  (`indexes_colors_mapping_dict`, which navigation reads), unless a later frame observed something there.

### The exposure-gain fix

covis computes the frame's exposure gain as `median(new colour) / median(stored colour)` per channel, over all depth
hits. On the test scene, the box that had moved still had 138 voxels touching the floor it had stood on, so they
passed the depth test. The hits were then 648 stored red against 510 observed red. The stored median came out red,
the observed median grey, and the gain (0.56, 2, 2) turned every floor voxel into a colour "through". With the
background gone, the gate shut (ρ = 0) and the move was never detected. The median of per-voxel ratios is ~1 for
unchanged voxels and ignores the changed ones. covis_gate's own code is **not** changed here. Its results so far
are on scenes where changes are a small share of each frame, but the same weakness applies to it.

## Files

| File | Role |
|---|---|
| `monitor.py` | `SessionChangeMonitor`: `start(fusion, view_dataset)`, `on_frame(i, pixel_indexes, pixel_mask)`, `finish(i)`, `stale_free_voxels()`, `summary()`, `export_dynamism()`; `DatasetFrames` (rgb, depth from `point/`, mask, pose) |
| `test_in_session.py` | ray-cast scene: moved (both orders), removed, a different object is not a move, static revisit with the gate active, occlusion, no gate support, carving off by default, small push (carving on), dynamism export |

| `test_integration.py` | the same scene through the **real** DoVSG `InstanceFusion` (track commits, re-match, denoising, merge) and `StreamingFusion`'s own fusion loop with the monitor hooked in; a control run without the monitor shows the ghost + duplicate. Needs the DoVSG fork (`SGG_ROOT`), skipped otherwise |

Hooks elsewhere: `object_fusion/streaming.py` (`session_monitor=`, called after every `fusion.add_frame`) and
`scripts/run_static_scene_graph.py` (`--session_changes`, outputs).

```bash
python -m pytest dynamic_updates/in_session/test_in_session.py -q
SGG_ROOT=external/Scene-Graph-Generation python -m pytest dynamic_updates/in_session/test_integration.py -q
```

Real fusion, box moved while the camera looked away (`test_integration.py`):

| | fusion alone | with the monitor |
|---|---|---|
| second track (cosine 0.999, containment 0) | a new object: **ghost at the old place + duplicate** | old box absent at frame 36 (6 frames after looking back), **moved** when the second track commits: one object, both tracks |
| box removed | ghost stays | absent → removed |
| box stayed | second track merges in | no events |

## Outputs

- `outputs/scene_graphs/<scene>.pkl/.json`: the corrected graph, in the usual format.
- `outputs/scene_graphs/<scene>_session_changes.json`: every event (frame, time, object, centroid, P, ρ, coverage,
  match scores), every object's final status, rate, history and belief, and `node_ids` (monitor object → final node).
- `outputs/scene_graphs/<scene>_dynamism.json`: move rates in covis_gate's format, for case 2.

## Settings

Config section `session_changes:` (keys as in `DEFAULT_CFG` in `monitor.py`; unknown keys are an error), or
`--session_changes` on the command line. Covis defaults are kept for the residual, belief, gate and decision.
The ones specific to this case:

| Key | Default | Meaning |
|---|---|---|
| `source_fps`, `frame_dt_s` | 0, 0.1 | frame times: `capture.json` frame numbers / `source_fps`, or i × `frame_dt_s` |
| `session_time_days` | 0 | when this session is on the dynamism clock (`--session_time_days`) |
| `evidence_frame_stride` | 2 | every Nth fused frame gives evidence |
| `min_informative` | 30 | hit + through voxels for a frame to count as a look at the object |
| `visit_gap_frames` | 10 | unseen this long: the next look is a new visit |
| `confirm_hit_share` | 0.6 | a look with this share of hits confirms the object |
| `anchor_extent_m` | 1.0 | an unnamed object this large is treated as furniture |
| `commit_frames` | 3 | evidence frames in a row before a label is acted on |
| `move_min_distance_m` | 0.10 | below: reappeared; above: moved |
| `carve`, `carve_min_votes`, `carve_max_share` | off, 4, 0.5 | carving: consecutive depth-throughs needed; never more than this share of an object |

## Checked on real data: a removal inside one session

One session made of two real captures in one world frame: `lap_in_1` (laptop on the desk), a short look away,
then `lap_remove_2` (laptop taken away, an iron put down). The second capture is registered into `lap_in_1`'s world
with covis_gate's poses (`final_poses.npy`, depth × 1.0552, 17 mm median error), which is harsher than one SLAM
trajectory would be. Real DA3 depth, real fused objects; 221 frames (every 2nd).

| | result |
|---|---|
| laptop computer_0 | **absent 6 frames (0.6 s) after the view returned**, P 0.0003, ρ 0.99, coverage 0.62; **removed** at the end |
| iron (new) | added; **not** taken for the laptop moved: cosine 0.56, shape 0.73, score 0.61 < 0.75 |
| the other 10 objects | present throughout; lowest P 0.86 (light switch), all others 0.9997 |
| cost | 24 ms per judged frame |

## Checked on real data: false alarms

`lap_in_1` (nothing moves in it) was replayed against its own 11 fused objects. Every 2nd frame was used, 117 in all,
with the recorded DA3 depth and DROID-SLAM poses. Each object entered the monitor when its first track would have
been committed (first detection + 10 frames), so it was judged on as many later frames as possible.

| | result |
|---|---|
| events (defaults) | **none**: no object absent, moved or removed |
| lowest belief | P = 0.9948 (the small cup, which had the highest through-coverage, 0.71; its hits kept it present) |
| gate | median ρ 0.73–1.0 per object: the background around every object vouched for the views |
| cost | 21 ms per judged frame, numpy on one CPU core, ~113k object voxels |
| carving (`carve=true`) | **wrong on this depth**: 17 % of the table, 34 % of the small cup, 3 % of a laptop, all present and unmoved. With colour throughs counted as well (the first version), it took ~50 % of every object |

Why carving fails here: monocular surfaces are layers several cm thick, so from another viewpoint the front of the
layer is seen through. covis_gate handles the same effect with its reliability mask (judge only voxels the memory's
own frames confirm). Carving needs an equivalent before it can be turned on, or metric depth (ZED).

## Not covered yet

- **No real video with an in-session *move* yet.** A real removal (and a real addition that must not count as a
  move) is checked above; a real move is checked only on the ray-cast scene. Record one "look, turn, move, look
  back" walk-through to close this.
- **Detection happens after capture, not during it.** The pipeline records the whole video, then runs depth, then
  DROID-SLAM over the whole trajectory, and only then fusion, where the monitor runs. The monitor is causal (it
  only uses frames up to the current one), so it would work on a live stream, but the pipeline needs online poses
  first (online DROID-SLAM or the ZED's tracking).
- **A move is linked when the new track is committed**: `track_end_frames` (10) after the object leaves view,
  or the end of the video. The ghost leaves the map earlier, as soon as the old place is seen empty.
- **Names during the build.** Fusion names tracks in one batch (`flush_track_names`) when the live graph is built or
  at the end, so without `live_scene_graph` the rates during the session come from size (furniture-like or not)
  and `rate_default`. The exported dynamism file uses the final names.
- **Small pushes.** A push small enough that fusion merges the new view into the old object (containment ≥ 0.3)
  leaves the old part in the object while carving is off. Even with carving, the row of voxels touching the
  surface the object stood on stays: within the depth tolerance it *is* that surface.
- **An object carried while the robot watches.** Its track follows it, and fusion smears it along the path.
- **Free space.** An object that appears in space the robot had seen empty is added as a new object (correct), but
  it is not labelled "appeared": that needs ray-casting free space, which the voxel map does not keep.
- **Speed.** numpy on the fusion thread: 21 ms per judged frame on `lap_in_1`. That scales with object voxels;
  `covis_gate/online/gpu_evidence.py` is the GPU version of the same arithmetic, if it becomes the bottleneck.
- **Not yet run as `run_static_scene_graph.py --session_changes` on the GPU server.** Real fusion and the
  streaming loop are tested (`test_integration.py`), and the monitor on real frames, but not with the real
  detector, tracker and NOVIC in one run.
