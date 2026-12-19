# Scene-Graph-Navigation-with-Dynamic-Sensing

[![ros2](https://github.com/Scene-Graph-Navigation-Dynamic-Sensing/Scene-Graph-Navigation-with-Dynamic-Sensing/actions/workflows/ros2.yml/badge.svg)](https://github.com/Scene-Graph-Navigation-Dynamic-Sensing/Scene-Graph-Navigation-with-Dynamic-Sensing/actions/workflows/ros2.yml)

An open-vocabulary 3D scene graph that a legged robot builds, keeps up to date and navigates with.
An RGB-D walkthrough goes in. A 3D scene graph comes out: objects with names, embeddings, voxels and
spatial relations. On top of it:

- **task planning:** a language command picks the target object (Gemini, `task_planning/`);
- **navigation:** A\* or Nav2 walks a Unitree Go2 to it in Isaac Sim (`navigation/`, `ros2/`);
- **exploration:** frontier exploration maps an unknown room first (`navigation/exploration.py`);
- **dynamic updates:** the graph is checked and changed while the robot walks, when objects were
  moved, added or removed since it was mapped (`dynamic_updates/`).

See `docs/full_pipeline.md` and `docs/pipeline_design.md` for the architecture and rationale.

```mermaid
flowchart LR
    cam["RGB-D frames<br/>(phone, dataset or sim camera)"] --> build["Scene graph build<br/>run_static_scene_graph.py"]
    build --> sg[("Scene graph<br/>objects + relations + voxel map")]
    cmd["Language command<br/>'go to the gold vase'"] --> plan["Task planning<br/>Gemini + embedding search"]
    sg --> plan
    plan --> nav["Navigation<br/>A* or Nav2"]
    nav --> go2["Unitree Go2<br/>Isaac Sim"]
    go2 -- "camera while walking" --> upd["Dynamic update<br/>moved / added / removed"]
    upd --> sg
    explore["Frontier exploration<br/>unknown room"] --> cam
```

![The room_0 scene graph drawn on one of the robot's exploration frames: object names, and the "on", "inside" and "next to" relations](docs/images/scene_graph_room_0.jpg)

*The current room_0 graph (`explore_room_0_v2`, YOLOE front end, 47 objects) drawn on a frame the Go2 recorded
while exploring in Isaac Sim. "above" edges are left out to keep it readable. Names are the pipeline's own
output, mistakes included: the sofa with a blanket is named "bed". Made with `docs/images/make_scene_graph_overlay.py`.*

## Pipeline

```mermaid
flowchart TD
    F["Frames: RGB + depth + poses"] --> D["Depth Anything V3<br/>(or dataset depth)"]
    D --> P["Camera pose<br/>DROID-SLAM / ICP / dataset"]
    P --> V["1 cm voxel map"]
    V --> Y["YOLOE-26x prompt-free detection<br/>+ Mask2Former panoptic cleanup<br/>+ thing/stuff probe"]
    Y --> T["BoT-SORT tracks"]
    T --> E["YOLOE embedding per detection<br/>(same forward pass, no CLIP)"]
    E --> FU["Multi-view 3D fusion<br/>DoVSG-based, object_fusion/"]
    FU --> N["Naming: vote over YOLOE labels<br/>quality_vote"]
    N --> R["Spatial relations<br/>on / inside / belong + extra relations"]
    R --> S[("pickle + JSON + PDF<br/>scene_graph/storage")]
```

| Stage | Default (`configs/pipeline.yaml`) | Folder |
|---|---|---|
| Depth | Depth Anything V3 metric (`DA3METRIC-LARGE`), or the dataset's depth | `perception/depth_estimation` |
| Pose | DROID-SLAM, Open3D ICP fallback, or the dataset's poses | `perception/pose_estimation` |
| Detection | `yoloe_clean`: YOLOE-26x prompt-free masks, Mask2Former panoptic cleanup, stuff probe | `perception/detection` |
| Embedding | `yoloe`: the detector's own 512-d embedding (since 2026-12-09) | `semantic_decoding` |
| Naming | `yoloe`: confidence x view quality vote over each object's YOLOE labels | `object_fusion`, `semantic_decoding` |
| Fusion | DoVSG multi-view instance fusion, reused from Scene-Graph-Generation | `object_fusion` |
| Relations | DoVSG rules plus extra relations | `scene_graph`, `relations` |

**Detection, embedding and naming use YOLOE by default.** On Replica the YOLOE embedding separates
same and different objects better than CLIP (AUC 0.806 vs 0.771). It also saves about 0.8 s a frame
of CLIP crop embedding (`results/yoloe_embedding_calibration/report.md`). YOLOE naming gave 47-54% of
objects an acceptable name on room_0, against 36.4% for NOVIC. Other front ends:

| Front end | How |
|---|---|
| Mask2Former only (default before 2026-12-07, higher precision, lower recall) | `detection.backend: panoptic` |
| Mask2Former + YOLOE small objects | `detection.backend: panoptic` with `detection.panoptic.yoloe_union.enabled: true` |
| CLIP embeddings (NOVIC's DFN5B ViT-H-14) | `--override configs/replica_variants/clip_embedding.yaml` |
| NOVIC naming | `semantic_decoding.naming: novic` |

The Mask2Former comparison on the 8 Replica scenes is in `evaluation/reports/mask2former_frontend/`.

Every stage writes its own visualization to `outputs/visualizations/<stage>/`
so a run can be sanity-checked stage-by-stage, not just at the end.

## Robot: Go2 in Isaac Sim

`scripts/sim_go_to.sh "<command>" <scene>` runs task planning on a saved scene graph, then walks the
Unitree Go2 to the target in Isaac Sim (isaac-go2-ros2), inside the Replica scan the graph was built
from. `--nav2` uses Nav2 (`ros2/scene_graph_nav`) instead of A\*. `--search N` checks up to N places
when the object is not where the graph says. `--dynamic` updates the graph from the robot's camera
while it walks. See `docs/isaac_sim_replica.md`.

**A\* vs Nav2** (first comparison, 2026-12-07). In 24 trials in room_0, Nav2 reached 12 of 12 goals and A\* reached 4 of 12. With a
basket moved onto the path after mapping, A\* collided in all 6 runs. Nav2 sees the obstacle with the
depth camera and went around it. Details: `evaluation/nav2/README.md`.

![Goals reached by A* and Nav2, by situation](evaluation/nav2/plots/success.png)

![Paths of A* and Nav2 when a basket was moved onto the path after mapping](evaluation/nav2/plots/paths_basket.png)

**Exploration.** `scripts/sim_explore.py` maps an unknown room with frontier exploration
(`navigation/exploration.py`). It picks viewpoints on the frontier between known and unknown space, walks
there with Nav2 and records frames. `scripts/explore_to_dataset.py` turns the frames into a dataset for the
scene graph build. The same planner runs on the real Go2 in
[Go2-Jetson-Robot](https://github.com/Scene-Graph-Navigation-Dynamic-Sensing/Go2-Jetson-Robot).

![Frontier exploration of Replica room_0 in Isaac Sim, round 10: the map so far, the planned tour of viewpoints and the path to the next one](docs/images/explore_planner_sim_room_0.png)

*Round 10 of a room_0 exploration in Isaac Sim: 29.3 m² known free space, 12.5 m walked. Blue: obstacles seen up close, black: obstacles not yet seen up close, grey: unknown, orange: the cells the current plan targets, dashed: the tour of the next viewpoints.*

**Scene updates:** `scripts/update_scene_graph.py` takes a saved scene graph and a new video of the same
scene, finds added or removed objects, and changes only those nodes, following DoVSG's `update_scene()`.
See `docs/scene_update.md`. During a search, `dynamic_updates/covis_gate` checks the objects the camera
sees against the graph and marks them kept, moved, added or removed.

```mermaid
flowchart LR
    m[("Saved graph")] --> look["Robot looks at a place"]
    look --> match{"Object seen<br/>where the graph says?"}
    match -- yes --> keep["kept"]
    match -- "seen elsewhere" --> moved["moved"]
    match -- "not seen, place in view" --> rem["removed"]
    look --> new{"Seen object<br/>not in the graph?"} -- yes --> add["added"]
    keep & moved & rem & add --> wb[("Graph written back")]
```

## Setup

Everything the pipeline imports or loads lives inside this folder. The
external repos sit under `external/` and are reused via `sys.path` insertion
rather than copied into the package:

- `external/Scene-Graph-Generation` — DoVSG fork providing
  `ViewDataset`, `InstanceProcess`, `SceneGraphProcesser`, and the
  DROID-SLAM/CPU-ICP pose scripts (plus `DROID-SLAM/droid.pth`). Path is set
  in `configs/pipeline.yaml` under `external.scene_graph_generation_root`.
- `external/novic` — the NOVIC repo (code plus the two trained decoder
  checkpoints under `outputs/`; the pipeline uses
  `ovod_20240628_142131/ovod_chunk0433_20240630_235415.train`). Path is set
  under `semantic_decoding.novic_dir` / `semantic_decoding.novic_checkpoint`.
- `external/DovSG` — upstream DoVSG with its own `.venv`, used only by
  `dynamic_updates/dovsg_method/` (ACE relocalizer, LightGlue, dsacstar).
- `models/checkpoints/` — YOLOE-26 weights (`yoloe-26{s,m,l}-seg-pf.pt`,
  `yoloe-26s-seg.pt`), and the RAM++ / MobileCLIP2 weights used by
  `benchmarks/detect_track/`.

Hugging Face models (Depth Anything V3, the DFN5B CLIP embedder NOVIC uses)
still come from `~/.cache/huggingface`. Run with `HF_HUB_OFFLINE=1`: without
it the embedder's Hub check fails with a 401 and NOVIC silently falls back to
its stub decoder.

Install this pipeline's own dependencies (`pip install -r requirements.txt`)
into whichever environment already has the above two set up — the
`scene_graph` conda env has almost everything already; the one confirmed gap
is `unidecode` (needed by NOVIC's `infer.py`).

DROID-SLAM needs its compiled CUDA extensions (`droid_backends`, `lietorch`,
`pytorch_scatter`, under `Scene-Graph-Generation/{DROID-SLAM,lietorch}`) —
if those aren't built in your environment, set `pose.backend: cpu_icp` in
`configs/pipeline.yaml` to use the geometry-only Open3D colored-ICP fallback
instead (no CUDA required, but noisier).

## Running

See **`HOW_TO_RUN.md`** for the full step-by-step walkthrough (environment
activation, connecting your phone via DroidCam, troubleshooting). Short version:

```bash
conda activate scene_graph
pip install unidecode   # the one confirmed missing dependency
python scripts/run_static_scene_graph.py --config configs/pipeline.yaml
```

Output: `outputs/scene_graphs/<scene_name>.{pkl,json}` and per-stage
visualizations under `outputs/visualizations/`.

## Known limitation found during testing

`SceneGraphProcesser.build_scene_graph()` (reused unmodified from DoVSG) can
loop indefinitely if the fused instance set contains near-duplicate,
spatially-coincident objects that end up mutually "on" each other (A
supports B and B supports A) — confirmed while running
`tests/integration/test_static_pipeline_freiburg.py` in NOVIC's stub-decoder
mode, where near-random per-crop embeddings mean multiple views of the same
real object never merge into one instance during fusion. A real NOVIC
checkpoint should avoid this in practice (visually consistent embeddings
merge those crops before scene-graph building ever sees them), but if
`object_fusion` is under-merging on a noisy real capture (poor `sim_threshold`/
`vis_weight` tuning, heavy occlusion), the same hang could occur. This is
upstream DoVSG behavior, not something introduced here — worth watching for
if a real run seems to hang at the scene-graph stage; lowering `sim_threshold`
or raising `vis_weight` in `configs/pipeline.yaml` (more aggressive merging)
is the first thing to try.

## Project layout

| Folder | What |
|---|---|
| `perception/` | frame source, depth (Depth Anything V3), pose (DROID-SLAM / ICP), detection (YOLOE, Mask2Former) |
| `semantic_decoding/` | YOLOE and CLIP embedders, NOVIC naming, label canonicalization, optional vLLM tagger |
| `object_fusion/` | streaming multi-view instance fusion (DoVSG-based), post-processing |
| `scene_graph/` | relation builder, gravity alignment, save / load / render |
| `dynamic_updates/` | scene-graph change detection: `dovsg_method`, `projection_method`, `covis_gate`, `in_session`, `Dynamic_Attention` |
| `task_planning/` | natural-language command -> target object (Gemini + CLIP) |
| `navigation/` | occupancy grid from the voxel map, A* path planning, Nav2 map and goals, frontier exploration |
| `ros2/` | `scene_graph_nav` ROS 2 package: Nav2 launch for the Go2, goal bridge |
| `relations/` | learned relation head on frozen DINOv3, 3RScan evaluation |
| `tracking_3d/` | persistent 3D object identities across a sequence |
| `unified_sg/` | experiments: one encoder for tracking, relations and naming |
| `configs/` | `pipeline.yaml` (defaults), `replica_variants/` (experiment overrides), vocab, stuff probes |
| `scripts/` | entry points: run, evaluate, render, prepare datasets |
| `evaluation/`, `benchmarks/` | metrics, Replica / 3RScan evaluation, published comparisons and reports |
| `tests/` | `pytest tests/unit` |
| `docs/` | design notes, architecture diagrams, stage explainers |

Not in Git (see `.gitignore`): `data/`, `models/`, `external/`, `results/`,
`outputs/`. In this repo they are symlinks to the shared folders in
`/home/ravindu/SceneGraphNav/`; see **`SETUP.md`** for the layout and for setting
up your own clone (`bash scripts/setup_links.sh`).
