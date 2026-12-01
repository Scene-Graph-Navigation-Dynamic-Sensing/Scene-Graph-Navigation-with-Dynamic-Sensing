# Navigating a Replica scene in Isaac Sim

A language command goes in, and the Unitree Go2 walks to the object in Isaac Sim, inside the same
Replica scan the scene graph was built from:

```
"go to the table with the flower pot on it"
  -> task_planning (Gemini over the scene graph)   -> table_0, centroid (3.07, -0.97) m
  -> navigation (occupancy grid + A*)              -> 9 waypoints, map frame
  -> navigation/sim_alignment.py                   -> map frame -> sim frame
  -> isaac-go2-ros2 waypoint_follower.py           -> /unitree_go2/cmd_vel until the robot stops 0.8 m short, facing it
```

One script runs all of it on the lab server:

```bash
cd /home/ravindu/SceneGraphNav/code          # or any clone set up with scripts/setup_links.sh
scripts/sim_go_to.sh "go to the table with the flower pot on it" replica_room_2_final \
    --scene_graph results/replica_final/room_2/scene_graph/replica_room_2_final.pkl \
    --stop_distance 0.8
```

- `--goal_id "table_0"` skips Gemini and goes straight to a node.
- `--dry_run` prints the waypoints in both frames and does not move the robot.
- Any other flag goes to `waypoint_follower.py`, for example `--max_lin 0.3` or `--pass_tol 0.4`.

## Recording a run as a video

`scripts/sim_record_run.sh` takes the same arguments as `sim_go_to.sh`. It records the Go2's
onboard ZED camera and its pose while it drives (`scripts/sim_camera_recorder.py`, a ROS node
started inside the container), then writes a side-by-side video. The camera is on the left. On the
right is a top-down map with the A\* plan and the robot's live position and trail
(`scripts/make_sim_video.py`). The sim keeps running headless, so nothing has to be restarted.

```bash
KEEP_FRAMES=1 scripts/sim_record_run.sh "go to the stool" replica_room_2_final \
    --scene_graph results/replica_final/room_2/scene_graph/replica_room_2_final.pkl \
    --goal_id stool_0 --stop_distance 0.8
```

Everything goes to `results/sim_runs/<scene>_<time>/`:

| file | what |
|---|---|
| `run.mp4` | the video (h264, 1500×540, sim time shown on it) |
| `planned_vs_walked.png`, `summary.txt` | the plot and numbers from `plot_sim_run.py` |
| `<plan>.json`, `<plan>_executed.csv`, `*_map_to_sim.json` | plan, walked trajectory and frame transform |
| `frames.csv`, `odom.csv`, `frames/` | the recording. `frames/` (~75 MB a run) is kept only with `KEEP_FRAMES=1`, which lets `make_sim_video.py` re-render the video later |
| `run.log` | the full `sim_go_to.sh` output |

The video shows only the robot's own camera, not a third-person view. The sim runs headless over
WebRTC, so its follow camera has no window to record. A third-person video means relaunching the
sim with `./isaac-launch.sh run --gui` and recording display `:0` with `ffmpeg -f x11grab`.

## Before you run it

1. **The sim must have the same scan loaded.** In
   `/home/ravindu/isaac_ws/src/isaac-go2-ros2/cfg/sim.yaml` set `env_name: replica` and
   `replica.scene: room_2` (or `room_0`, `office_3`, ...). Then restart the container
   (`./isaac-launch.sh run`). To check which scan is loaded:
   `docker logs isaac-go2-ros2 2>&1 | grep "\[Replica\] scene"`.
2. **A scene graph of that scan, saved with its voxel map.** All eight Replica scenes have one
   in `results/replica_final/<scene>/scene_graph/replica_<scene>_final.pkl`, and their processed
   data (poses and `gravity_alignment.json`) is in `data/processed/replica_<scene>_final/`. To build
   a new one, use `scripts/prepare_replica_dataset.py --scene <scene>` and then
   `scripts/run_static_scene_graph.py --dataset_dir ...`.
3. **`GEMINI_API_KEY`**, in the repo's `.env` file or in the environment. It is not needed with `--goal_id`.

## Frames: why the transform is needed

| frame | what is in it | how it relates |
|---|---|---|
| scan | Replica mesh and NICE-SLAM camera poses | — |
| map | scene graph, voxel map, A* waypoints | `p_map = T_align · p_scan` (`gravity_alignment.json`) |
| sim | Go2 odometry, `cmd_vel` | `p_sim = R(orient) · p_scan + (0, 0, 0.002 − floor_z)` (`cfg/replica_scenes.yaml`, `create_replica_env`) |

So `p_sim = S · T_align⁻¹ · p_map`. `waypoint_follower.py` was written for scenes recorded in the
sim, where scan = sim and `T_align⁻¹` alone is correct. `navigation/sim_alignment.py` writes the
full transform in the same JSON format, so the follower needs no change for this. Without the
transform, a Replica plan is off by as much as the scan's tilt makes it:

Check: 5,000 voxels from each scene graph's map, moved into the sim frame, and their distance to the
Replica mesh placed as the sim places it (`final` scene graphs, 2026-12-01):

| scene | `S · T_align⁻¹` median | p90 | `T_align⁻¹` alone (before) median |
|---|---|---|---|
| room_0 | 0.8 cm | 1.2 cm | 61 cm |
| room_1 | 0.8 cm | 1.2 cm | 47 cm |
| room_2 | 0.7 cm | 1.2 cm | 143 cm |
| office_0 | 0.8 cm | 1.2 cm | 41 cm |
| office_1 | 0.7 cm | 1.2 cm | 25 cm |
| office_2 | 0.7 cm | 1.2 cm | 48 cm |
| office_3 | 0.8 cm | 1.2 cm | 51 cm |
| office_4 | 0.8 cm | 1.2 cm | 47 cm |

The before error is mostly height: the sim moves each scan's floor to z = 0. That height offset does
not move the robot. What does move it is the sideways error, which comes from the scan's tilt. In
room_2 (tilted 8.7°) that was 0.34 m on the floor. The other scans are tilted under 0.4°, so there
it was a few centimetres.

## Results (room_2, 2026-12-01)

`scripts/plot_sim_run.py` draws the occupancy grid, the plan and the walked path, and prints how
far the walked path strayed:

| run | command → node | planned | walked | cross-track max | stop → last waypoint |
|---|---|---|---|---|---|
| 1 (old follower) | "the table with the flower pot on it" → `table_0` | 3.74 m | 7.85 m | 0.43 m | 0.19 m |
| 2 (`pass_tol`) | "go to the stool" → `stool_0` | 3.48 m | 4.36 m | 0.29 m | 0.48 m |

Both runs reached the target and finished facing the object. Run 1 shows the old follower
looping: after overshooting an intermediate waypoint by more than 0.15 m, it stopped, turned
round and walked back. `waypoint_follower.py --pass_tol` (default 0.4 m) now treats an
intermediate waypoint as reached once the robot is past the end of its segment and within that
distance of it.

### Recorded runs (`results/sim_runs/`)

| run | goal | planned | walked | cross-track max | stop → goal |
|---|---|---|---|---|---|
| `replica_room_2_final_20261201_143408` | `painting_0` | 5.55 m | 6.93 m | 0.66 m | 0.72 m |
| `replica_room_2_final_20261201_152212` | `stool_0` | 5.43 m | 6.36 m | 0.27 m | 0.86 m |

Both used `--goal_id`, because the Gemini free-tier quota of 20 requests a day had run out. The
first video's captions are drawn with an outline that looks doubled; that is fixed from the second
run on. The stool run started inside the margin around the wall, where the robot had stopped at
the painting. Before the fix below, A\* could not plan from there.

**Start-point snapping** (`navigation/core/astar.py`): a start or goal cell that is blocked used to
be moved only to one of its 8 neighbours. A robot that stops within `occ_avoid_radius` of an object
is often several cells deep in blocked space, so A\* refused to plan from there. It now takes the
nearest free cell within `max_snap_m` (1 m).

## Known limits

- **No obstacle sensing while walking.** The robot follows the plan on the saved map, so the
  scene must match the map. Replica scans are static, and `object_mover` is off for them.
- **The Go2 drifts 0.2–0.3 m when it turns in place.** That is the locomotion policy, not the
  plan. The path keeps 0.4 m from obstacles (`navigation.occ_avoid_radius`) to absorb it.
- **The plan is only as good as the scene graph.** In room_2, `dining table_0` is a bad fusion
  (centroid 1.35 m up, against a wall). The robot still goes to it correctly. Fixing that is a
  perception problem.
- **The A\* stop point (OK-Robot standoff) is about 0.2 m from the obstacle edge, not the 0.4 m
  its docstring says.** See `navigation/core/astar.py` `compute_s2`. The follower's
  `--stop_distance` stops it further back anyway.
