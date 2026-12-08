# A* vs Nav2 on the Go2 in Isaac Sim

This compares the repo's A\* planner and waypoint follower with Nav2 on the
Unitree Go2, in the Replica room_0 scan.

Both methods start from the same prior map: the scene graph's voxel map,
recorded before any change. Both use ground-truth localisation. Only Nav2 also
sees the ZED depth camera.

The Nav2 setup is the one in `ros2/scene_graph_nav` (`go2_nav2.launch.py`).

## Tasks

| Set | Tasks | What it tests |
|---|---|---|
| L (left part of the room) | L1, L2, L3 | **static**: the room as mapped. **changed**: `basket_75` (0.42 x 0.42 x 0.35 m) moved after mapping onto the A\* path of all three tasks, 2 runs each. |
| T (across the room) | T1, T2, T3 | Narrow gaps between the sofa, coffee table and chairs. Static only. |

Settings:
- **A\* margins.** On L, A\* uses the repo default margin of 0.4 m. That margin
  cuts room_0 into pieces, so on T it uses 0.2 m.
- **Success.** The robot ends within 0.5 m of the goal, inside 110 s of sim time.
- **Collision.** A run counts as a collision, and is stopped, if the robot's body
  rectangle (0.72 x 0.38 m) comes within 2 cm of the basket.

## Results

### First comparison, 24 trials (`results/trials.jsonl`)

| | A\* | Nav2 |
|---|---|---|
| L static | 3/3 | 3/3 |
| L changed (basket moved) | **0/6**, all collisions | **6/6** |
| T static (narrow gaps) | 1/3 | 3/3 |
| **All** | **4/12** | **12/12** |
| Mean sim time, successful L static runs | 25.8 s | 7.3 s |
| Mean path, successful L static runs | 5.01 m | 3.16 m |

Overall Nav2 was 3.5x faster, with 36 % shorter paths.

Fisher's exact test:
- basket case: p = 0.002;
- all trials: p = 0.001.

Why A\* failed:
- It has no live sensing, so it drove into the moved basket every time.
- On the T tasks it stalled in the coffee table–sofa gap (ABORTED) and once
  boxed itself in (TIMEOUT).

That run used Nav2's 2D obstacle layer, which has a flaw: its raytracing could
clear the basket again once the basket left the camera view. The next steps
fixed this.

### Controller and obstacle-layer changes

| File | Setup | Result |
|---|---|---|
| `trials_mppi*.jsonl` | MPPI controller (omni motion) | basket 6/6, but T 1/3 (2 timeouts) and slower throughout. Dropped. |
| `trials_rpp_final.jsonl` | RPP + voxel layer + recovery tree without costmap clearing | basket 5/6 |
| `trials_final.jsonl` | the same, T tasks | 2/2 |

The 5/6 collision was a start-up race:
- The runner clears the costmaps before each trial.
- The robot started 1.1 m from the basket at 0.5 m/s.
- Its first plan was made before the camera had marked the basket.

The repo's behaviour tree now waits 1 s before the first plan.

### Escape from tight spots (`results/escape.jsonl`)

In each escape trial:
1. A\* jams the robot.
2. Nav2 gets one goal back to the start, with no manual help.

| Config | Escaped |
|---|---|
| MPPI, costmap cleared first | 3/4 (the robot fell once) |
| MPPI, costmap kept | 4/4 |
| RPP, costmap kept | 1/2 |
| final RPP + voxel layer, costmap kept | 0/1 |

RPP can only drive forward along its path, so it cannot get out of a spot it
is already wedged in. Nav2 rarely gets itself into such a spot: these jams
were made by A\*.

### Repo setup (`results/trials_repo.jsonl`)

This run uses the same 12 Nav2 trials with the setup as committed:
- `go2_nav2.launch.py`;
- the map from `navigation/nav2_map.py`, which now includes the coffee table;
- the tree that waits 1 s before the first plan.

Results: pending. A first attempt on 2026-12-06 was cut short when the sim
container restarted. Its end-to-end run found a bug, now fixed: `scene_graph_nav`
dropped a goal that Nav2 rejected before it was active.

## Charts

`plots/` comes from the first comparison (`make_plots.py`):

![paths with the basket moved](plots/paths_basket.png)
![paths across the room](plots/paths_cross_room.png)
![success](plots/success.png)

## Reproduce

All commands below run inside the `isaac-go2-ros2` container, with
`ROS_DOMAIN_ID=100`. The folder is mounted at `/home/ubuntu/dataset/nav2_eval/`.

1. Build the packages into `repo_ws/`:
   ```bash
   colcon build --packages-up-to scene_graph_nav
   ```
2. Export the map into `repo_map/`. This step runs on the host, from the repo
   root:
   ```bash
   python -m navigation.nav2_map --scene_graph outputs/scene_graphs/go2_room_0_20261202.pkl \
       --scene_dir data/processed/go2_room_0_20261202 --out <eval dir>/repo_map
   ```
3. Write the A\* plans. Each task is given as `name:start:goal`:
   ```bash
   astar_plan.py go2_room_0_20261202 <eval dir> L1:0.4,-0.6:0.4,2.7 ...
   ```
   For the T tasks, add `--margin=0.2`.
4. Start Nav2 from the host:
   ```bash
   ./start_nav2.sh
   ```
5. Run the trials:
   ```bash
   TRIALS_FILE=trials_repo.jsonl python3 run_trials.py
   ```
   To run only the Nav2 trials, add the argument `nav2`. For the escape trials,
   run `escape_test.py LABEL N` instead.
6. Make the charts:
   ```bash
   make_plots.py results <map dir> plots
   ```

`run_trials.py` moves the basket with the sim repo's `move_sim_objects.py`.
