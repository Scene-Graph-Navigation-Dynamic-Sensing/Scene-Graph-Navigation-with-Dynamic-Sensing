# scene_graph_nav

ROS 2 (Humble) C++ node that sends a scene-graph object to Nav2 as a
`NavigateToPose` goal.

## Targets

- **Task plan**: `task_plan_path` points at a JSON from
  `scripts/run_task_planning.py`. The node reads `receptacle_id` and
  `navigation_target` once at start-up. The plan has no frame, so
  `plan_frame` names it (the scene-graph map frame).
- **Topic**: a `scene_graph_nav_msgs/SceneGraphObject` on
  `scene_graph/target` replaces the current goal. Its `header.frame_id` is
  the frame of `centroid`.

The node transforms the centroid into `global_frame` with tf2. The goal stops
`standoff_distance` short of the centroid, on the line from the robot, and
faces the object. The node waits for the robot pose (`global_frame` ->
`robot_base_frame`) before it sends.

## Object updates

`SceneGraphObject` messages on `scene_graph/object_updates` for the current
target:

| status | effect |
|---|---|
| `STATUS_STALE`, newly | resend the goal to the message's centroid (the graph's best guess) |
| `STATUS_ACTIVE`, moved more than `move_threshold_m` | resend to the new centroid |
| `STATUS_REMOVED` | cancel the goal |

Resends closer together than `min_resend_interval_s` wait. Nav2 preempts the
old goal with the new one.

## Cancel and timeout

- `ros2 service call /scene_graph_nav/cancel std_srvs/srv/Trigger` cancels the goal.
- The node cancels a goal that has run longer than `goal_timeout_s` (0 = no limit).
- The node drops a target when the action server, the transform or the robot
  pose is missing for `send_timeout_s`.

## Run

```bash
colcon build --packages-up-to scene_graph_nav
source install/setup.bash
ros2 launch scene_graph_nav scene_graph_nav.launch.py \
    task_plan:=$PWD/outputs/task_plans/<room>_<ts>.json use_sim_time:=true
```

Send a target by hand:

```bash
ros2 topic pub --once /scene_graph/target scene_graph_nav_msgs/msg/SceneGraphObject \
  "{header: {frame_id: map}, id: 'dining table_0', class_name: 'dining table', centroid: {x: 2.0, y: 1.0, z: 0.7}, status: 0}"
```

Parameters: `config/scene_graph_nav.yaml`.

## Go2 in Isaac Sim: Nav2 with the scene-graph map

`launch/go2_nav2.launch.py` brings up everything the Go2 needs in the sim:
- the Nav2 servers, with `config/nav2_go2.yaml` and the tree `behavior_trees/navigate_go2.xml`;
- `depth_to_cloud.py`, which feeds the ZED depth camera to the costmaps;
- a static transform `map -> scene_graph`;
- this node.

The map is the scene graph's voxel map, flattened by `navigation/nav2_map.py`
into the sim frame. The same run writes `map_info.json`, which holds the
transform between the scene-graph frame and the sim frame.

```bash
# repo root, scene_graph conda env
python -m navigation.nav2_map --scene_graph outputs/scene_graphs/<scene>.pkl \
    --scene_dir data/processed/<scene> --out <dir>
# inside the isaac-go2-ros2 container
ros2 launch scene_graph_nav go2_nav2.launch.py map:=<dir>/map.yaml \
    task_plan:=<repo>/outputs/task_plans/<plan>.json
```

Task plans and `scene_graph/target` messages are in the `scene_graph` frame.
Nav2 works in `map`, the sim world frame, and localises with the sim's
ground-truth TF.

Settings, from the A* vs Nav2 trials (`evaluation/nav2/`):
- **Controller.** Regulated Pure Pursuit at 0.5 m/s, with its collision check off.
- **Obstacles.** A voxel layer between 0.25 and 0.8 m above the floor. The 2D
  obstacle layer cleared low objects again.
- **Behaviour tree.** It waits 1 s before the first plan, so the costmaps see
  the start view. Recoveries don't clear the costmaps.
- **Map threshold.** The map export marks a 5 cm cell at 10 voxel points. A\*
  uses 100, which drops flat furniture such as the room_0 coffee table.

## Tests

```bash
colcon test --packages-select scene_graph_nav --event-handlers console_direct+
colcon test-result --verbose
```

- `test_goal_conversion` (gtest): task-plan parsing, tf2 point transform, standoff and heading.
- `test_stale_tracker` (gtest): resend and cancel rules, rate limit.
- `test_nav_launch.py` (launch_testing): the node against a fake
  `NavigateToPose` server and static transforms; checks the first goal, the
  resend on stale and the cancel on removal.
