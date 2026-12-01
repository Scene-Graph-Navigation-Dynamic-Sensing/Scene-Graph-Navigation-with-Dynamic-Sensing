#!/usr/bin/env bash
# End to end in Isaac Sim: language command -> task plan -> A* path -> Go2 walks it.
#
#   scripts/sim_go_to.sh "go to the forklift"                        # scene synth_stride2_test_v5
#   scripts/sim_go_to.sh "go to the forklift" <scene> [options] [follower args]
#
# Replica (the sim must have that scan loaded: env_name: replica and
# replica.scene in isaac-go2-ros2/cfg/sim.yaml):
#   scripts/sim_go_to.sh "go to the dining table" replica_room_2_final \
#       --scene_graph results/replica_final/room_2/scene_graph/replica_room_2_final.pkl
#
# Options (anything else is passed to waypoint_follower.py, e.g. --stop_distance 0.8 --dry_run):
#   --scene_graph PKL   default outputs/scene_graphs/<scene>.pkl
#   --replica NAME      Replica scan loaded in the sim (room_2, office_0, ...); default: from the
#                       scene name (replica_room_2_final -> room_2), none for other scenes
#   --goal_id NODE      skip Gemini and go to this scene-graph node (e.g. "dining table_0")
#
# Frames: the plan is in the gravity-aligned map frame. navigation/sim_alignment.py
# writes the map -> sim transform the follower needs: the gravity alignment alone
# for scenes recorded in the sim, plus the scan's placement in the sim
# (cfg/replica_scenes.yaml orient / floor_z) for Replica.
#
# Start point: the robot's current sim pose. If A* cannot start there (e.g.
# the Go2 spawns outside the mapped area), it falls back to the first camera
# pose of the scene's dataset, and the robot first walks straight from where
# it stands to that start point (that first leg is NOT checked against the map).
set -euo pipefail

CMD=${1:?usage: sim_go_to.sh \"<command>\" [scene] [options] [follower args]}
SCENE=${2:-synth_stride2_test_v5}
shift $(( $# < 2 ? $# : 2 ))

SG="" REPLICA=auto GOAL_ID="" FOLLOWER_ARGS=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --scene_graph) SG=$2; shift 2;;
        --replica)     REPLICA=$2; shift 2;;
        --goal_id)     GOAL_ID=$2; shift 2;;
        *)             FOLLOWER_ARGS+=("$1"); shift;;
    esac
done

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CONTAINER=${ISAAC_CONTAINER:-isaac-go2-ros2}
MANIFEST=${REPLICA_MANIFEST:-/home/ravindu/isaac_ws/src/isaac-go2-ros2/cfg/replica_scenes.yaml}
SHARED=/home/ravindu/dataset/navigation_plans      # = /home/ubuntu/dataset/navigation_plans in the container
C_SHARED=/home/ubuntu/dataset/navigation_plans
cd "$REPO"
set +u   # conda's activate scripts use unset variables
source /home/ravindu/miniconda3/etc/profile.d/conda.sh
conda activate scene_graph
set -u
export PYTHONPATH=$REPO:/home/ravindu/SceneGraphNav/external/Scene-Graph-Generation${PYTHONPATH:+:$PYTHONPATH}

SG=${SG:-outputs/scene_graphs/$SCENE.pkl}
SCENE_DIR=data/processed/$SCENE
ROOM=$(basename "$SG" .pkl)      # run_task_planning / run_navigation name their outputs after the pkl
[[ -f $SG ]] || { echo "no scene graph $SG"; exit 1; }
[[ -d $SCENE_DIR ]] || { echo "no processed scene $SCENE_DIR (needs its gravity_alignment.json and poses/)"; exit 1; }
[[ -f $SCENE_DIR/gravity_alignment.json ]] || echo "warning: no $SCENE_DIR/gravity_alignment.json, map frame taken as the scan frame"

mkdir -p "$SHARED"
ALIGN=$SHARED/${SCENE}_map_to_sim.json
python -m navigation.sim_alignment --scene_dir "$SCENE_DIR" --replica_scene "$REPLICA" \
    --manifest "$MANIFEST" --out "$ALIGN"
echo "map -> sim alignment: $ALIGN ($(python -c "import json; print(json.load(open('$ALIGN'))['replica_scene'] or 'sim-recorded scene')"))"

GOAL_ARGS=()
if [[ -n $GOAL_ID ]]; then
    echo "== 1/4 goal: scene-graph node \"$GOAL_ID\" (no task planning)"
    GOAL=$(python - "$SG" "$GOAL_ID" <<'EOF'
import sys
from scene_graph.storage.serializer import load_scene_graph
d = load_scene_graph(sys.argv[1])
c = d.get("node_centroids", {}).get(sys.argv[2])
if c is None:
    sys.exit(f"no centroid for node {sys.argv[2]!r}; nodes: {', '.join(sorted(d['node_centroids']))}")
print(" ".join(f"{v:.4f}" for v in c))
EOF
)
    GOAL_ARGS=(--goal_xyz $GOAL)
else
    echo "== 1/4 task planning: \"$CMD\""
    python scripts/run_task_planning.py --scene_graph "$SG" --command "$CMD" | tail -3
    TP=$(ls -t outputs/task_plans/${ROOM}_*.json | head -1)
    GOAL_ARGS=(--task_plan "$TP")
fi

echo "== 2/4 robot pose in sim"
POSE=$(docker exec "$CONTAINER" bash -lc "source /opt/ros/humble/setup.bash; \
  timeout 20 /usr/bin/python3 /home/ubuntu/isaac-go2-ros2/waypoint_follower.py --print_pose 2>/dev/null" | tail -1)
[[ -n $POSE ]] || { echo "no /unitree_go2/odom -- is the sim running?"; exit 1; }
read -r SX SY _ <<< "$POSE"
START_MAP=$(python -m navigation.sim_alignment --scene_dir "$SCENE_DIR" --replica_scene "$REPLICA" \
    --manifest "$MANIFEST" --out "$ALIGN" --sim_to_map "$SX" "$SY")
echo "robot sim pose (x y z yaw): $POSE  -> map start: $START_MAP"

echo "== 3/4 A* path"
set +e
python scripts/run_navigation.py --scene_graph "$SG" "${GOAL_ARGS[@]}" --start_xyz $START_MAP | tail -5
RC=${PIPESTATUS[0]}
if [[ $RC -eq 2 ]]; then
    START_MAP=$(python -c "import numpy as np; p=np.loadtxt('$SCENE_DIR/poses/000000.txt')[:3,3]; print(f'{p[0]:.3f} {p[1]:.3f} 0.0')")
    echo "no path from the robot's pose (outside the map?) -- retrying from dataset start $START_MAP"
    echo "robot will first walk straight to that start point"
    python scripts/run_navigation.py --scene_graph "$SG" "${GOAL_ARGS[@]}" --start_xyz $START_MAP | tail -5
    RC=${PIPESTATUS[0]}
fi
set -e
[[ $RC -eq 0 ]] || { echo "A* planning failed (exit $RC)"; exit $RC; }
NP=$(ls -t outputs/navigation_plans/${ROOM}_*.json | head -1)

echo "== 4/4 Go2 follows $NP"
cp "$NP" "$SHARED/"
TTY=$([[ -t 0 ]] && echo -it || echo -i)
docker exec $TTY "$CONTAINER" bash -lc \
  "source /opt/ros/humble/setup.bash; /usr/bin/python3 -u /home/ubuntu/isaac-go2-ros2/waypoint_follower.py \
   --plan $C_SHARED/$(basename "$NP") --alignment $C_SHARED/$(basename "$ALIGN") ${FOLLOWER_ARGS[*]:-}"
