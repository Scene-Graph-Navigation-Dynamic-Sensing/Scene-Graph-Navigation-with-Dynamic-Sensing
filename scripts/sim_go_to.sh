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
#   --search N          try up to N places (default 1: walk once, no check). After each walk the
#                       robot records SEARCH_LOOK_S (default 4) s of camera at the goal, and
#                       scripts/verify_target.py checks the frames for the target. Not found: the
#                       place is marked searched and Gemini picks the next one
#                       (task_planning/object_search.py). Exit 4 when no place had it.
#   --target NAME       class name to look for (default: the class of the first place planned;
#                       give it when the target is not in the scene graph at all)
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

SG="" REPLICA=auto GOAL_ID="" SEARCH=1 TARGET="" FOLLOWER_ARGS=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --scene_graph) SG=$2; shift 2;;
        --replica)     REPLICA=$2; shift 2;;
        --goal_id)     GOAL_ID=$2; shift 2;;
        --search)      SEARCH=$2; shift 2;;
        --target)      TARGET=$2; shift 2;;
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

SEARCHED=()
TTY=$([[ -t 0 ]] && echo -it || echo -i)
for (( ATTEMPT=1; ATTEMPT<=SEARCH; ATTEMPT++ )); do
[[ $SEARCH -gt 1 ]] && echo "######## place $ATTEMPT/$SEARCH (searched: ${SEARCHED[*]:-none})"

GOAL_ARGS=()
if [[ -n $GOAL_ID && $ATTEMPT -eq 1 ]]; then
    echo "== 1/4 goal: scene-graph node \"$GOAL_ID\" (no task planning)"
    GOAL=$(python - "$SG" "$GOAL_ID" <<'EOF'
import sys
from scene_graph.storage.serializer import load_scene_graph
d = load_scene_graph(sys.argv[1])
c = d.get("node_centroids", {}).get(sys.argv[2])
if c is None:
    sys.exit(f"no centroid for node {sys.argv[2]!r}; nodes: {', '.join(sorted(d['node_centroids']))}")
print(" ".join(f"{v:.4f}" for v in c))
print(d["scene_graph"].object_nodes[sys.argv[2]].node_class)
EOF
)
    GOAL_ARGS=(--goal_xyz $(head -1 <<< "$GOAL"))
    NODE=$GOAL_ID
    NODE_CLASS=$(tail -1 <<< "$GOAL")
else
    echo "== 1/4 task planning: \"$CMD\""
    set +e
    python scripts/run_task_planning.py --scene_graph "$SG" --command "$CMD" \
        ${SEARCHED[@]:+--searched "${SEARCHED[@]}"} | tail -3
    RC=${PIPESTATUS[0]}
    set -e
    [[ $RC -eq 0 ]] || { echo "task planning failed (exit $RC)"; exit $RC; }
    TP=$(ls -t outputs/task_plans/${ROOM}_*.json | head -1)
    GOAL_ARGS=(--task_plan "$TP")
    NODE=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['receptacle_id'])" "$TP")
    NODE_CLASS=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['receptacle_class'])" "$TP")
fi
if [[ $SEARCH -gt 1 && -z $TARGET ]]; then
    TARGET=$NODE_CLASS
    echo "searching for \"$TARGET\" (class of the first place; pass --target if that is a receptacle, not the target)"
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
if [[ $RC -eq 2 && $ATTEMPT -eq 1 ]]; then
    START_MAP=$(python -c "import numpy as np; p=np.loadtxt('$SCENE_DIR/poses/000000.txt')[:3,3]; print(f'{p[0]:.3f} {p[1]:.3f} 0.0')")
    echo "no path from the robot's pose (outside the map?) -- retrying from dataset start $START_MAP"
    echo "robot will first walk straight to that start point"
    python scripts/run_navigation.py --scene_graph "$SG" "${GOAL_ARGS[@]}" --start_xyz $START_MAP | tail -5
    RC=${PIPESTATUS[0]}
fi
set -e
if [[ $RC -ne 0 ]]; then
    echo "A* planning failed (exit $RC)"
    [[ $SEARCH -gt 1 ]] || exit $RC
    echo "$NODE is unreachable; marking it searched"
    SEARCHED+=("$NODE"); continue
fi
NP=$(ls -t outputs/navigation_plans/${ROOM}_*.json | head -1)

echo "== 4/4 Go2 follows $NP"
cp "$NP" "$SHARED/"
docker exec $TTY "$CONTAINER" bash -lc \
  "source /opt/ros/humble/setup.bash; /usr/bin/python3 -u /home/ubuntu/isaac-go2-ros2/waypoint_follower.py \
   --plan $C_SHARED/$(basename "$NP") --alignment $C_SHARED/$(basename "$ALIGN") ${FOLLOWER_ARGS[*]:-}"

[[ $SEARCH -gt 1 ]] || exit 0

echo "== check: is the \"$TARGET\" at $NODE?"
LOOK=search_${ROOM}_$(date +%Y%m%d_%H%M%S)_$ATTEMPT
mkdir -p "$SHARED/$LOOK"
cp "$REPO/scripts/sim_camera_recorder.py" "$SHARED/"
docker exec "$CONTAINER" bash -lc "source /opt/ros/humble/setup.bash; timeout -s INT ${SEARCH_LOOK_S:-4} \
   /usr/bin/python3 -u $C_SHARED/sim_camera_recorder.py --out $C_SHARED/$LOOK" > /dev/null 2>&1 || true
set +e
python scripts/verify_target.py --frames_dir "$SHARED/$LOOK/frames" --target "$TARGET" --scene_graph "$SG" \
    --out_json "$SHARED/$LOOK/verify.json" > /dev/null
RC=$?
set -e
if [[ $RC -eq 0 ]]; then
    echo "FOUND \"$TARGET\" at $NODE (place $ATTEMPT); frames and scores in $SHARED/$LOOK"
    exit 0
fi
[[ $RC -eq 3 ]] || { echo "verify_target.py failed (exit $RC)"; exit $RC; }
echo "\"$TARGET\" not at $NODE; marking it searched ($SHARED/$LOOK/verify.json)"
SEARCHED+=("$NODE")
done

echo "NOT FOUND: \"$TARGET\" after $SEARCH places (searched: ${SEARCHED[*]})"
exit 4
