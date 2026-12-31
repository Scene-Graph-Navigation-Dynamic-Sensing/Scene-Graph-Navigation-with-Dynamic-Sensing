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
#                       robot turns once in place (SEARCH_SPIN_DEG, default 360; 0 = stand still
#                       for SEARCH_LOOK_S s) recording camera + depth, and scripts/verify_target.py
#                       checks the frames for the target. Found: the robot walks to the target's
#                       measured position. Not found: the place and every scene-graph node the
#                       camera saw are marked searched and Gemini picks the next place
#                       (task_planning/object_search.py). Exit 4 when no place had it.
#   Exit 5: the robot fell over (base height < 0.25 m). Exit 6: the camera renders flat grey.
#   --searched "A B"    node ids already searched (resume a search; with --search)
#   --target NAME       class name to look for (default: the class of the first place planned;
#                       give it when the target is not in the scene graph at all)
#   --nav2              walk with Nav2 (ros2/scene_graph_nav go2_nav2.launch.py) instead of the
#                       waypoint follower. A* still plans the path and the stop point (the first
#                       point within --stop_distance of the target, default 1.0 m, facing it);
#                       Nav2 walks there with the Go2's footprint, live depth and its recoveries.
#                       Its map is the scene graph's (navigation/nav2_map.py), or NAV2_GRID=
#                       <sim_explore out_dir>/grid.npz (the exploration grid). Stopped on exit.
#   --dynamic           (with --search, needs --nav2) keep the memory up to date while searching:
#                       every Nav2 walk and look is recorded with depth; after each place without
#                       the target, scripts/search_memory.py runs the change detection
#                       (dynamic_updates/covis_gate) on all of them against the memory and plans
#                       the next place on the updated graph. When it reports the target moved or
#                       a new one seen, the robot goes there next. When the target is found, its
#                       node is moved to where it was found and saved as
#                       outputs/scene_graphs/<scene>_latest.pkl, which the next run starts from
#                       (SEARCH_FRESH=1 ignores it). When every place is searched, the explorer
#                       (scripts/sim_explore.py) covers the room and its frames are checked.
#                       SEARCH_CONFIG = the pipeline config of the memory (default configs/pipeline.yaml).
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

SG="" REPLICA=auto GOAL_ID="" SEARCH=1 TARGET="" FOLLOWER_ARGS=() SEARCHED=() NAV2="" DYNAMIC=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --scene_graph) SG=$2; shift 2;;
        --replica)     REPLICA=$2; shift 2;;
        --goal_id)     GOAL_ID=$2; shift 2;;
        --search)      SEARCH=$2; shift 2;;
        --target)      TARGET=$2; shift 2;;
        --searched)    read -r -a SEARCHED <<< "${2//,/ }"; shift 2;;
        --nav2)        NAV2=1; shift;;
        --dynamic)     DYNAMIC=1; shift;;
        *)             FOLLOWER_ARGS+=("$1"); shift;;
    esac
done
# Search mode plans through the gaps between furniture: pass waypoints at 0.2 m, not
# the follower's 0.4 m, so the Go2 does not cut corners into a table (an explicit
# --pass_tol given on the command line comes later and wins).
[[ $SEARCH -gt 1 ]] && FOLLOWER_ARGS=(--pass_tol "${SEARCH_PASS_TOL:-0.2}" "${FOLLOWER_ARGS[@]}")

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

# a memory updated by an earlier --dynamic search (the target's last known place) wins
if [[ -z $SG && -f outputs/scene_graphs/${SCENE}_latest.pkl && -z ${SEARCH_FRESH:-} ]]; then
    SG=outputs/scene_graphs/${SCENE}_latest.pkl
    echo "memory: $SG (updated by an earlier search; SEARCH_FRESH=1 to start from $SCENE.pkl)"
fi
SG=${SG:-outputs/scene_graphs/$SCENE.pkl}
SG0=$SG                          # the memory this run started from (written back to on success)
SCENE_DIR=data/processed/$SCENE
if [[ -n $DYNAMIC ]]; then
    [[ $SEARCH -gt 1 && -n $NAV2 ]] || { echo "--dynamic needs --search N (N > 1) and --nav2"; exit 1; }
    KEEP_DEPTH=1; RECS=(); PENDING=(); ING_PIDS=(); NSENT=0; DYN_GOAL=""; DYN_RUN=dyn_$(date +%Y%m%d_%H%M%S)
fi
ROOM=$(basename "$SG" .pkl)      # run_task_planning / run_navigation name their outputs after the pkl
ROOM0=$ROOM
[[ -f $SG ]] || { echo "no scene graph $SG"; exit 1; }
[[ -d $SCENE_DIR ]] || { echo "no processed scene $SCENE_DIR (needs its gravity_alignment.json and poses/)"; exit 1; }
[[ -f $SCENE_DIR/gravity_alignment.json ]] || echo "warning: no $SCENE_DIR/gravity_alignment.json, map frame taken as the scan frame"

mkdir -p "$SHARED"
OBST_DIR=$REPO/outputs/search_obstacles; mkdir -p "$OBST_DIR"   # written by verify_target.py (host-owned)
ALIGN=$SHARED/${SCENE}_map_to_sim.json
python -m navigation.sim_alignment --scene_dir "$SCENE_DIR" --replica_scene "$REPLICA" \
    --manifest "$MANIFEST" --out "$ALIGN"
echo "map -> sim alignment: $ALIGN ($(python -c "import json; print(json.load(open('$ALIGN'))['replica_scene'] or 'sim-recorded scene')"))"

# steps 2-4: plan from the robot's pose to GOAL_ARGS and walk there. Returns A*'s exit code.
# In search mode a stalled Go2 (wedged on furniture) backs up SEARCH_BACKUP_M and
# re-plans once from where it then stands.
# the newest of the given files. Not `ls -t | head -1`: under pipefail, head exiting before ls finished
# writing ended the run with SIGPIPE (exit 141, room_0 test M3_plant, 2026-12-09)
newest() {
    local f n=""
    for f in "$@"; do [[ -e $f && ( -z $n || $f -nt $n ) ]] && n=$f; done
    echo "$n"
}

# turn to the plan's target (arg 1) when the robot is within arg 3 m of the pose arg 2 ("x y yaw", sim frame), or of
# the target itself when arg 2 is empty. Fails when it is further away (a blocked turn is not a failure)
face_target() {
    python - "$@" "$ALIGN" <<'PY'
import json, math, sys
from navigation.nav2_goal_pose import map_pose_to_sim
from scripts.sim_explore import face, robot_pose
plan, pose, max_d, align = sys.argv[1:5]
g = json.load(open(plan)).get("goal_xyz")
if not g:
    sys.exit(1)
g = map_pose_to_sim((g[0], g[1], 0.0), json.load(open(align))["transform"])
at = [float(v) for v in pose.split()] if pose else g
x, y, _, _ = robot_pose()
if math.hypot(at[0] - x, at[1] - y) > float(max_d):
    sys.exit(1)
rc = face(g[0], g[1])
if rc:
    print(f"   could not turn to the target (exit {rc})")
PY
}

# walk_once: 97 = Nav2 worked at the goal and did not get there: once more to another side of the target;
# 98 = look from here; 99 = back up and plan again
walk_to() {
    local TRY AVOID_GOAL="" LAST_GOAL=""
    for TRY in 1 2; do
        walk_once && return 0 || { local R=$?; [[ ( $R -eq 99 || $R -eq 97 ) && $TRY -eq 1 ]] || return $((R >= 97 && R <= 99 ? 0 : R)); }
        if [[ $R -eq 97 ]]; then echo "   trying another side of the target"; AVOID_GOAL=$LAST_GOAL; continue; fi
        echo "follower stalled: backing up ${SEARCH_BACKUP_M:-0.5} m and re-planning"
        local BK=backup_$(date +%Y%m%d_%H%M%S)
        cp "$REPO/scripts/sim_camera_recorder.py" "$SHARED/"
        docker exec "$CONTAINER" bash -lc "source /opt/ros/humble/setup.bash; timeout -s INT 60 \
           /usr/bin/python3 -u $C_SHARED/sim_camera_recorder.py --out $C_SHARED/$BK --drive_m -${SEARCH_BACKUP_M:-0.5}" \
           > /dev/null 2>&1 || true
        docker exec -u root "$CONTAINER" rm -rf "$C_SHARED/$BK"
    done
}

walk_once() {
    echo "== 2/4 robot pose in sim"
    POSE=$(docker exec "$CONTAINER" bash -lc "source /opt/ros/humble/setup.bash; \
      timeout 20 /usr/bin/python3 /home/ubuntu/isaac-go2-ros2/waypoint_follower.py --print_pose 2>/dev/null" | tail -1)
    [[ -n $POSE ]] || { echo "no /unitree_go2/odom -- is the sim running?"; exit 1; }
    local SX SY SZ RC NP
    read -r SX SY SZ _ <<< "$POSE"
    # the Go2 base stands at ~0.42 m; much lower means it fell over (restart the sim)
    python -c "import sys; sys.exit(float(sys.argv[1]) < 0.25)" "$SZ" \
        || { echo "robot base at z=$SZ m: the Go2 has fallen; restart the sim"; exit 5; }
    START_MAP=$(python -m navigation.sim_alignment --scene_dir "$SCENE_DIR" --replica_scene "$REPLICA" \
        --manifest "$MANIFEST" --out "$ALIGN" --sim_to_map "$SX" "$SY")
    echo "robot sim pose (x y z yaw): $POSE  -> map start: $START_MAP"

    echo "== 3/4 A* path"
    set +e
    python scripts/run_navigation.py --scene_graph "$SG" "${GOAL_ARGS[@]}" --start_xyz $START_MAP "${NAV_ARGS[@]}" | tail -5
    RC=${PIPESTATUS[0]}
    if [[ $RC -eq 2 && $ATTEMPT -eq 1 ]]; then
        START_MAP=$(python -c "import numpy as np; p=np.loadtxt('$SCENE_DIR/poses/000000.txt')[:3,3]; print(f'{p[0]:.3f} {p[1]:.3f} 0.0')")
        echo "no path from the robot's pose (outside the map?) -- retrying from dataset start $START_MAP"
        echo "robot will first walk straight to that start point"
        python scripts/run_navigation.py --scene_graph "$SG" "${GOAL_ARGS[@]}" --start_xyz $START_MAP "${NAV_ARGS[@]}" | tail -5
        RC=${PIPESTATUS[0]}
    fi
    set -e
    if [[ $RC -ne 0 ]]; then
        echo "A* planning failed (exit $RC)"
        return $RC
    fi
    NP=$(newest outputs/navigation_plans/${ROOM}_*.json)

    if [[ -n $NAV2 ]]; then
        local STOPD=1.0 A PREV="" GP T0
        for A in "${FOLLOWER_ARGS[@]}" "${STOP_ARGS[@]}"; do [[ $PREV == --stop_distance ]] && STOPD=$A; PREV=$A; done
        GP=$(NAV2_AVOID_GOAL="${AVOID_GOAL:-}" python -m navigation.nav2_goal_pose "$NP" "$ALIGN" "$STOPD" "$SHARED/${NAV2_RUN}_nav2/map.yaml") \
            || { echo "no other side of the target to stand on; looking from here"; return 98; }
        echo "== 4/4 Nav2 goal (sim x y yaw): $GP, ${STOPD} m short of the target"
        LAST_GOAL=$GP
        cp "$REPO/scripts/sim_turn.py" "$SHARED/"
        # already there (Nav2's own tolerance is 0.3 m): only turn. Nav2 worked 202 s at a goal 0.18 m away and
        # left the robot facing away from the vase 1.1 m from it (room_0, 2026-12-10)
        if face_target "$NP" "$GP" 0.35; then
            echo "   already at the goal: turned to the target"; return 0
        fi
        T0=$(date +%s.%N)
        RC=0
        local WREC=""
        if [[ -n $DYNAMIC ]]; then   # record the walk (camera + depth) for the memory update
            WREC=walk_${ROOM0}_$(date +%Y%m%d_%H%M%S)_$ATTEMPT
            cp "$REPO/scripts/sim_camera_recorder.py" "$SHARED/"
            docker exec -d "$CONTAINER" bash -lc "source /opt/ros/humble/setup.bash; timeout -s INT 600 \
               /usr/bin/python3 -u $C_SHARED/sim_camera_recorder.py --out $C_SHARED/$WREC --depth > /dev/null 2>&1"
        fi
        python -c "import sys; from scripts.sim_explore import Nav2; sys.exit(Nav2.go(None, *map(float, sys.argv[1:4]), float(sys.argv[4])))" \
            $GP "${NAV2_GOAL_TIMEOUT:-240}" || RC=$?
        if [[ -n $WREC ]]; then
            docker exec "$CONTAINER" pkill -INT -f "[s]im_camera_recorder.py --out $C_SHARED/$WREC" || true
            sleep 2; RECS+=("$SHARED/$WREC"); send_recordings "$SHARED/$WREC"
        fi
        local DT; DT=$(python -c "import time,sys; print(f'{time.time()-float(sys.argv[1]):.1f}')" "$T0")
        echo "   nav2 walk: exit $RC in $DT s"
        [[ $RC -eq 0 ]] && return 0
        [[ $SEARCH -gt 1 ]] || exit $RC
        if face_target "$NP" "" 2.5; then
            echo "Nav2 did not get there (exit $RC), but the target is within 2.5 m: turned to it, looking from here"; return 98
        fi
        # a goal Nav2 worked at for its whole timeout is not retried: the same goal again cost another
        # timeout (room_0 test R1_vase, 2026-12-09: 259 s + 311 s to one goal it never reached)
        if [[ $RC -eq 4 ]]; then     # nav2_goal.py: no progress (pushed against something); the same goal again won't help
            echo "Nav2 made no progress (exit 4); not the same goal again"; return 97
        fi
        if python -c "import sys; sys.exit(float(sys.argv[1]) < 0.9 * float(sys.argv[2]))" "$DT" "${NAV2_GOAL_TIMEOUT:-240}"; then
            echo "Nav2 did not get there in its timeout (exit $RC); not the same goal again"; return 97
        fi
        echo "Nav2 did not get there (exit $RC); looking from here"; return 99
    fi

    echo "== 4/4 Go2 follows $NP"
    cp "$NP" "$SHARED/"
    docker exec $TTY "$CONTAINER" bash -lc \
      "source /opt/ros/humble/setup.bash; /usr/bin/python3 -u /home/ubuntu/isaac-go2-ros2/waypoint_follower.py \
       --plan $C_SHARED/$(basename "$NP") --alignment $C_SHARED/$(basename "$ALIGN") ${FOLLOWER_ARGS[*]:-} ${STOP_ARGS[*]:-}" \
      || { RC=$?; [[ $SEARCH -gt 1 ]] || exit $RC; echo "follower stopped early (exit $RC); looking from here"; return 99; }
    return 0
}

if [[ -n $NAV2 ]]; then
    NAV2_RUN=task_${ROOM}_$(date +%Y%m%d_%H%M%S)
    echo "== Nav2: map from the scene graph, starting the servers"
    python scripts/nav2_task_start.py "$NAV2_RUN" "$SG" "$SCENE_DIR" "$REPLICA" "${NAV2_GRID:-}" || { echo "Nav2 did not come up"; exit 1; }
    export NAV2_MAP_YAML=$SHARED/${NAV2_RUN}_nav2/map.yaml   # Nav2.go walks the robot out first when it stands too close to something
    trap 'python -c "from scripts.sim_explore import Nav2; Nav2.stop(None)" > /dev/null 2>&1 || true' EXIT
fi
if [[ -n $DYNAMIC ]]; then
    # change detection kept loaded for the whole search (~50 s startup, overlapping the first walk);
    # SEARCH_NO_SERVER=1: a fresh run_covis_live.py per place on every recording so far
    SRV=$SHARED/$DYN_RUN/covis; mkdir -p "$SRV"
    if [[ -z ${SEARCH_NO_SERVER:-} ]]; then
        # its own GPU (SEARCH_SERVER_GPU, default the run's): with the verifier's models on one 16 GB card it ran out of memory
        # SEARCH_DETECT_GPU: the GPU of its detection windows (YOLOE-26x + CLIP did not fit beside the server;
        # without CLIP it does: SEARCH_DETECT_GPU=<server's GPU>, no SEARCH_EMBED_GPU)
        # SEARCH_EMBED_GPU: the windows' CLIP on its own GPU (with YOLOE on one GPU each slowed the other ~2x); YOLOE
        # alone (~1.2 GB) then fits beside the server: SEARCH_DETECT_GPU=<server's GPU> SEARCH_EMBED_GPU=<another>
        SRV_GPU=${SEARCH_SERVER_GPU:-${CUDA_VISIBLE_DEVICES:-0}}
        # SEARCH_SERVER_CONFIG: the server's own config (its detection windows' detector and naming), default SEARCH_CONFIG
        CUDA_VISIBLE_DEVICES=$SRV_GPU python dynamic_updates/covis_gate/online/covis_server.py \
            --config "${SEARCH_SERVER_CONFIG:-${SEARCH_CONFIG:-configs/pipeline.yaml}}" \
            --memory "$(basename "$SG0" .pkl)" --memory_data "$SCENE" --dir "$SRV" --set ${SEARCH_SERVER_SET:-novel_trigger_frames=3 novel_trigger_voxels=60 detect_max_windows=8 detect_min_name_score=0.05} \
            ${SEARCH_DETECT_GPU:+detect_gpu=$SEARCH_DETECT_GPU} ${SEARCH_EMBED_GPU:+embed_gpu=$SEARCH_EMBED_GPU} \
            > "$SRV/stdout.log" 2>&1 &
        SRV_PID=$!
        echo "change detection server starting (pid $SRV_PID, log $SRV/server.log)"
        trap 'touch "$SRV/stop"; sleep 3; kill $SRV_PID 2> /dev/null || true; python -c "from scripts.sim_explore import Nav2; Nav2.stop(None)" > /dev/null 2>&1 || true' EXIT
    fi
fi

# A*: NAV_OCC_THRESHOLD map points per 5 cm cell make it occupied (the config's 100 drops stools, low
# tables, baskets); obstacles the camera saw during this search's look-arounds are added on top.
read -r -a OBSTACLES <<< "${SEARCH_OBSTACLES:-}"   # resume: earlier look-arounds' .npy files
# Search mode maps low furniture (threshold 20, look-around depth), so the 0.4 m
# inflation of the config would close most gaps; 0.35 m still leaves the Go2 room to turn.
# With --nav2, A* only picks the stop point (Nav2 checks the real footprint): 0.25 m keeps the gaps open.
[[ -n $NAV2 ]] && NAV_AVOID_RADIUS=${NAV_AVOID_RADIUS:-0.25}
nav_args() { NAV_ARGS=(--occ_threshold "${NAV_OCC_THRESHOLD:-20}" --occ_avoid_radius "${NAV_AVOID_RADIUS:-0.35}"); [[ ${#OBSTACLES[@]} -eq 0 ]] || NAV_ARGS+=(--extra_obstacles "${OBSTACLES[@]}"); }
nav_args
if [[ $SEARCH -gt 1 ]]; then
    # a Replica scan sometimes renders flat grey after a sim (re)start; verification is blind then
    CHK=camcheck_$(date +%Y%m%d_%H%M%S); mkdir -p "$SHARED/$CHK"; cp "$REPO/scripts/sim_camera_recorder.py" "$SHARED/"
    docker exec "$CONTAINER" bash -lc "source /opt/ros/humble/setup.bash; timeout -s INT 6 \
       /usr/bin/python3 -u $C_SHARED/sim_camera_recorder.py --out $C_SHARED/$CHK" > /dev/null 2>&1 || true
    STD=$(python -c "
import sys, numpy as np; from PIL import Image; from pathlib import Path
f = sorted(Path(sys.argv[1]).glob('*.jpg'))
print(f'{np.asarray(Image.open(f[-1]).convert(\"L\"), dtype=float).std():.1f}' if f else 0)" "$SHARED/$CHK/frames")
    docker exec -u root "$CONTAINER" rm -rf "$C_SHARED/$CHK" || true
    python -c "import sys; sys.exit(float(sys.argv[1]) < 8)" "$STD" \
        || { echo "camera image is flat (pixel std $STD): the sim renders grey; restart it (docker restart $CONTAINER)"; exit 6; }
    echo "camera ok (pixel std $STD)"
fi

# the appeared regions not searched yet, "x,y,z;x,y,z" (REGIONS: "id x,y,z" each, from the task plan)
regions_left() {
    local R OUT=""
    for R in ${REGIONS[@]+"${REGIONS[@]}"}; do
        [[ " ${SEARCHED[*]:-} " == *" ${R%% *} "* ]] || OUT+="${OUT:+;}${R#* }"
    done
    echo "$OUT"
}

# the other appeared regions within 0.3 m of region $1: one thing can give two (the bird figurine did, 11 cm apart, and
# took two of a search's five places, h3cL1 2026-12-30)
same_place() {
    local R P=""
    for R in ${REGIONS[@]+"${REGIONS[@]}"}; do [[ ${R%% *} != "$1" ]] || P=${R#* }; done
    [[ -n $P ]] || return 0
    for R in "${REGIONS[@]}"; do
        [[ ${R%% *} == "$1" ]] || ! awk -F'[, ]' '{exit !(($1-$4)^2 + ($2-$5)^2 + ($3-$6)^2 < 0.09)}' <<< "$P ${R#* }" || echo "${R%% *}"
    done
}

# whether "x,y,z" is within 0.5 m of a deferred find: each place is gone back to once
near_deferred() {
    local R
    for R in ${DEFERRED[@]+"${DEFERRED[@]}"}; do
        awk -F'[, ]' '{exit !(($1-$4)^2 + ($2-$5)^2 < 0.25)}' <<< "$1 $R" && return 0
    done
    return 1
}

# Record a look (turning SPIN deg, or standing SEARCH_LOOK_S s when 0) and run verify_target.py
# on it. Sets LOOK (the recording) and VRC (0 found, 3 not found, else an error).
look_and_verify() {
    local SPIN=$1 LOOK_ARGS LOOK_T
    LOOK=search_${ROOM}_$(date +%Y%m%d_%H%M%S)_$ATTEMPT
    mkdir -p "$SHARED/$LOOK"
    cp "$REPO/scripts/sim_camera_recorder.py" "$SHARED/"
    if [[ $SPIN == 0 ]]; then LOOK_ARGS="--depth"; LOOK_T=${SEARCH_LOOK_S:-10}; else LOOK_ARGS="--depth --spin_deg $SPIN"; LOOK_T=${SEARCH_LOOK_MAX_S:-120}; fi
    if [[ $SPIN != 0 && -n $NAV2 && ${SEARCH_STEP_LOOK:-1} != 0 ]]; then
        # SPIN/90 steps of 90 deg, each a closed-loop turn on the odometry (scripts/sim_turn.py), with
        # the escape check first (a free 360 deg spin drifted ~0.9 m into the coffee table; Nav2
        # heading goals flip-flopped once the turn's own drift left the 0.3 m goal tolerance)
        echo "   looking (turn $SPIN deg, 90 deg steps)"
        cp "$REPO/scripts/sim_turn.py" "$SHARED/"
        docker exec -d "$CONTAINER" bash -lc "source /opt/ros/humble/setup.bash; timeout -s INT 600 \
           /usr/bin/python3 -u $C_SHARED/sim_camera_recorder.py --out $C_SHARED/$LOOK --depth > $C_SHARED/$LOOK/recorder.log 2>&1"
        sleep 3
        python - "$SPIN" <<'EOF' || true
import math, sys
from scripts.sim_explore import robot_pose, turn_to
_, _, _, yaw = robot_pose()
n = max(1, math.ceil(float(sys.argv[1]) / 90))
may_move = True         # to a spot with more room, once per look
for k in range(1, n + 1):
    rc, moved = turn_to(yaw + k * math.radians(float(sys.argv[1])) / n, may_move)
    may_move = may_move and not moved
    if rc:      # no way round (room_0 test M3_plant, 2026-12-09: 10 min of blocked turns at one place)
        print(f"   turn {k}/{n} blocked: stopping the look here: only what was in view counts as seen")
        break
EOF
        sleep 2
        docker exec "$CONTAINER" pkill -INT -f "[s]im_camera_recorder.py --out $C_SHARED/$LOOK" || true
        sleep 2
    else
        echo "   looking ($([[ $SPIN == 0 ]] && echo "$LOOK_T s, standing" || echo "turn $SPIN deg"))"
        docker exec "$CONTAINER" bash -lc "source /opt/ros/humble/setup.bash; timeout -s INT $LOOK_T \
           /usr/bin/python3 -u $C_SHARED/sim_camera_recorder.py --out $C_SHARED/$LOOK $LOOK_ARGS" > "$SHARED/$LOOK/recorder.log" 2>&1 || true
    fi
    set +e
    # the memory the run started from: it holds the target instance's embedding (an update may have removed it)
    python scripts/verify_target.py --frames_dir "$SHARED/$LOOK/frames" --target "$TARGET" --scene_graph "$SG0" \
        --max_frames "$([[ $SPIN == 0 ]] && echo 16 || echo "${SEARCH_LOOK_FRAMES:-32}")" \
        --alignment "$ALIGN" --out_json "$SHARED/$LOOK/verify.json" --obstacles_out "$OBST_DIR/$LOOK.npy" \
        --target_nodes ${TARGET_NODES[@]+"${TARGET_NODES[@]}"} --searched "${SEARCHED[@]:-}" --rejected="$(IFS=';'; echo "${REJECTED[*]:-}")" \
        --seen_at="$SEEN_AT" --check_place="${2:-}" ${GUESSED:+--guessed} --regions="$(regions_left)" ${SEARCH_REGION_PROB:+--region_prob "$SEARCH_REGION_PROB"} \
        ${SEARCH_SECOND_MODEL:+--second_model "$SEARCH_SECOND_MODEL"} \
        $([[ $ATTEMPT -lt $SEARCH ]] || echo --accept_anywhere) > /dev/null
    VRC=$?
    set -e
    # seen, but away from the places that changed, which come first: kept for when they are done
    local D; D=$(python -c "import json,sys; print(','.join(map(str, json.load(open(sys.argv[1])).get('deferred_xyz', []))))" "$SHARED/$LOOK/verify.json" 2> /dev/null || true)
    [[ -z $D ]] || { echo "   \"$TARGET\" may be at map $D, but nothing appeared there: the places that changed first"
                         near_deferred "$D" || DEFERRED+=("$D"); }
    [[ -f $OBST_DIR/$LOOK.npy ]] && OBSTACLES+=("$OBST_DIR/$LOOK.npy") && nav_args
    [[ -z $DYNAMIC ]] || { RECS+=("$SHARED/$LOOK"); PENDING+=("$SHARED/$LOOK"); }
    # depth is ~1 MB a frame and the root disk is small: keep it only when asked (files are the container's)
    [[ -n ${KEEP_DEPTH:-} ]] || docker exec -u root "$CONTAINER" rm -rf "$C_SHARED/$LOOK/depth" || true
}

# --dynamic: recordings with depth are ~1 MB a frame and the root disk is small (a search filled it):
# once the change detection has them (data/raw copy), move them to SEARCH_ARCHIVE (default: next to the raw data)
archive_recordings() {
    local A=${SEARCH_ARCHIVE:-${SEARCH_RAW_ROOT:-$REPO/data/raw}/../search_recordings} D
    mkdir -p "$A"
    for D in "$@"; do
        [[ -d $D ]] || continue
        cp -r "$D" "$A/" && docker exec -u root "$CONTAINER" rm -rf "$C_SHARED/$(basename "$D")" || true
    done
}

# --dynamic: a walk's recording goes to the change detection server right away (pose_only and the
# engine run while the robot looks around); ordered: each waits for the one before
send_recordings() {
    [[ -n ${SRV_PID:-} ]] || return 0
    NSENT=$((NSENT + 1))
    local PREV=""; [[ ${#ING_PIDS[@]} -eq 0 ]] || PREV=${ING_PIDS[-1]}
    ( [[ -z $PREV ]] || while kill -0 "$PREV" 2> /dev/null; do sleep 1; done
      CUDA_VISIBLE_DEVICES=$SRV_GPU python scripts/search_memory.py --config "${SEARCH_CONFIG:-configs/pipeline.yaml}" --memory "$SCENE" --server "$SRV" \
        --target "${TARGET:-none}" --recordings "$@" --name "${SCENE}_${DYN_RUN}_s$NSENT" --ingest_only \
        --out_json "$SHARED/$DYN_RUN/send_$NSENT.json" > /dev/null 2>&1 ) &
    ING_PIDS+=($!)
}

# --dynamic: change detection on everything recorded so far, against the memory; plan on the
# result from now on, and when it saw the target somewhere new, make that the next place
memory_update() {
    local NAME=${SCENE}_${DYN_RUN}_$ATTEMPT UJ T0 P URC
    UJ=$SHARED/$DYN_RUN/update_$ATTEMPT.json; mkdir -p "$SHARED/$DYN_RUN"
    T0=$(date +%s)
    set +e
    if [[ -n ${SRV_PID:-} ]]; then
        echo "== memory update: change detection server, ${#PENDING[@]} new recordings (+ walks sent earlier)"
        for P in ${ING_PIDS[@]+"${ING_PIDS[@]}"}; do wait "$P"; done; ING_PIDS=()
        CUDA_VISIBLE_DEVICES=$SRV_GPU python scripts/search_memory.py --config "${SEARCH_CONFIG:-configs/pipeline.yaml}" --memory "$SCENE" --server "$SRV" \
            --target "$TARGET" --target_nodes ${TARGET_NODES[@]+"${TARGET_NODES[@]}"} --recordings ${PENDING[@]+"${PENDING[@]}"} --name "$NAME" --out_json "$UJ" | tail -1
        URC=${PIPESTATUS[0]}; PENDING=()
    else
        echo "== memory update: change detection on ${#RECS[@]} recordings"
        python scripts/search_memory.py --config "${SEARCH_CONFIG:-configs/pipeline.yaml}" --memory "$SCENE" \
            --target "$TARGET" --target_nodes ${TARGET_NODES[@]+"${TARGET_NODES[@]}"} --recordings "${RECS[@]}" --name "$NAME" --out_json "$UJ" | tail -1
        URC=${PIPESTATUS[0]}
    fi
    set -e
    echo "   memory update: exit $URC in $(( $(date +%s) - T0 )) s"
    # (the server keeps what it was sent; without it every update needs all recordings again)
    [[ $URC -ne 0 || -z ${SRV_PID:-} ]] || { archive_recordings "${RECS[@]}"; RECS=(); }
    [[ $URC -eq 0 ]] || return 0
    SEEN_AT=$(python -c "
import json,sys; u=json.load(open(sys.argv[1]))
print(';'.join(','.join(f'{v:.3f}' for v in c[:3]) for c in list(u.get('moved_to',{}).values())+list(u.get('target_added',{}).values())))" "$UJ")
    SG=outputs/scene_graphs/$NAME.pkl; ROOM=$NAME
    DYN_GOAL=$(python - "$UJ" "${REJECTED[@]:-}" <<'EOF'
import json, sys, numpy as np
u = json.load(open(sys.argv[1]))
rej = [np.array(x.split(","), float) for x in sys.argv[2:] if x]
cands = list(u.get("moved_to", {}).values()) + list(u.get("target_added", {}).values())
for c in cands:
    if not any(np.linalg.norm(np.asarray(c[:2]) - r[:2]) < 0.5 for r in rej):
        print(" ".join(f"{v:.3f}" for v in c[:3])); break
EOF
)
    python -c "
import json,sys; u=json.load(open(sys.argv[1]))
print('   memory now: removed', u['removed'], '| moved', list(u['moved']), '| added', u['added'])
print('   target', u['target'], ':', u['memory_instances'], '| moved_to', u['moved_to'], '| new', u['target_added'])" "$UJ" || true
    [[ -z $DYN_GOAL ]] || echo "   the memory update saw the \"$TARGET\" at map $DYN_GOAL: going there next"
}

# --dynamic, on success: move the target's node in the memory to where it was found, save it
# as <scene>_latest.pkl (the next run starts from it)
write_back() {
    # on top of the last memory update ($SG: the room's other changes kept), else the memory the run started from
    [[ $SG != "$SG0" ]] && python scripts/memory_write_back.py "$SG" "outputs/scene_graphs/${SCENE}_latest.pkl" "$TARGET" "$1" "$2" "$SG0" \
        || python scripts/memory_write_back.py "$SG0" "outputs/scene_graphs/${SCENE}_latest.pkl" "$TARGET" "$1" "$2"
}

# the memory node, other than the target's own, already at where the search placed the target: "node class dist",
# or empty. Within SEARCH_TAKEN_M (0.3) m in xy, of the target's class or of a target node's class (the memory may
# call the pot a "vase"). room_0 chain C, 2026-12-19: C2 took the gold vase (vase_0, 0.17 m away) for the white pot,
# and its write-back put the pot's node on the gold vase.
taken_by() {
    python - "${SG%.pkl}.json" "$TARGET" "$1" ${TARGET_NODES[@]+"${TARGET_NODES[@]}"} <<'EOF'
import json, math, sys
tree = json.load(open(sys.argv[1]))
target, xyz, own = sys.argv[2].strip().lower(), [float(v) for v in sys.argv[3].split()], set(sys.argv[4:])
nodes = []
def walk(n):
    if isinstance(n, dict):
        if "node_id" in n and n.get("centroid") is not None:
            nodes.append(n)
        for v in n.values():
            walk(v)
    elif isinstance(n, list):
        for v in n:
            walk(v)
walk(tree)
# a target node may be missing from the tree (a "missing object"): its id names its class ("vase_1")
classes = {target} | {i.rsplit("_", 1)[0].lower() for i in own}
lim = float(__import__("os").environ.get("SEARCH_TAKEN_M", "0.3"))
own_xy = [n["centroid"][:2] for n in nodes if n["node_id"] in own]
best = None
for n in nodes:
    if n["node_id"] in own or str(n.get("node_class", "")).lower() not in classes:
        continue
    if any(math.hypot(n["centroid"][0] - c[0], n["centroid"][1] - c[1]) <= lim for c in own_xy):
        continue        # beside a target node: a duplicate of it, not another object
    d = math.hypot(n["centroid"][0] - xyz[0], n["centroid"][1] - xyz[1])
    if d <= lim and (best is None or d < best[2]):
        best = (n["node_id"], n.get("node_class"), d)
if best:
    print(f"{best[0]} {best[1]} {best[2]:.2f}")
EOF
}

# the target's memory node when there is exactly one ("a stool" may be either of two: then the write-back
# takes the nearest of the class)
one_target() { [[ ${#TARGET_NODES[@]} -ne 1 ]] || echo "${TARGET_NODES[0]}"; }

# the first candidate of a look's verify.json not within 0.5 m of a rejected one or one tried from this place: "x y z|why", or empty
next_candidate() {
    python - "$1" "${REJECTED[@]:-}" "${TRIED[@]:-}" <<'EOF'
import json, sys
import numpy as np
v = json.load(open(sys.argv[1]))
rej = [np.array(x.split(","), float) for x in sys.argv[2:] if x]
cands = v.get("candidates") or ([{"xyz": v["candidate_xyz"], "why": v.get("candidate_why", "")}] if v.get("candidate_xyz") else [])
for c in cands:
    if not any(np.linalg.norm(np.array(c["xyz"][:2]) - r[:2]) < 0.5 for r in rej):
        print(" ".join(map(str, c["xyz"])) + "|" + c["why"]); break
EOF
}

# --dynamic, every memory place searched: explore the room and check its frames for the target
explore_fallback() {
    echo "== every place in memory searched: exploring the room (up to ${SEARCH_EXPLORE_ROUNDS:-6} rounds)"
    local OUT=$SHARED/$DYN_RUN/explore N XYZ MARK=$SHARED/$DYN_RUN/explore_start
    mkdir -p "$SHARED/$DYN_RUN"; touch "$MARK"
    python -c "from scripts.sim_explore import Nav2; Nav2.stop(None)" > /dev/null 2>&1 || true
    python scripts/sim_explore.py --nav2 --keep_depth --max_rounds "${SEARCH_EXPLORE_ROUNDS:-6}" --out_dir "$OUT" | tail -3 || true
    python scripts/nav2_task_start.py "$NAV2_RUN" "$SG" "$SCENE_DIR" "$REPLICA" "${NAV2_GRID:-}" > /dev/null \
        || { echo "Nav2 did not come back up"; return 1; }
    # every 2nd frame with depth (every 10th frame, ~1 s of wall time apart; a look-around's 16 evenly
    # spread frames would miss an object passed once) of this exploration, as one recording, so a
    # single verify_target call checks them and can place the target (frames.csv, depth, camera.json)
    local ALL=$SHARED/$DYN_RUN/explore_all
    N=$(python - "$ALL" $(find "$SHARED" -maxdepth 1 -name 'explore_*_[0-9][0-9]*' -newer "$MARK" -type d | sort) <<'EOF'
import csv, os, shutil, sys
from pathlib import Path
out, dirs = Path(sys.argv[1]), [Path(d) for d in sys.argv[2:]]
for sub in ("frames", "depth"):
    (out / sub).mkdir(parents=True, exist_ok=True)
rows, n = [], 0
for d in dirs:
    if not (d / "frames.csv").exists():
        continue
    if (d / "camera.json").exists():
        shutil.copy(d / "camera.json", out / "camera.json")
    with_depth = [r for r in csv.DictReader(open(d / "frames.csv")) if (d / "depth" / f"{int(r['frame']):06d}.png").exists()]
    for r in with_depth[::2]:
        name = f"{int(r['frame']):06d}"
        os.symlink(d / "frames" / f"{name}.jpg", out / "frames" / f"{n:06d}.jpg")
        os.symlink(d / "depth" / f"{name}.png", out / "depth" / f"{n:06d}.png")
        rows.append({**r, "frame": n}); n += 1
if rows:
    with open(out / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(n)
EOF
)
    local ALLF=$ALL/frames
    # every frame took 26 min for 763 (dyn5, 2026-12-07); SEARCH_EXPLORE_FRAMES evenly spread ones see the room as well
    local NCHK=$(( N < ${SEARCH_EXPLORE_FRAMES:-160} ? N : ${SEARCH_EXPLORE_FRAMES:-160} ))
    echo "   checking $NCHK of $N exploration frames for the \"$TARGET\""
    python scripts/verify_target.py --frames_dir "$ALLF" --target "$TARGET" --scene_graph "$SG0" --max_frames "$NCHK" \
        --alignment "$ALIGN" --target_nodes ${TARGET_NODES[@]+"${TARGET_NODES[@]}"} --seen_at="$SEEN_AT" \
        ${GUESSED:+--guessed} ${SEARCH_REGION_PROB:+--region_prob "$SEARCH_REGION_PROB"} ${SEARCH_SECOND_MODEL:+--second_model "$SEARCH_SECOND_MODEL"} \
        --out_json "$SHARED/$DYN_RUN/explore_verify.json" > /dev/null 2>&1 || true
    XYZ=$(python -c "import json,sys; print(' '.join(map(str, json.load(open(sys.argv[1])).get('target_xyz', []))))" \
          "$SHARED/$DYN_RUN/explore_verify.json" 2>/dev/null || true)
    # the exploration's recordings (with depth) to the change detection as well: new geometry it saw
    # (the moved target among it) gets the detector, and the memory gets the room's other changes
    local EDIRS   # (after the frame check: the update moves recordings to the HDD)
    mapfile -t EDIRS < <(find "$SHARED" -maxdepth 1 -name 'explore_*_[0-9][0-9]*' -newer "$MARK" -type d | sort)
    if [[ -n ${SRV_PID:-} && ${#EDIRS[@]} -gt 0 ]]; then
        PENDING+=("${EDIRS[@]}"); RECS+=("${EDIRS[@]}")
        ATTEMPT=$((ATTEMPT + 1)); memory_update
    fi
    # a sighting the frame check was not sure of (from far away, or in one frame) is a place to look at too
    [[ -n $XYZ || -n $DYN_GOAL ]] || DYN_GOAL=$(next_candidate "$SHARED/$DYN_RUN/explore_verify.json" 2> /dev/null | cut -d'|' -f1) || true
    if [[ -z $XYZ && -n $DYN_GOAL ]]; then
        # the frames did not show it, the change detection saw a new instance: look there
        echo "   the \"$TARGET\" may be at map $DYN_GOAL: looking there"
        GOAL_ARGS=(--goal_xyz $DYN_GOAL); STOP_ARGS=(--stop_distance "${SEARCH_CONFIRM_DIST:-1.5}")
        if walk_to; then
            STOP_ARGS=(); look_and_verify 0
            [[ $VRC -ne 0 ]] || XYZ=$(python -c "import json,sys; print(' '.join(map(str, json.load(open(sys.argv[1])).get('target_xyz', []))))" "$SHARED/$LOOK/verify.json")
        fi
        STOP_ARGS=()
    fi
    [[ -n $XYZ ]] || return 1
    echo "FOUND \"$TARGET\" while exploring at map $XYZ"
    GOAL_ARGS=(--goal_xyz $XYZ); walk_to || true
    write_back "$(one_target)" "$XYZ"
    return 0
}

TTY=$([[ -t 0 ]] && echo -it || echo -i)
REJECTED=() TRIED=() SEEN_AT="" STOP_ARGS=() TARGET_NODES=()     # TARGET_NODES: the memory nodes that are the target itself
GUESSED="" REGIONS=() DEFERRED=()    # GUESSED: none of them has its name; DEFERRED: finds away from the regions, "x,y,z"
# SEARCH_REGION_VIEWS=<processed visit the appeared regions come from>: its pictures of them, compared with the target's
# name, order the regions (planner) and name a best guess once all of them were searched without a find
export TASK_REGION_SCORES=""
if [[ -n ${SEARCH_REGION_VIEWS:-} && ${TASK_HYPOTHESES:-0} == 1 && -n $TARGET ]]; then
    TASK_REGION_SCORES=$OBST_DIR/region_scores_$$.json
    python -m task_planning.region_pictures --scene_graph "$SG" --dataset_dir "$SEARCH_REGION_VIEWS" --target "$TARGET" \
        ${SEARCH_SECOND_MODEL:+--model "$SEARCH_SECOND_MODEL"} --out "$TASK_REGION_SCORES" || echo "no pictures of the regions: ordered without them"
fi
# "id x y z" of the region whose pictures look most like the target, when one does
best_guess() {
    [[ -s ${TASK_REGION_SCORES:-} && -n $GUESSED && $# -gt 0 ]] || return 0
    python - "$TASK_REGION_SCORES" "$@" <<'EOF'
import json, sys
from task_planning.hypothesis_memory import LOOKS_LIKE
s, at = json.load(open(sys.argv[1])), dict(r.split(" ", 1) for r in sys.argv[2:])
k = max(at, key=lambda i: s.get(i, 0.0))
if s.get(k, 0.0) >= LOOKS_LIKE:
    print(k, at[k].replace(",", " "))
EOF
}
ALL_REGIONS=()      # as REGIONS, from the first plan: later plans leave the searched ones out

for (( ATTEMPT=1; ATTEMPT<=SEARCH; ATTEMPT++ )); do
[[ $SEARCH -gt 1 ]] && echo "######## place $ATTEMPT/$SEARCH (searched: ${SEARCHED[*]:-none})"

GOAL_ARGS=()
if [[ -n ${DYN_GOAL:-} ]]; then
    echo "== 1/4 goal: where the memory update saw the \"$TARGET\" ($DYN_GOAL)"
    GOAL_ARGS=(--goal_xyz $DYN_GOAL); NODE="seen:$TARGET"; NODE_CLASS=$TARGET; DYN_GOAL=""
elif [[ ${#DEFERRED[@]} -gt 0 && ( -z $(regions_left) || $ATTEMPT -eq $SEARCH ) ]]; then
    echo "== 1/4 goal: where the \"$TARGET\" was seen earlier (${DEFERRED[0]})"
    GOAL_ARGS=(--goal_xyz ${DEFERRED[0]//,/ }); NODE="seen:$TARGET"; NODE_CLASS=$TARGET; DEFERRED=("${DEFERRED[@]:1}")
elif [[ -n $GOAL_ID && $ATTEMPT -eq 1 ]]; then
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
    ROBOT_XY=()     # the belief-search baseline and the appeared regions weigh places by their distance from here
    if [[ ${TASK_BELIEF:-0} == 1 || ${TASK_HYPOTHESES:-0} == 1 ]]; then
        read -r BX BY _ <<< "$(docker exec "$CONTAINER" bash -lc "source /opt/ros/humble/setup.bash; \
          timeout 20 /usr/bin/python3 /home/ubuntu/isaac-go2-ros2/waypoint_follower.py --print_pose 2>/dev/null" | tail -1)"
        read -r MX MY _ <<< "$(python -m navigation.sim_alignment --scene_dir "$SCENE_DIR" --replica_scene "$REPLICA" \
            --manifest "$MANIFEST" --out "$ALIGN" --sim_to_map "$BX" "$BY")"
        [[ -z ${MY:-} ]] || ROBOT_XY=(--robot_xy "$MX" "$MY")
    fi
    python scripts/run_task_planning.py --scene_graph "$SG" --command "$CMD" ${ROBOT_XY[@]+"${ROBOT_XY[@]}"} \
        ${SEARCHED[@]:+--searched "${SEARCHED[@]}"} | tail -3
    RC=${PIPESTATUS[0]}
    set -e
    if [[ $RC -eq 0 ]]; then
        TP=$(newest outputs/task_plans/${ROOM}_*.json)
        GOAL_ARGS=(--task_plan "$TP")
        NODE=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['receptacle_id'])" "$TP")
        NODE_CLASS=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['receptacle_class'])" "$TP")
        mapfile -t REGIONS < <(python -c "import json,sys; [print(k, ','.join(map(str, c))) for k, c in json.load(open(sys.argv[1])).get('regions', {}).items()]" "$TP")
        [[ ${#ALL_REGIONS[@]} -gt 0 ]] || ALL_REGIONS=(${REGIONS[@]+"${REGIONS[@]}"})
        if [[ $ATTEMPT -eq 1 ]]; then
            GUESSED=$(python -c "import json,sys; print('1' if json.load(open(sys.argv[1])).get('target_guessed') else '')" "$TP")
            mapfile -t TARGET_NODES < <(python -c "import json,sys; [print(i) for i in json.load(open(sys.argv[1])).get('target_ids', [])]" "$TP")
            echo "target in memory: ${TARGET_NODES[*]:-none, $NODE is only a likely place}${GUESSED:+${TARGET_NODES[*]:+ (a guess: none has that name)}}"
        fi
    elif [[ $SEARCH -gt 1 && ${#SEARCHED[@]} -gt 0 ]]; then
        # the planner had no new place (or named a searched one): cover the rest of the memory,
        # nearest unsearched node first (task_planning/object_search.next_place)
        echo "task planning gave no new place (exit $RC); falling back to the nearest unsearched node"
        POSE=$(docker exec "$CONTAINER" bash -lc "source /opt/ros/humble/setup.bash; \
          timeout 20 /usr/bin/python3 /home/ubuntu/isaac-go2-ros2/waypoint_follower.py --print_pose 2>/dev/null" | tail -1)
        read -r SX SY _ <<< "$POSE"
        ROBOT_MAP=$(python -m navigation.sim_alignment --scene_dir "$SCENE_DIR" --replica_scene "$REPLICA" \
            --manifest "$MANIFEST" --out "$ALIGN" --sim_to_map "$SX" "$SY")
        NEXT=$(python - "$SG" $ROBOT_MAP -- "${SEARCHED[@]}" <<'EOF'
import sys
from scene_graph.storage.serializer import load_scene_graph
from task_planning.object_search import next_place
sg, x, y = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
searched = sys.argv[sys.argv.index("--") + 1:]
d = load_scene_graph(sg)
cls = {k: n.node_class for k, n in d["scene_graph"].object_nodes.items()}
c = {k: v for k, v in d.get("node_centroids", {}).items() if v is not None and k in cls}
skip = ["wall", "floor", "ceiling", "window", "curtain", "blind", "blinds", "door", "picture", "projector",
        "light switch", "light bulb", "bulletin board", "mirror", "painting"]
k = next_place(c, searched, (x, y), skip_classes=skip, node_class=cls)
if k:
    print(k); print(" ".join(f"{v:.4f}" for v in c[k])); print(cls[k])
EOF
)
        if [[ -z $NEXT ]]; then
            [[ -n $DYNAMIC ]] && explore_fallback && exit 0
            echo "NOT FOUND: \"$TARGET\" -- every place in memory searched (${SEARCHED[*]})"; exit 4
        fi
        NODE=$(sed -n 1p <<< "$NEXT"); NODE_CLASS=$(sed -n 3p <<< "$NEXT")
        GOAL_ARGS=(--goal_xyz $(sed -n 2p <<< "$NEXT"))
        echo "next place: $NODE ($NODE_CLASS)"
    else
        echo "task planning failed (exit $RC)"; exit $RC
    fi
fi
if [[ $SEARCH -gt 1 && -z $TARGET ]]; then
    TARGET=$NODE_CLASS
    echo "searching for \"$TARGET\" (class of the first place; pass --target if that is a receptacle, not the target)"
fi

RC=0
walk_to || RC=$?     # (walk_to turns set -e back on; || keeps a failure from ending the script)
if [[ $RC -ne 0 ]]; then
    [[ $SEARCH -gt 1 ]] || exit $RC
    echo "$NODE is unreachable; marking it searched"
    SEARCHED+=("$NODE"); continue
fi

[[ $SEARCH -gt 1 ]] || exit 0

echo "== check: is the \"$TARGET\" at $NODE?"
SPIN=${SEARCH_SPIN_DEG:-360}
look_and_verify $SPIN; RC=$VRC
SEEN_JSON=$SHARED/$LOOK/verify.json
if [[ $RC -eq 3 ]]; then
    # the target may be in view but not certain (a name match whose crops did not look like the
    # remembered instance, or a weak detection far away): walk to SEARCH_CONFIRM_DIST m from it,
    # facing it, and look again; up to SEARCH_MAX_CANDIDATES of them, best first
    TRIED=()
    for _ in $(seq 1 "${SEARCH_MAX_CANDIDATES:-2}"); do
        C=$(next_candidate "$SEEN_JSON"); [[ -n $C ]] || break
        CAND=${C%%|*}
        echo "   possible \"$TARGET\" at map $CAND (${C#*|}): looking again from ${SEARCH_CONFIRM_DIST:-1.5} m"
        GOAL_ARGS=(--goal_xyz $CAND)
        STOP_ARGS=(--stop_distance "${SEARCH_CONFIRM_DIST:-1.5}")
        RC2=0; walk_to || RC2=$?
        STOP_ARGS=()
        [[ $RC2 -ne 0 ]] || { look_and_verify 0 "${CAND// /,}"; RC=$VRC; }
        [[ $RC -eq 0 ]] && break
        RC=3; TRIED+=("${CAND// /,}")
        # ruled out only when the camera saw the place: once the robot faced away from it, and the search then
        # ignored the real vase for the rest of the run (room_0, 2026-12-10)
        if [[ $RC2 -eq 0 ]] && python -c "import json,sys; sys.exit(not json.load(open(sys.argv[1])).get('place_in_view', True))" "$SHARED/$LOOK/verify.json"; then
            echo "   not the \"$TARGET\" from there either"; REJECTED+=("${CAND// /,}")
        else
            echo "   that place was not in view: not ruled out"
        fi
    done
fi
if [[ $RC -eq 0 ]]; then
    XYZ=$(python -c "import json,sys; print(' '.join(map(str, json.load(open(sys.argv[1])).get('target_xyz', []))))" "$SHARED/$LOOK/verify.json")
    TAKEN=""; [[ -z $XYZ || ${#TARGET_NODES[@]} -eq 0 ]] || TAKEN=$(taken_by "$XYZ" 2>/dev/null || true)
    if [[ -n $TAKEN ]]; then
        read -r TN TC TD <<< "$TAKEN"
        echo "   the \"$TARGET\" seen at map $XYZ is where $TN ($TC) already is, $TD m away: that object, not the target"
        REJECTED+=("${XYZ// /,}"); RC=3
    fi
fi
if [[ $RC -eq 0 ]]; then
    echo "FOUND \"$TARGET\" from $NODE (place $ATTEMPT) at map ${XYZ:-?}; frames and scores in $SHARED/$LOOK"
    if [[ -n $XYZ ]]; then
        echo "== walking to the \"$TARGET\" itself"
        GOAL_ARGS=(--goal_xyz $XYZ)
        walk_to || echo "could not plan to the found target (exit $?); the robot stays at $NODE"
    fi
    if [[ -n $DYNAMIC ]]; then
        # the room's other changes seen on the way into the memory first (its own update number), then the
        # target onto that memory
        ATTEMPT=$((ATTEMPT + 1)); memory_update
        [[ -z $XYZ ]] || write_back "$(one_target)" "$XYZ"
    fi
    exit 0
fi
[[ $RC -eq 3 ]] || { echo "verify_target.py failed (exit $RC)"; exit $RC; }
SEEN=$(python -c "import json,sys; print(' '.join(json.load(open(sys.argv[1])).get('seen_nodes', [])))" "$SEEN_JSON")
echo "\"$TARGET\" not at $NODE; marking it and the nodes seen from there searched: ${SEEN:-none} ($SHARED/$LOOK/verify.json)"
for n in "$NODE" $SEEN $(same_place "$NODE"); do [[ " ${SEARCHED[*]:-} " == *" $n "* ]] || SEARCHED+=("$n"); done
[[ -z $DYNAMIC ]] || memory_update
if [[ -z $(regions_left) && ${#DEFERRED[@]} -eq 0 && ${#ALL_REGIONS[@]} -gt 0 ]]; then
    read -r GN GX <<< "$(best_guess "${ALL_REGIONS[@]}")" || true
    if [[ -n ${GX:-} ]]; then
        echo "FOUND \"$TARGET\" as a best guess at $GN (place $ATTEMPT) at map $GX; no look confirmed it, its pictures look like one"
        GOAL_ARGS=(--goal_xyz $GX)
        walk_to || echo "could not plan to it (exit $?); the robot stays at $NODE"
        exit 0
    fi
fi
done

[[ -n $DYNAMIC ]] && explore_fallback && exit 0
echo "NOT FOUND: \"$TARGET\" after $SEARCH places (searched: ${SEARCHED[*]})"
exit 4
