#!/usr/bin/env bash
# sim_go_to.sh plus a video: records the Go2's onboard camera and pose during
# the run, then writes a side-by-side video (camera | top-down map with the
# plan and the robot's trail) and the run's files to results/sim_runs/<run>/.
#
#   scripts/sim_record_run.sh "go to the stool" replica_room_2_final \
#       --scene_graph results/replica_final/room_2/scene_graph/replica_room_2_final.pkl --stop_distance 0.8
#
# Takes exactly sim_go_to.sh's arguments. KEEP_FRAMES=1 keeps the raw camera
# frames (~100 KB each) next to the video; by default only the video is kept.
set -euo pipefail

CMD=${1:?usage: sim_record_run.sh \"<command>\" [scene] [sim_go_to.sh options]}
SCENE=${2:-synth_stride2_test_v5}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CONTAINER=${ISAAC_CONTAINER:-isaac-go2-ros2}
RUN=${SCENE}_$(date +%Y%m%d_%H%M%S)
REC_HOST=/home/ravindu/dataset/sim_recordings/$RUN      # = /home/ubuntu/dataset/... in the container
REC_C=/home/ubuntu/dataset/sim_recordings/$RUN
OUT=$REPO/results/sim_runs/$RUN
cd "$REPO"                  # --scene_graph and the outputs/ paths in the log are relative to the repo

# created here, not in the container, so this user can clean up the root-owned files in them
mkdir -p "$REC_HOST/frames" "$OUT"
cp "$REPO/scripts/sim_camera_recorder.py" /home/ravindu/dataset/sim_recordings/

stop_recorder() {
    docker exec "$CONTAINER" pkill -INT -f "sim_camera_recorder.py --out $REC_C" 2>/dev/null || true
    for _ in $(seq 1 20); do
        docker exec "$CONTAINER" pgrep -f "sim_camera_recorder.py --out $REC_C" >/dev/null 2>&1 || return 0
        sleep 0.5
    done
}
trap stop_recorder EXIT

echo "== recording onboard camera -> $REC_HOST"
docker exec -d "$CONTAINER" bash -lc "source /opt/ros/humble/setup.bash; /usr/bin/python3 -u \
    /home/ubuntu/dataset/sim_recordings/sim_camera_recorder.py --out $REC_C > $REC_C/recorder.log 2>&1"
n_frames() { { wc -l < "$REC_HOST/frames.csv"; } 2>/dev/null || echo 0; }
for _ in $(seq 1 40); do
    [[ $(n_frames) -gt 3 ]] && break
    sleep 0.5
done
[[ $(n_frames) -gt 3 ]] || { echo "recorder got no frames -- see $REC_HOST/recorder.log"; exit 1; }

set +e
"$REPO/scripts/sim_go_to.sh" "$@" 2>&1 | tee "$OUT/run.log"
RC=${PIPESTATUS[0]}
set -e
sleep 2                     # the robot's final settle
stop_recorder
trap - EXIT
[[ $RC -eq 0 ]] || echo "warning: sim_go_to.sh exited $RC -- making the video of what was recorded"

set +u
source /home/ravindu/miniconda3/etc/profile.d/conda.sh
conda activate scene_graph
set -u
export PYTHONPATH=$REPO:/home/ravindu/SceneGraphNav/external/Scene-Graph-Generation${PYTHONPATH:+:$PYTHONPATH}

SHARED=/home/ravindu/dataset/navigation_plans
NP=$(grep -o "Go2 follows outputs/navigation_plans/[^ ]*\.json" "$OUT/run.log" | tail -1 | sed 's/^Go2 follows //' || true)
SG=$(grep -o -- "--scene_graph [^ ]*" <<< "$*" | awk '{print $2}' || true)
SG=${SG:-outputs/scene_graphs/$SCENE.pkl}
GOAL_ID=$(grep -o -- '--goal_id [^ ]*' <<< "$*" | awk '{print $2}' || true)
ALIGN=$SHARED/${SCENE}_map_to_sim.json
cp "$REC_HOST"/{frames.csv,odom.csv,recorder.log} "$OUT/"
if [[ -n $NP ]]; then
    PLAN=$SHARED/$(basename "$NP")
    cp "$PLAN" "$ALIGN" "$OUT/"
    [[ -f ${PLAN%.json}_executed.csv ]] && cp "${PLAN%.json}_executed.csv" "$OUT/"
    TP=$(grep -o "outputs/task_plans/[^ ]*\.json" "$OUT/run.log" | tail -1 || true)
    [[ -n $TP && -f $TP ]] && cp "$TP" "$OUT/"
    (cd "$REPO" && python scripts/plot_sim_run.py --scene_graph "$SG" --plan "$PLAN" --alignment "$ALIGN" \
        --out "$OUT/planned_vs_walked.png" | tee "$OUT/summary.txt")
    (cd "$REPO" && python scripts/make_sim_video.py --recording "$REC_HOST" --plan "$PLAN" --alignment "$ALIGN" \
        --scene_graph "$SG" --title "$CMD" --goal_label "$GOAL_ID" --out "$OUT/run.mp4")
else
    echo "no navigation plan in the log: no video"
fi

if [[ ${KEEP_FRAMES:-0} == 1 ]]; then
    mv "$REC_HOST/frames" "$OUT/frames"
fi
rm -rf "$REC_HOST"
echo "== saved to $OUT"
ls -la "$OUT"
exit $RC
