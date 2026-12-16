#!/usr/bin/env bash
# E1 of docs/research_plan_unrecognised_changes.md: covis with recognition-free change hypotheses on the Infinigen
# episodes run_infinigen_benchmark.sh already built (memory, new slice, covis). The new-video detections of the
# plain covis run are reused (no second detector pass); the graph comes out the same, plus
# outputs/scene_graphs/<n>_covishyp_hypotheses.json, scored by score_hypotheses.py.
#
#   GPU=1 WORK=/path/to/benchmark bash evaluation/dynamic/run_hypotheses_benchmark.sh <episode dir> ...
#   EXTRA="hyp_link_m=0.06" TAG=covishyp_l6 ...   # a variant: settings, and its own name
#   FORCE=1 ...                                   # run covis again even if <n>_<TAG>_hypotheses.json exists
set -u
cd "$(dirname "$0")/../.."
GPU=${GPU:-0}; CFG=${CFG:-configs/pipeline.yaml}; WORK=${WORK:?set WORK}; TAG=${TAG:-covishyp}; EXTRA=${EXTRA:-}
run() { CUDA_VISIBLE_DEVICES=$GPU python "$@"; }
out=()
for E in "$@"; do
  ep=$(basename "$E"); n=${ep/living_room_/lr}; L="$WORK/$ep"
  [ -f "outputs/scene_graphs/${n}_covis.pkl" ] || { echo "[$ep] no covis run yet, skipped"; continue; }
  if [ -f "outputs/scene_graphs/${n}_covis_observation.pkl" ]; then      # reuse the plain run's detections
    ln -sfn "$(readlink -f data/processed/${n}_covis_observation)" "data/processed/${n}_${TAG}_observation"
    ln -sf "${n}_covis_observation.pkl" "outputs/scene_graphs/${n}_${TAG}_observation.pkl"   # a link, not a copy
    mkdir -p "outputs/covis_gate/${n}_${TAG}/5_observation"
  fi
  [ -f "outputs/scene_graphs/${n}_${TAG}_hypotheses.json" ] && [ -z "${FORCE:-}" ] || \
  run dynamic_updates/covis_gate/run_covis_update.py --config $CFG --memory "${n}_memory" \
      --dataset_dir "data/processed/${n}_new" --scene_name "${n}_${TAG}" --reuse_observation \
      --set hypotheses=true $EXTRA > "$L/${TAG}.log" 2>&1 || { echo "[$ep] covis + hypotheses failed: $L/${TAG}.log"; continue; }
  python evaluation/dynamic/score_hypotheses.py --episode "$E" --config $CFG --memory "${n}_memory" \
      --updated "${n}_${TAG}" --memory_source "$WORK/raw/${ep}_memory" --out "$WORK/${ep}_${TAG}.md" \
      --named_score "$WORK/$ep.json" --named_method "${n}_covis" \
      > "$L/${TAG}_score.log" 2>&1 && { echo "[$ep] scored: $WORK/${ep}_${TAG}.md"; out+=("$WORK/${ep}_${TAG}.json"); } \
      || echo "[$ep] scoring failed: $L/${TAG}_score.log"
done
[ ${#out[@]} -gt 0 ] && python evaluation/dynamic/score_hypotheses.py --summary "${out[@]}" --out "$WORK/${TAG}_summary.md"
