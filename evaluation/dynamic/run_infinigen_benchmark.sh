#!/usr/bin/env bash
# Scene-update benchmark on rendered Infinigen dynamic episodes. For every episode folder given that has
# walkthrough_gt.mp4 (rendering finished): memory slice -> memory graph; new slice -> co-visibility update
# and DoVSG baseline; score both against the ground truth (score_infinigen_update.py). Steps already done
# are skipped, so it can be run again after a failure or when more episodes are rendered.
#
#   GPU=2 evaluation/dynamic/run_infinigen_benchmark.sh /mnt/ravindu/rvk_HDD/Ravindu/dynamic_scenes/living_room_s0_ep00*
#   python evaluation/dynamic/summarize_infinigen.py <WORK>/*.json
#
# Large files go to WORK (HDD); data/processed/<name> is a symlink into it.
set -uo pipefail
cd "$(dirname "$0")/../.."
GPU=${GPU:-2}
CFG=${CFG:-configs/pipeline.yaml}
WORK=${WORK:-/mnt/ravindu/rvk_HDD/Ravindu/infinigen_benchmark}
mkdir -p "$WORK"
run() { CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 python "$@"; }

for E in "$@"; do
  ep=$(basename "$E")
  [ -f "$E/walkthrough_gt.mp4" ] || { echo "[$ep] not rendered yet, skipped"; continue; }
  n=${ep/living_room_/lr}                       # living_room_s0_ep001 -> lrs0_ep001
  L="$WORK/$ep"; mkdir -p "$L"
  for s in memory new; do
    [ -f "$WORK/raw/${ep}_$s/source.json" ] || python scripts/prepare_infinigen_episode.py --episode "$E" --slice $s \
        --out "$WORK/raw/${ep}_$s" > "$L/prepare_$s.log" 2>&1
    mkdir -p "$WORK/processed/${n}_$s"
    [ -e "data/processed/${n}_$s" ] || ln -s "$WORK/processed/${n}_$s" "data/processed/${n}_$s"
  done
  for o in covis_observation dovsg_observation; do
    mkdir -p "$WORK/processed/${n}_$o"
    [ -e "data/processed/${n}_$o" ] || ln -s "$WORK/processed/${n}_$o" "data/processed/${n}_$o"
  done
  [ -f "outputs/scene_graphs/${n}_memory.pkl" ] || run scripts/run_static_scene_graph.py --config $CFG \
      --source "$WORK/raw/${ep}_memory" --depth_backend reference --pose_backend reference \
      --scene_name "${n}_memory" > "$L/memory.log" 2>&1 || { echo "[$ep] memory build failed: $L/memory.log"; continue; }
  [ -f "data/processed/${n}_new/metadata.json" ] || run scripts/run_static_scene_graph.py --config $CFG \
      --source "$WORK/raw/${ep}_new" --depth_backend reference --pose_backend reference \
      --scene_name "${n}_new" --pose_only > "$L/new.log" 2>&1 || { echo "[$ep] new slice failed: $L/new.log"; continue; }
  [ -f "outputs/scene_graphs/${n}_covis.pkl" ] || run dynamic_updates/covis_gate/run_covis_update.py --config $CFG \
      --memory "${n}_memory" --dataset_dir "data/processed/${n}_new" --scene_name "${n}_covis" > "$L/covis.log" 2>&1 \
      || echo "[$ep] covis update failed: $L/covis.log"
  [ -f "outputs/scene_graphs/${n}_dovsg.pkl" ] || run scripts/update_scene_graph.py --config $CFG \
      --memory "${n}_memory" --dataset_dir "data/processed/${n}_new" --scene_name "${n}_dovsg" > "$L/dovsg.log" 2>&1 \
      || echo "[$ep] DoVSG update failed: $L/dovsg.log"
  up=(); for m in covis dovsg; do [ -f "outputs/scene_graphs/${n}_$m.pkl" ] && up+=("${n}_$m"); done
  [ ${#up[@]} -gt 0 ] && python evaluation/dynamic/score_infinigen_update.py --episode "$E" --config $CFG \
      --memory "${n}_memory" --updated "${up[@]}" --memory_source "$WORK/raw/${ep}_memory" \
      --out "$WORK/$ep.md" > "$L/score.log" 2>&1 && echo "[$ep] scored: $WORK/$ep.md"
done
