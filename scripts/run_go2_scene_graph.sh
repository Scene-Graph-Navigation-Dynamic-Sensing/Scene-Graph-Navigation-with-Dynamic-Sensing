#!/usr/bin/env bash
# Scene graph for one real Go2 run, with the sim v2 settings (configs/pipeline_go2_v2.yaml).
#   scripts/run_go2_scene_graph.sh explore_7 [config]
# Needs the keyframes in data/raw/go2_<run> (prepare_go2_bag.py output, from the Jetson).
# The recorded map frame is already level, so the gravity re-alignment is skipped.
# Writes outputs/go2_<run>_v2/ and its config next to it. GPU: CUDA_VISIBLE_DEVICES (default 1).
set -euo pipefail
cd "$(dirname "$0")/.."
run=${1:?run name, e.g. explore_7}
base=${2:-configs/pipeline_go2_v2.yaml}
data=data/raw/go2_${run}
[ -d "$data/rgb" ] || { echo "no keyframes in $data" >&2; exit 1; }
out=outputs/go2_${run}_v2
mkdir -p "$out"
cfg=$out/pipeline.yaml
sed -e "s#data/raw/go2_run\"#${data}\"#" -e "s#outputs/go2_run/#${out}/#g" \
    -e "s#data/processed/go2\"#data/processed/go2_${run}\"#" "$base" > "$cfg"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
python scripts/run_static_scene_graph.py --config "$cfg" --skip_gravity_alignment 2>&1 | tee "$out/run.log"
