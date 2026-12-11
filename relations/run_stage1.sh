#!/usr/bin/env bash
# Stage 1 end to end on elgin: frozen-backbone cache, original-model baseline, fine-tune (room-disjoint
# cross-validation over the prepared scans), evaluation on the same scans.
#   FEATS=tracker  the tracker's DINOv3 (tracking_3d), with a feature adapter in front of the head
#   FEATS=ra       RelateAnything's own fine-tuned DINOv3
#   DATA=/mnt/.../relations_data RUN=/mnt/.../runs/stage1_tracker FEATS=tracker bash relations/run_stage1.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}
PY=${PY:-~/miniconda3/envs/relateanything/bin/python}
DATA=${DATA:?} RUN=${RUN:?} K=${K:-5} FEATS=${FEATS:-tracker}
TAG=stage1_${FEATS}
mkdir -p "$RUN"

[ -f "$DATA/split.json" ] && grep -q folds "$DATA/split.json" || $PY relations/data/folds.py --root "$DATA" --k "$K"
$PY relations/features.py --root "$DATA" --source ra          # the regions (and RelateAnything's map)
[ "$FEATS" = ra ] || $PY relations/features.py --root "$DATA" --source "$FEATS"
# the original model (its own backbone): main's 20-phrase vocabulary (reproduces main's numbers) and ours
$PY relations/predict.py --root "$DATA" --split test --tag original_mainvocab --vocab main
$PY relations/predict.py --root "$DATA" --split test --tag original
for k in $(seq 0 $((K - 1))); do
    $PY relations/train.py --root "$DATA" --feats "$FEATS" --fold "$k" --out "$RUN/fold$k" \
        --batch "${BATCH:-32}" --accum "${ACCUM:-1}"
done
$PY relations/predict.py --root "$DATA" --feats "$FEATS" --tag "$TAG" --cv "$RUN"
$PY relations/evaluate.py --root "$DATA" --split test --tags original "$TAG" --out "$RUN/report_test.md"
