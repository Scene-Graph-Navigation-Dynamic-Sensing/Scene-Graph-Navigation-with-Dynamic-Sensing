#!/usr/bin/env bash
# Stage 2: 3D cues on top of the full-data stage-1 head, against a control that trains the same
# epochs without them. Both start from the stage-1 head; only the 3D input differs.
#   DATA=... S1=runs/full_tracker RUN=runs/stage2 bash relations/run_stage2.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}
PY=${PY:-~/miniconda3/envs/relateanything/bin/python}
SG=${SG:-~/miniconda3/envs/scene_graph/bin/python}
DATA=${DATA:?} S1=${S1:?} RUN=${RUN:?} FEATS=${FEATS:-tracker} EPOCHS=${EPOCHS:-2} LR=${LR:-5e-5}
mkdir -p "$RUN"

$SG relations/geometry3d.py --root "$DATA" --workers 16
COMMON=(--root "$DATA" --feats "$FEATS" --init "$S1/head.pt" --epochs "$EPOCHS" --lr "$LR" --batch "${BATCH:-8}" --accum "${ACCUM:-4}")
$PY relations/train.py "${COMMON[@]}" --out "$RUN/control"
$PY relations/train.py "${COMMON[@]}" --use3d --out "$RUN/with3d"
$PY relations/predict.py --root "$DATA" --split test --feats "$FEATS" --tag s2_control --head "$RUN/control/head.pt"
$PY relations/predict.py --root "$DATA" --split test --feats "$FEATS" --tag s2_3d --head "$RUN/with3d/head.pt"
$PY relations/evaluate.py --root "$DATA" --split test --tags original "full_${FEATS}" s2_control s2_3d \
    --out "$RUN/report_test.md"
