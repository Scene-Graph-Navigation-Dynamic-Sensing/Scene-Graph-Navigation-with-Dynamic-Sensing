#!/usr/bin/env bash
# Stage 1 on all downloaded 3DSSG scans: train on the rooms outside the test set, test on main's 59 scans.
#   DATA=... RUN=... FEATS=tracker bash relations/run_full.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
PY=${PY:-~/miniconda3/envs/relateanything/bin/python}
SG=${SG:-~/miniconda3/envs/scene_graph/bin/python}
DATA=${DATA:?} RUN=${RUN:?} FEATS=${FEATS:-tracker}
mkdir -p "$RUN"

[ "${SKIP_PREP:-0}" = 1 ] || $SG relations/data/prepare_3rscan.py --out "$DATA" --workers 12
$PY relations/features.py --root "$DATA" --source ra
[ "$FEATS" = ra ] || $PY relations/features.py --root "$DATA" --source "$FEATS"
$PY relations/train.py --root "$DATA" --feats "$FEATS" --out "$RUN" --batch "${BATCH:-8}" --accum "${ACCUM:-4}" \
    --epochs "${EPOCHS:-4}"
$PY relations/predict.py --root "$DATA" --split test --feats "$FEATS" --tag "full_${FEATS}" --head "$RUN/head.pt"
$PY relations/evaluate.py --root "$DATA" --split test --tags original stage1 "full_${FEATS}" \
    --out "$RUN/report_test.md"
