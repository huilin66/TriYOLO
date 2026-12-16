#!/usr/bin/env bash
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
#
# Frozen-test evaluation of the trained cells, plus the table summaries.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
DATA_ROOT=${DATA_ROOT:-$PWD/data/R-LiViT_mdet}
DEVICE=${DEVICE:-0}

# Table 2: modality ladder (B0-B5) and the E1.5 triple (B7 reuses the BF cell).
"${PY}" tools/eval_test_cells.py --data-root "${DATA_ROOT}" --device "${DEVICE}" \
    --project runs/e2_rlivit --items b0-rgb b1-thermal b2-depth b3-rgb-t b4-rgb-d b5-t-d
"${PY}" tools/eval_test_cells.py --data-root "${DATA_ROOT}" --device "${DEVICE}" \
    --project runs/e15_rlivit --items yolo26x-mm3-bf yolo26x-mm3-ef yolo26x-mm3-hf \
    yolo26x-mm3-if yolo26x-mm3-nf yolo26x-mm3-nif

# Table 3: cross-family RGB / RGB+T / RGB+T+D.
"${PY}" tools/eval_test_cells.py --data-root "${DATA_ROOT}" --device "${DEVICE}" \
    --project runs/backbone_sweep --items yolov8x-rgb yolov8x-rgb-t yolov9e-rgb yolov9e-rgb-t \
    yolov10x-rgb yolov10x-rgb-t yolo11x-rgb yolo11x-rgb-t yolo12x-rgb yolo12x-rgb-t \
    yolo26x-rgb yolo26x-rgb-t
"${PY}" tools/eval_test_cells.py --data-root "${DATA_ROOT}" --device "${DEVICE}" \
    --project runs/triple_sweep --items yolov8x-rgb-t-d yolov9e-rgb-t-d yolov10x-rgb-t-d \
    yolo11x-rgb-t-d yolo12x-rgb-t-d

# A/B/dropout cells.
"${PY}" tools/eval_test_split.py --data "${DATA_ROOT}/data.yaml" --device "${DEVICE}" \
    --project runs/f2_formal

# Summaries.
"${PY}" tools/summarize_e2_baselines.py --project runs/e2_rlivit --e15-project runs/e15_rlivit
"${PY}" tools/summarize_e15_pilot.py --project runs/e15_rlivit
