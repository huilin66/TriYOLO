#!/usr/bin/env bash
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
#
# Cross-family sweep: RGB vs RGB+T for six families, then the five cross-family triples.
# YOLO26's triple is trained by scripts/train_e15_placements.sh (BF mode).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
DATA_ROOT=${DATA_ROOT:-$PWD/data/R-LiViT_mdet}
OUT=${OUT:-$PWD/runs}

DUAL_ITEMS=(yolov8x-rgb yolov8x-rgb-t yolov9e-rgb yolov9e-rgb-t yolov10x-rgb yolov10x-rgb-t
            yolo11x-rgb yolo11x-rgb-t yolo12x-rgb yolo12x-rgb-t yolo26x-rgb yolo26x-rgb-t)
TRIPLE_ITEMS=(yolov8x-rgb-t-d yolov9e-rgb-t-d yolov10x-rgb-t-d yolo11x-rgb-t-d yolo12x-rgb-t-d)

for seed in 0 1 2; do
    CUDA_VISIBLE_DEVICES=${seed} "${PY}" tools/run_backbone_sweep.py \
        --seed "${seed}" --items "${DUAL_ITEMS[@]}" \
        --data-root "${DATA_ROOT}" --project "${OUT}/backbone_sweep" &
done
wait

for seed in 0 1 2; do
    CUDA_VISIBLE_DEVICES=${seed} "${PY}" tools/run_backbone_sweep.py \
        --seed "${seed}" --items "${TRIPLE_ITEMS[@]}" \
        --data-root "${DATA_ROOT}" --project "${OUT}/triple_sweep" &
done
wait
