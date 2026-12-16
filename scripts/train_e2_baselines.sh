#!/usr/bin/env bash
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
#
# E2 modality ladder: RGB, T, D, RGB+T, RGB+D and T+D on YOLO26x, 3 seeds on 3 GPUs.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
DATA_ROOT=${DATA_ROOT:-$PWD/data/R-LiViT_mdet}
OUT=${OUT:-$PWD/runs/e2_rlivit}

for seed in 0 1 2; do
    CUDA_VISIBLE_DEVICES=${seed} "${PY}" tools/run_e2_baselines.py \
        --seed "${seed}" --items b0-rgb b1-thermal b2-depth b3-rgb-t b4-rgb-d b5-t-d \
        --data-root "${DATA_ROOT}" --project "${OUT}" &
done
wait
