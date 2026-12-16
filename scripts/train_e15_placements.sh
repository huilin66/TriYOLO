#!/usr/bin/env bash
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
#
# E1.5 fusion-placement cells (six modes on the tri-modal YOLO26x graph), 3 seeds on 3 GPUs.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
DATA=${DATA:-$PWD/data/R-LiViT_mdet/data.yaml}
OUT=${OUT:-$PWD/runs/e15_rlivit}

for seed in 0 1 2; do
    CUDA_VISIBLE_DEVICES=${seed} "${PY}" tools/run_e15_pilot.py \
        --seed "${seed}" --modes if ef nif bf nf hf \
        --data "${DATA}" --epochs 200 --close-mosaic 10 --project "${OUT}" &
done
wait
