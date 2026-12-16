#!/usr/bin/env bash
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
#
# F2 ablation: eight learned fusion operators, dropout, auxiliary supervision and combinations.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
DATA=${DATA:-$PWD/data/R-LiViT_mdet/data.yaml}
OUT=${OUT:-$PWD/runs/f2_formal}

for seed in 0 1 2; do
    CUDA_VISIBLE_DEVICES=${seed} "${PY}" tools/run_f2_formal.py \
        --seed "${seed}" --data "${DATA}" --project "${OUT}" &
done
wait
