#!/usr/bin/env bash
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
#
# Sensor-failure evaluation of the A/B/dropout cells (no retraining).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
DATA=${DATA:-$PWD/data/R-LiViT_mdet/data.yaml}
DEVICE=${DEVICE:-0}

"${PY}" tools/eval_degradation.py --data "${DATA}" --device "${DEVICE}" \
    --project runs/f2_formal --conditions clean t0 d0 td0 tn dn tb
