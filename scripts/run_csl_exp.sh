#!/usr/bin/env bash
set -euo pipefail
if [ -n "${CONDA_PREFIX:-}" ]; then
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
fi

python main.py --cfg configs/csl-GIN+CondPSE.yaml "$@"
python main.py --cfg configs/exp-GIN+CondPSE.yaml "$@"
