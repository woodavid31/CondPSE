#!/usr/bin/env bash
set -euo pipefail
if [ -n "${CONDA_PREFIX:-}" ]; then
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
fi

python main.py --cfg configs/zinc-GPS+CondPSE.yaml "$@"
python main.py --cfg configs/molhiv-GPS+CondPSE.yaml "$@"
python main.py --cfg configs/molpcba-GPS+CondPSE.yaml "$@"
python main.py --cfg configs/pcqm4mv2-GPS+CondPSE.yaml "$@"
