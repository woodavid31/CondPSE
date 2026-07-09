#!/usr/bin/env bash
set -euo pipefail
if [ -n "${CONDA_PREFIX:-}" ]; then
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
fi

python main.py --cfg configs/pretrain-CondPSE.yaml "$@"

mkdir -p checkpoints
ckpt_path="$(
  find results/pretrain-CondPSE -path '*/ckpt/*.ckpt' -type f -printf '%T@ %p\n' \
    | sort -n \
    | tail -1 \
    | cut -d' ' -f2-
)"

if [ -z "$ckpt_path" ]; then
  echo "No pretraining checkpoint found under results/pretrain-CondPSE" >&2
  exit 1
fi

cp "$ckpt_path" checkpoints/condpse.ckpt
echo "Saved checkpoints/condpse.ckpt"
