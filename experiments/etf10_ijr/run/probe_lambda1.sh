#!/usr/bin/env bash
set -euo pipefail

run_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$run_root/TimeDiff"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python="/opt/anaconda3/envs/armd/bin/python"

"$python" -u -B dow10_cond_experiment.py train --data "$run_root/prices_etf10.csv" \
  --out "$run_root/diagnostics/lambda1/train" --target-start 2005-01-01 \
  --train-end 2017-12-31 --val-end 2018-12-31 --scaler-start 2005-01-01 \
  --ar-steps 500 --steps 10000 --eval-every 250 --val-batches 100000 \
  --batch-size 32 --channels 64 --lambda-condition 1.0 --seed 0 --device cuda:0 --no-progress

"$python" -u -B "$run_root/probe_lambda1.py"
