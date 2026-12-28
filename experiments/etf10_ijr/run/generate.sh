#!/usr/bin/env bash
set -euo pipefail

run_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$run_root/TimeDiff"
export TIMEDIFF_FINRL_ROOT="$run_root"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python="/opt/anaconda3/envs/armd/bin/python"
data="$run_root/prices_etf10.csv"
checkpoint="$run_root/train/model.pt"
device=cuda:0

echo "TimeDiff training $(date -Is)"
"$python" -u -B dow10_cond_experiment.py train --data "$data" --out "$run_root/train" \
  --target-start 2005-01-01 --train-end 2017-12-31 --val-end 2018-12-31 \
  --scaler-start 2005-01-01 --ar-steps 500 --steps 10000 --eval-every 250 \
  --val-batches 100000 --batch-size 32 --channels 64 --lambda-condition 0.5 \
  --seed 0 --device "$device" --no-progress

for forecast_seed in 0 1 2 3 4; do
  analyst_options=()
  if [[ "$forecast_seed" != 0 ]]; then
    analyst_options=(--settings E1 --no-historical-control)
  fi
  echo "E0/E1 analyst $forecast_seed $(date -Is)"
  "$python" -u -B scenario_generation.py generate --data "$data" --checkpoint "$checkpoint" \
    --out "$run_root/e1_analysts/generation/f$forecast_seed" \
    --forecast-seed "$forecast_seed" --generation-seed 0 --device "$device" \
    --batch-size 128 "${analyst_options[@]}"
done

for forecast_seed in 0 1 2 3 4; do
  echo "E2 analyst $forecast_seed $(date -Is)"
  "$python" -u -B scenario_generation.py generate --data "$data" --checkpoint "$checkpoint" \
    --out "$run_root/e2_wrong_direction/generation/f$forecast_seed" \
    --forecast-seed "$forecast_seed" --generation-seed 0 --device "$device" \
    --batch-size 128 --settings E2 --no-historical-control
done

echo "E1 tolerance $(date -Is)"
"$python" -u -B scenario_tolerance.py plan
"$python" -u -B scenario_tolerance.py generate --device "$device"
echo "TIME DIFF GENERATION COMPLETE $(date -Is)"
