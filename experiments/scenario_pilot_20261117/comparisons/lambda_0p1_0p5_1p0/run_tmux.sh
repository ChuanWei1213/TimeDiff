#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd "$(dirname "$0")" && pwd)
cd "$script_dir/../../../.."
PY=${PY:-/opt/anaconda3/envs/armd/bin/python}
experiment_root=$("$PY" experiment_paths.py)
out="$experiment_root/lambda_extension_20261116"
if [[ -e "$out/lambda_1p0" ]]; then
    echo "Existing run at $out/lambda_1p0. Set TIMEDIFF_FINRL_ROOT to a new location." >&2
    exit 1
fi
mkdir -p "$out"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTHONUNBUFFERED=1
task_exit=0
nice -n 5 "$PY" -u "$script_dir/run_lambda_1p0.py" > "$out/run.log" 2>&1 || task_exit=$?
printf '%s\n' "$task_exit" > "$out/exit_code.txt"
exit "$task_exit"
