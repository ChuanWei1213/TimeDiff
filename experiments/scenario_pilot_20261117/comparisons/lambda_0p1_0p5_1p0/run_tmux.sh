#!/usr/bin/env bash
set -u
cd /home/cwei1213/TimeDiff
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTHONUNBUFFERED=1
/usr/bin/nice -n 5 /opt/anaconda3/envs/armd/bin/python -u /mnt/sda/cwei1213/timediff_finrl/lambda_extension_20261116/run_lambda_1p0.py > /mnt/sda/cwei1213/timediff_finrl/lambda_extension_20261116/run.log 2>&1
task_exit=$?
printf '%s\n' "$task_exit" > /mnt/sda/cwei1213/timediff_finrl/lambda_extension_20261116/exit_code.txt
exit "$task_exit"
