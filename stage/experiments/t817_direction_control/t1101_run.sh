#!/usr/bin/env bash
set -euo pipefail
E=stage/experiments/t817_direction_control
S=stage/runs/t817_direction_control/t1100_timing
P=/home/linghu/miniconda3/envs/mk_mujoco/bin/python
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
test -e "$S/cold/RESULT.json"
test ! -e stage/runs/t817_direction_control/t1101_contrast
for mode in score independent gpu; do
  timeout -k 5s 210s taskset -c 14 "$P" -B "$E/t1101_${mode}.py"
done
