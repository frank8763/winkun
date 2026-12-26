#!/usr/bin/env bash
set -euo pipefail
export STAGE_SERVICE_PID=$BASHPID STAGE_RUN_ROOT="$PWD/stage/runs" STAGE_REPO_ROOT="$PWD"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for role in prepare zero verify audit close; do timeout -k 5s 600s taskset -c 14 /home/linghu/miniconda3/envs/mk_mujoco/bin/python3 -B stage/experiments/t817_direction_control/t1092_finalize.py "$role"; done
