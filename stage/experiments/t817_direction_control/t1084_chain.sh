#!/usr/bin/env bash
set -euo pipefail
export STAGE_SERVICE_PID=$BASHPID STAGE_RUN_ROOT="$PWD/stage/runs" STAGE_REPO_ROOT="$PWD"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_CACHE_DISABLE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
for role in prepare zero verify prefix prefixqr surface surfaceqr solve solveqr freeze revisit revisitqr audit close; do
    export CUDA_VISIBLE_DEVICES=""
    if [[ "$role" == freeze ]]; then
        export CUDA_VISIBLE_DEVICES="GPU-07e34f12-1587-473d-2001-3c6b48c11189"
    fi
    timeout -k 5s 600s taskset -c 14 /home/linghu/miniconda3/envs/mk_mujoco/bin/python3 -B stage/experiments/t817_direction_control/t1084_develop.py "$role"
done


