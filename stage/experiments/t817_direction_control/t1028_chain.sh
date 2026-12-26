#!/usr/bin/env bash
set -euo pipefail
export STAGE_SERVICE_PID=$BASHPID
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" STAGE_RUN_ROOT="$PWD/stage/runs" STAGE_REPO_ROOT="$PWD"
for role in register zero verify extract cold audit close; do
    if [[ $role == audit ]]; then
       export CUDA_VISIBLE_DEVICES="GPU-07e34f12-1587-473d-2001-3c6b48c11189" CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_CACHE_DISABLE=1
    fi
    echo "$(date -Is) T1028 $role"
    timeout -k 5s 1195s /home/linghu/miniconda3/envs/mk_mujoco/bin/python3 -B stage/experiments/t817_direction_control/t1028_coupling.py "$role"
done
