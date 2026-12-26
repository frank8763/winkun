#!/usr/bin/env bash
set -euo pipefail
export STAGE_SERVICE_PID=$BASHPID
export STAGE_T1058_SHA="$1"
[[ "$STAGE_T1058_SHA" =~ ^[a-f0-9]{64}$ ]]
cd /home/linghu/Documents/Codex/2026-10-30/new-chat/winkun
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" CUDA_CACHE_DISABLE=1 STAGE_RUN_ROOT="$PWD/stage/runs" STAGE_REPO_ROOT="$PWD"
for role in prepare zero verify test_read forecast read matrix scalar check close;do
    export CUDA_VISIBLE_DEVICES=""
    if [[ "$role" = matrix ]]; then export CUDA_VISIBLE_DEVICES="GPU-07e34f12-1587-473d-2001-3c6b48c11189" CUBLAS_WORKSPACE_CONFIG=:4096:8;fi
    echo "$(date -Is) T1059 $role"
    timeout -k 5s 1795s /home/linghu/miniconda3/envs/mk_mujoco/bin/python3 -B stage/experiments/t817_direction_control/t1059_audit.py "$role"
done

