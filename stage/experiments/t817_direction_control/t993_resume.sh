#!/usr/bin/env bash
set -euo pipefail
export STAGE_SERVICE_PID=$BASHPID
cd /home/linghu/Documents/Codex/2026-10-30/new-chat/winkun
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 STAGE_RUN_ROOT="$PWD/stage/runs" STAGE_REPO_ROOT="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
for role in prepare estimate audit close; do
    export CUDA_VISIBLE_DEVICES=""
    if [[ "$role" == estimate ]];then export CUDA_VISIBLE_DEVICES=GPU-07e34f12-1587-473d-2001-3c6b48c11189;fi
    timeout -k 5s 900s /home/linghu/miniconda3/envs/mk_mujoco/bin/python3 -B stage/experiments/t817_direction_control/t992_resume.py predict "$role"
done
