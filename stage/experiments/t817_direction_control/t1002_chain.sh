#!/usr/bin/env bash
set -euo pipefail
export STAGE_SERVICE_PID=$BASHPID
cd /home/linghu/Documents/Codex/2026-10-30/new-chat/winkun
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export STAGE_RUN_ROOT="$PWD/stage/runs" STAGE_REPO_ROOT="$PWD"
for role in prepare estimate audit close; do
    /usr/bin/timeout -k 5s 600s /home/linghu/miniconda3/envs/mk_mujoco/bin/python3 -B stage/experiments/t817_direction_control/t1002_timing_trial.py "$role"
done
