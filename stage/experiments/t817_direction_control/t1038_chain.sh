#!/usr/bin/env bash
set -euo pipefail
cd /home/linghu/Documents/Codex/2026-10-30/new-chat/winkun
export PYTHONDONTWRITEBYTECODE=1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
export STAGE_RUN_ROOT="$PWD/stage/runs" STAGE_REPO_ROOT="$PWD"
export PYTHONPATH="$PWD/stage/experiments/t817_direction_control"
PY=/home/linghu/miniconda3/envs/mk_mujoco/bin/python3
for role in zero verify test_read forecast read check; do
  date
  timeout -k 5s 1795s "$PY" -B stage/experiments/t817_direction_control/t1038_audit.py "$role"
done
"$PY" -B stage/experiments/t817_direction_control/t1038_recount.py
date
