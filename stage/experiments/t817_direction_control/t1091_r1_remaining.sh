#!/usr/bin/env bash
set -euo pipefail
export STAGE_SERVICE_PID=$BASHPID STAGE_RUN_ROOT="$PWD/stage/runs" STAGE_REPO_ROOT="$PWD" STAGE_PROCESS_CPU=14
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json EGL_PLATFORM=surfaceless GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1
exec timeout -k 5s 180s taskset -c 14 /home/linghu/miniconda3/envs/mk_mujoco/bin/python3 -B stage/experiments/t817_direction_control/t1091_r1_continue_export.py "$1"
