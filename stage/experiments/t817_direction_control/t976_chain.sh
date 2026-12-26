#!/usr/bin/env bash
set -euo pipefail
cd /home/linghu/Documents/Codex/2026-10-30/new-chat/winkun
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json EGL_PLATFORM=surfaceless GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1 STAGE_RUN_ROOT="$PWD/stage/runs" STAGE_REPO_ROOT="$PWD"
entry=stage/experiments/t817_direction_control/t976_feasible.py
python=/home/linghu/miniconda3/envs/mk_mujoco/bin/python3
for role in prepare zero verify measure score audit confirm predict review close;do
    echo "$(date -Is) T976 $role"
    if [[ $role == confirm || $role == predict ]];then
        CUDA_VISIBLE_DEVICES=GPU-07e34f12-1587-473d-2001-3c6b48c11189 CUDA_CACHE_DISABLE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 timeout -k 5s 1795s "$python" -B "$entry" "$role"
    else
        timeout -k 5s 1795s "$python" -B "$entry" "$role"
    fi
done
