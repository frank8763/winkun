#!/usr/bin/env bash
set -euo pipefail
export STAGE_SERVICE_PID=$BASHPID
cd /home/linghu/Documents/Codex/2026-10-30/new-chat/winkun
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json EGL_PLATFORM=surfaceless GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1 STAGE_RUN_ROOT="$PWD/stage/runs" STAGE_REPO_ROOT="$PWD"
entry=stage/experiments/t817_direction_control/t1006_pending.py
python=/home/linghu/miniconda3/envs/mk_mujoco/bin/python3
for role in boot center schedule measure score review audit close;do
    echo "$(date -Is) T1006 pending $role"
    seconds=1795
    if [[ $role == center ]]; then seconds=1780; fi
    timeout -k 5s "${seconds}s" "$python" -B "$entry" "$role"
done
