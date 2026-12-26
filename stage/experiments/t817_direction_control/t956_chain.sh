#!/usr/bin/env bash
set -euo pipefail
cd /home/linghu/Documents/Codex/2026-10-30/new-chat/winkun
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json EGL_PLATFORM=surfaceless GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1 STAGE_RUN_ROOT="$PWD/stage/runs" STAGE_REPO_ROOT="$PWD"
entry=stage/experiments/t817_direction_control/t956_trial.py
python=/home/linghu/miniconda3/envs/mk_mujoco/bin/python3
run_role() {
    echo "$(date -Is) T956 $1"
    "$python" -B "$entry" "$1"
}
case "$1" in
    prepare) run_role prepare ;;
    preflight) run_role zero; run_role verify ;;
    run)
        run_role train
        run_role fit
        if "$python" -B -c 'import json,sys;sys.exit(0 if json.load(open("stage/runs/t817_direction_control/t956_joint/fit/RESULT.json"))["feasible"] else 3)'; then
            run_role test
            run_role score
        else
            [[ $? == 3 ]] || exit 1
        fi
        run_role audit
        run_role close ;;
    *) exit 2 ;;
esac
