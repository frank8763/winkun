#!/usr/bin/env bash
set -euo pipefail
cd /home/linghu/Documents/Codex/2026-10-30/new-chat/winkun
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json EGL_PLATFORM=surfaceless GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1 STAGE_RUN_ROOT="$PWD/stage/runs" STAGE_REPO_ROOT="$PWD"
entry=stage/experiments/t817_direction_control/t955_trial.py
audit=stage/experiments/t817_direction_control/t955_review.py
python=/home/linghu/miniconda3/envs/mk_mujoco/bin/python3
if [[ $1 == preflight ]]; then
    for phase in zero verify; do "$python" -B "$entry" "$phase"; done
elif [[ $1 == run ]]; then
    "$python" -B "$audit" seal
    for phase in train hold; do "$python" -B "$entry" "$phase"; done
    "$python" -B "$audit" screen
    if "$python" -B -c 'import json,sys;sys.exit(0 if json.load(open("stage/runs/t817_direction_control/t955_trial/screen/RESULT.json"))["admit_case"] else 3)'; then
        "$python" -B "$entry" case
    else
        [[ $? == 3 ]] || exit 1
    fi
    "$python" -B "$audit" audit
    "$python" -B "$audit" close
else
    exit 2
fi
