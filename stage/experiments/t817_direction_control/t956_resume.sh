#!/usr/bin/env bash
set -euo pipefail
cd /home/linghu/Documents/Codex/2026-10-30/new-chat/winkun
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json EGL_PLATFORM=surfaceless GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1 STAGE_RUN_ROOT="$PWD/stage/runs" STAGE_REPO_ROOT="$PWD"
E=stage/experiments/t817_direction_control
entry=$E/t956_trial.py
python=/home/linghu/miniconda3/envs/mk_mujoco/bin/python3
PYTHONPATH="$E" "$python" -B - <<'PY'
import t956_trial as m
m.guard()
m.leases.verify_inputs(m.read(m.DOC/'T956_RESOURCE_AUTHORIZATION.json'))
assert m.exited(m.OUT,m.AUTH)==19 and m.end('zero')==m.end('verify')
assert not (m.OUT/'train').exists() and not list(m.OUT.rglob('steps.u8'))
assert m.leases.resource_sample()==(set(range(8,16)),{})
print('RECOVERY READY',flush=True)
PY
timeout -k 5s 1750s "$python" -B "$entry" train
"$python" -B "$entry" fit
if "$python" -B -c 'import json,sys;sys.exit(0 if json.load(open("stage/runs/t817_direction_control/t956_joint/fit/RESULT.json"))["feasible"] else 3)'; then
    "$python" -B "$entry" test
    "$python" -B "$entry" score
else
    [[ $? == 3 ]] || exit 1
fi
"$python" -B "$entry" audit
"$python" -B "$entry" close
