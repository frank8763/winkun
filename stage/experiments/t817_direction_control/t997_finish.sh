#!/usr/bin/env bash
# Reports only. No model fitting, retry, simulation, registration or launch.
set -euo pipefail
cd /home/linghu/Documents/Codex/2026-10-30/new-chat/winkun
export D=stage/docs/day_20261206/global_static_fixed_panel R=stage/runs/t817_direction_control E=stage/experiments/t817_direction_control
export STAGE_RUN_ROOT="$PWD/stage/runs" STAGE_REPO_ROOT="$PWD" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export T997_SHA=3cb72e9f0e1b5e700677615699eb496a8348a3bb7c18b49829f5f70975aabfba
python=/home/linghu/miniconda3/envs/mk_mujoco/bin/python3
test -z "$(systemctl --user list-units --plain --no-legend 'stage*' --state=running,activating)"
flock -ns "$R/.stage_writer.lock" true
cd "$E"
check_stage() {
    "$python" -B - <<'PY'
import os,t997_readback as q
assert os.sched_getaffinity(0)=={14}
assert q.s.workers._resources()[0]==q.s.workers.CORES
assert not q.s.cal.resource()['overlap'] and q.fixed.sha(q.AUTH)==q.EXPECTED
assert not (q.R/'t997_evidence'/'LOCAL_READBACK.json').exists()
PY
}
check_stage
mode=$("$python" -B - <<'PY'
import t997_readback as q
q.t.check_receipt(q.REPORT/'LOCAL_READBACK.json')
r=q.read(q.REPORT/'DETAIL.json')
assert r['state']=='COLD_RECOUNT_PASS' and r['auth']==q.EXPECTED
print('prediction' if r['eligible'] else 'physical')
PY
)
case "$mode" in
prediction)
    test -n "$T998_SHA"
    export T998_SHA
    "$python" -B -c 'import t997_evidence as q;q.verify_prediction()'
    ;;
physical) ;;
*) exit 64 ;;
esac
"$python" -B t997_evidence.py
if [[ "$mode" == prediction ]];then
    check_stage
    if [[ ! -e ../../runs/t817_direction_control/t997_evidence/SPEED_GEOMETRY.json ]];then
        "$python" -B t997_speed.py geometry
    fi
    if [[ ! -e ../../runs/t817_direction_control/t997_evidence/SPEED_PHYSICS.json ]];then
        "$python" -B t997_speed.py physical
    fi
fi
check_stage
/usr/bin/python3 -B t997_figure.py
if [[ "$mode" == prediction ]];then /usr/bin/python3 -B t998_direction_figure.py;fi
"$python" -B t997_seal.py write
check_stage
"$python" -B t997_seal.py seal
"$python" -B t997_seal.py seal
