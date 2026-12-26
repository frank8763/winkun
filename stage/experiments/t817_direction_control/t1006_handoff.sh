#!/usr/bin/env bash
# Passive until the unique T1006 pending service retires. One cold check. No retry.
set -euo pipefail
cd /home/linghu/Documents/Codex/2026-10-30/new-chat/winkun
export E=stage/experiments/t817_direction_control D=stage/docs/day_20261206/global_static_fixed_panel R=stage/runs/t817_direction_control
export STAGE_RUN_ROOT="$PWD/stage/runs" STAGE_REPO_ROOT="$PWD" PYTHONPATH="$PWD/$E" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" CUDA_CACHE_DISABLE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python=/home/linghu/miniconda3/envs/mk_mujoco/bin/python3
trap 'echo "Handoff stopped at line $LINENO, status $?. Retain all outputs."' ERR
test ! -e "$R/t1006_report"
test ! -e "$R/t1007_split"
test ! -e "$D/T1007_SPLIT_AUTHORIZATION.json"
"$python" -B - <<'PY'
import t1007_trial as q
import time,os
assert q.fixed.sha(q.SEAL)==os.environ['T1007_LOCK'] and q.read(q.SEAL)['inputs']==q.pin_files()
assert q.fixed.sha(q.origin.PIN)==q.PIN and q.fixed.sha(q.origin.AUTH)==q.origin.EXPECTED
d=q.read(q.origin.META);pid,ticks=d['service_pid'],d['service_ticks']
assert (pid,ticks)==(30944,'598933')
print('Waiting for registered Stage service',pid,ticks,flush=True)
while q.fixed.base.service.startticks(pid)==ticks:
    assert time.monotonic()<d['deadline']+30
    time.sleep(4)
p=q.feat.RAW
assert (p/'LOCAL_READBACK.json').is_file() and not (p/'STOP').exists() and not list(p.rglob('FAIL*'))
assert q.read(p/'audit/RESULT.json')['state']=='AUDIT_PASS'
PY
check_window() {
    "$python" -B - <<'PY'
import os,time,subprocess
import t988_workers as w
assert os.sched_getaffinity(0)=={14} and set(w.topology())==set(w.CPUS)
since=None
limit=time.monotonic()+600
while time.monotonic()<limit:
    if w._resources()[0]==w.CORES and w.available_gib()>=8:
        if since is None:since=time.monotonic()
        if time.monotonic()-since>=10:break
    else:since=None
    time.sleep(1.)
else:raise TimeoutError('Stage resource window unavailable')
units=subprocess.check_output(['systemctl','--user','list-units','--type=service','--no-legend','--plain','--state=running,activating','stage-*'],text=True)
assert {line.split()[0] for line in units.splitlines() if line.strip()}=={'stage-t1006-handoff.service'},units
PY
    flock -ns "$R/.stage_writer.lock" true
}
check_window
echo "$(date -Is) T1006 post-exit independent recount"
CUDA_VISIBLE_DEVICES=GPU-07e34f12-1587-473d-2001-3c6b48c11189 timeout -k 5s 1200s "$python" -B "$E/t1006_post.py"
"$python" -B - <<'PY'
import t1007_trial as q
import os,sys
assert q.fixed.sha(q.SEAL)==os.environ['T1007_LOCK'] and q.read(q.SEAL)['inputs']==q.pin_files()
q.t.check_receipt(q.REPORT/'LOCAL_READBACK.json')
d=q.read(q.REPORT/'DETAIL.json')
assert d['state']=='COLD_RECOUNT_PASS' and d['auth']==q.origin.EXPECTED
if not d['eligible']:
    print('T1006 support not met. No T1007 fitting.',flush=True)
    sys.exit(42)
PY
check_window
test ! -e "$R/t1007_split"
test ! -e "$D/T1007_SPLIT_AUTHORIZATION.json"
test "$(TZ=Asia/Shanghai date +%Y%m%d%H%M)" -lt 202612161500
systemd-run --user --unit=stage-t1007-split --slice=stageclearance.slice --setenv=T1007_LOCK="$T1007_LOCK" --property=RuntimeMaxSec=5400 --property=MemoryMax=8G --property=AllowedCPUs=8-15,24-31 --property=CPUAffinity=14 --property=KillMode=control-group --working-directory="$PWD" /usr/bin/bash "$PWD/$E/t1007_chain.sh"
echo "$(date -Is) T1007 submitted once"
