#!/usr/bin/env bash
# Passive dependency only until the exact T997 service exits. No retry or relaunch.
set -euo pipefail
cd /home/linghu/Documents/Codex/2026-10-30/new-chat/winkun
export E=stage/experiments/t817_direction_control D=stage/docs/day_20261206/global_static_fixed_panel R=stage/runs/t817_direction_control
export T997_SHA=3cb72e9f0e1b5e700677615699eb496a8348a3bb7c18b49829f5f70975aabfba
export STAGE_RUN_ROOT="$PWD/stage/runs" STAGE_REPO_ROOT="$PWD" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json EGL_PLATFORM=surfaceless GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1
python=/home/linghu/miniconda3/envs/mk_mujoco/bin/python3
trap 'echo "Stopped at line $LINENO, status $?, retain all partial outputs" >&2' ERR
test ! -e "$R/t997_report"
test ! -e "$D/T998_PREFLIGHT.json"
test ! -e "$D/T998_RATE_AUTHORIZATION.json"
test ! -e "$R/t998_rate"
echo "$(date -Is) Waiting for the registered T997 PID, no writer lease"
"$python" -B - <<'PY'
import hashlib, json, os, time, subprocess
from pathlib import Path
auth=Path(os.environ['D'])/'T997_RATE_AUTHORIZATION.json'
assert hashlib.sha256(auth.read_bytes()).hexdigest()==os.environ['T997_SHA']
d=json.loads(auth.read_text())
pid,ticks=d['service_pid'],str(d['service_ticks'])
assert (pid,ticks)==(42265,'725037')
proc=Path(f'/proc/{pid}/stat')
limit=time.monotonic()+18000
while True:
    try:
        if proc.read_text().rsplit(')',1)[1].split()[19]!=ticks:break
    except FileNotFoundError:break
    assert time.monotonic()<limit
    time.sleep(5)
root=Path(os.environ['R'])/'t997_rate'
assert (root/'LOCAL_READBACK.json').is_file() and not (root/'STOP').exists() and not list(root.rglob('FAIL*'))
assert json.loads((root/'audit/RESULT.json').read_text())['state']=='AUDIT_PASS'
PY
check_window() {
    "$python" -B - <<'PY'
import sys,os,time
sys.path.insert(0,os.environ['E'])
import t988_workers as w
assert os.sched_getaffinity(0)=={14} and set(w.topology())==set(w.CPUS)
since=None
limit=time.monotonic()+600
while time.monotonic()<limit:
    if w._resources()[0]==w.CORES and w.available_gib()>=5:
        if since is None:since=time.monotonic()
        if time.monotonic()-since>=15:break
    else:since=None
    time.sleep(1)
else:raise TimeoutError('Stage isolation unavailable')
PY
    test -z "$(systemctl --user list-units --plain --no-legend 'stage*' --state=running,activating | awk '$1 != "stage-t997-handoff.service" {print $1}')"
    flock -ns "$R/.stage_writer.lock" true
}
check_window
echo "$(date -Is) T997 independent readback"
CUDA_VISIBLE_DEVICES=GPU-07e34f12-1587-473d-2001-3c6b48c11189 timeout -k 5s 1795s "$python" -B "$E/t997_readback.py"
"$python" -B - <<'PY'
import sys,os
sys.path.insert(0,os.environ['E'])
import t997_readback as q
q.t.check_receipt(q.REPORT/'LOCAL_READBACK.json')
r=q.read(q.REPORT/'DETAIL.json')
assert r['state']=='COLD_RECOUNT_PASS' and r['auth']==q.EXPECTED
if not r['eligible']:
    print('Insufficient support. No fitting permitted.',flush=True)
    sys.exit(42)
PY
check_window
echo "$(date -Is) T998 synthetic and gradient checks"
timeout -k 5s 300s "$python" -B "$E/t998_synthetic.py"
check_window
"$python" -B - <<'PY'
import sys,os,datetime
sys.path.insert(0,os.environ['E'])
import t998_trial as q
assert q.src.EXPECTED==q.fixed.sha(q.src.AUTH)
assert q.read(q.src.REPORT/'DETAIL.json')['eligible']
assert q.s.workers._resources()[0]==q.s.workers.CORES
assert q.read(q.D/'T998_PREFLIGHT.json')['bridge']['command_gradient_unchanged']
assert not q.OUT.exists() and not q.AUTH.exists()
assert datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).replace(tzinfo=None)<datetime.datetime(2026,12,16,9)
PY
systemd-run --user --unit=stage-t998-rate --setenv=T997_SHA="$T997_SHA" --property=RuntimeMaxSec=3600 --property=MemoryMax=5G --property=AllowedCPUs=8-15,24-31 --property=KillMode=control-group --working-directory="$PWD" /usr/bin/taskset -c 14 /usr/bin/bash "$PWD/$E/t998_chain.sh"
echo "$(date -Is) T998 submitted once"
