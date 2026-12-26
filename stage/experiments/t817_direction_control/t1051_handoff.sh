#!/usr/bin/env bash
set -euo pipefail
cd /home/linghu/Documents/Codex/2026-10-30/new-chat/winkun
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" STAGE_RUN_ROOT="$PWD/stage/runs" STAGE_REPO_ROOT="$PWD"
export E=stage/experiments/t817_direction_control R=stage/runs/t817_direction_control D=stage/docs/day_20261206/global_static_fixed_panel
python=/home/linghu/miniconda3/envs/mk_mujoco/bin/python3
test ! -e "$D"/T1052_RESPONSE_AUTHORIZATION.json
test ! -e "$R"/t1052_response
while systemctl --user is-active --quiet stage-t1051-factor; do sleep 5; done
test -f "$R"/t1051_factor/LOCAL_READBACK.json
sha256sum --check --quiet "$D"/T1051_PRELAUNCH.sha256
pin=$("$python" -B - <<'PY'
import sys,os,fcntl,time
sys.path.insert(0,os.environ['E'])
from t1052_audit import H,REG,OUT,AUTH,workers,read,_retired,_sha,R
a=read(REG);assert _retired(a['service_pid'],a['service_ticks'])
assert a['layout_seed']==2026121751
assert not list(H.rglob('FAIL*')) and not (H/'STOP').exists()
assert not OUT.exists() and not AUTH.exists()
assert read(H/'audit/RESULT.json')['state']=='AUDIT_PASS'
assert read(H/'LOCAL_READBACK.json')['state']=='LOCAL_SHA256_READBACK_PASS'
procs=list(H.rglob('START.json'));assert len(procs)==58
for f in procs:
 x=read(f);assert _retired(x['pid'],x['ticks']) and x['auth']==_sha(REG)
for i in range(300):
 if workers._resources()[0]==workers.CORES and workers.available_gib()>=10:break
 time.sleep(2)
else:raise TimeoutError
with (R/'.stage_writer.lock').open('rb') as f:
 fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not OUT.exists() and not AUTH.exists()
 print(_sha(REG))
PY
)
test -z "$(systemctl --user list-units 'stage-*.service' --state=running,activating,deactivating --no-legend --no-pager | grep -v 'stage-t1051-handoff.service' || true)"
systemd-run --user --unit=stage-t1052-response --slice=stageclearance.slice --property=RuntimeMaxSec=3600 --property=MemoryMax=12G --property=AllowedCPUs=8-15,24-31 --property=CPUAffinity=14 --property=KillMode=control-group --working-directory="$PWD" /usr/bin/bash "$PWD/$E/t1052_chain.sh" "$pin"

