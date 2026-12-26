"""T1158 static-only provenance and atomic publication."""
import os,fcntl,subprocess,time,traceback,contextlib,json,ast
from pathlib import Path
import numpy as np
from t1156_io import x,rel,retired,locks
E,D,R=x.HERE,x.DOC,x.RUNS;O=R/'t1158_source_bounds';STATUS=x.ROOT/'stage/docs/RESEARCH_STATUS.md';P=D/'T1158_SOURCE_BOUNDS_PROTOCOL.md'
PREV=R/'t1157_crossing';PRIOR='45a0a6048ea5a7c5102e2bc2cc9407e0c489a3b5fa55e871c85f20bd85597d6f';PH='445ca3e3897d039163a2c27c7acb65b8e08b80d33371f56f9102aa2f96a3bed7';RC='2a987ea06fbaaece660e12e0bec7925f7230793f81607565681c4413c3688977'
BASE=dict(synthetic_only=True,source_only=True,real_rows=0,physics=0,policy_queries=0,solves=0,actor_gate='NO-GO',**x.BASE)
def get(k):return x.read(O/(k+'.json'))
def sha(p):return x.sha(p)
def digest(k):return sha(O/(k+'.json'))
def put(p,b):
 with p.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
 assert p.read_bytes()==b
def write(k,obj):
 b=(x.dumps(obj)+'\n').encode();d=O/(k+'.json');q=O/(k+'.pending');put(q,b);os.link(q,d);q.unlink();assert get(k)==obj
def check(g):
 g.check();assert time.monotonic()-g.start<150 and not any((O/k).exists() for k in ['STOP','RECEIPT.sha256']);assert not list(O.glob('*FAIL*'))
def verify(g,pins):
 for k,h in pins.items():check(g);p=x.ROOT/k;assert p.resolve()==p and x.sha(p)==h,k
def services():
 assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running,activating','--no-legend'],text=True).strip()
def register(g,stack):
 assert x.sha(P)==PH and x.sha(PREV/'RECEIPT.sha256')==RC and not list(R.glob('t1158*'));locks(stack)
 pins={rel(PREV/'RECEIPT.sha256'):RC}
 for s in (PREV/'RECEIPT.sha256').read_text().splitlines():pins.setdefault(s[66:],s[:64])
 for s in (PREV/'SHA256.txt').read_text().splitlines():pins.setdefault(s[66:],s[:64])
 # T1157 contributes its receipt, the two receipt members, and 66 SHA entries.
 # The receipt members overlap with the SHA ledger only through their paths,
 # leaving 69 unique predecessor pins.  The previous 66 assertion rejected a
 # valid manifest before any source-only audit could start.
 assert len(pins)==69
 files=["stage/docs/day_20261206/global_static_fixed_panel/T1097_RETURNS_PROTOCOL.md","stage/docs/day_20261206/global_static_fixed_panel/T1109_FORK_PROTOCOL.md","stage/docs/day_20261206/global_static_fixed_panel/T1129_ENTRY_REPORT.md","stage/docs/day_20261206/global_static_fixed_panel/T1133_HISTORY_REPORT.md","stage/docs/day_20261206/global_static_fixed_panel/T1135_VELOCITY_REPORT.md","stage/docs/day_20261206/global_static_fixed_panel/T1149_TAIL_REPORT.md","stage/experiments/t817_direction_control/t1091_r1_cold.py","stage/experiments/t817_direction_control/t1091_r1_exporter.py","stage/experiments/t817_direction_control/t1091_r1_native_export.py","stage/experiments/t817_direction_control/t1095_gate_v2.py","stage/experiments/t817_direction_control/t1097_returns.py","stage/experiments/t817_direction_control/t1100_timing.py","stage/experiments/t817_direction_control/t1102_coordination.py","stage/experiments/t817_direction_control/t1102_packet.py","stage/experiments/t817_direction_control/t1107_transfer.py","stage/experiments/t817_direction_control/t1109_fork.py","stage/experiments/t817_direction_control/t1110_natural.py","stage/experiments/t817_direction_control/t1111_early.py","stage/experiments/t817_direction_control/t1124_two.py","stage/experiments/t817_direction_control/t1130_turn.py","stage/experiments/t817_direction_control/t1137_hold.py","stage/experiments/t817_direction_control/t915_pair.py","stage/experiments/t817_direction_control/t965_policy.py","stage/runs/t817_direction_control/t1097_returns/REGISTRATION.json","stage/runs/t817_direction_control/t1100_timing/REGISTRATION.json","stage/runs/t817_direction_control/t1102_coordination/REGISTRATION.json","stage/runs/t817_direction_control/t1107_transfer/REGISTRATION.json","stage/runs/t817_direction_control/t1109_fork/REGISTRATION.json","stage/runs/t817_direction_control/t1110_natural/REGISTRATION.json","stage/runs/t817_direction_control/t1111_early/REGISTRATION.json","stage/runs/t817_direction_control/t1124_two/REGISTRATION.json","stage/runs/t817_direction_control/t1129_entry/REGISTRATION.json","stage/runs/t817_direction_control/t1130_turn/REGISTRATION.json","stage/runs/t817_direction_control/t1137_hold/REGISTRATION.json","stage/runtime/mk-mini/training/e2e_phase10_lidar_v1/phase10_scene_e2e_env.py"]
 for p in [D/'T1097_RETURNS_PROTOCOL.md',D/'T1109_FORK_PROTOCOL.md',D/'T1129_ENTRY_REPORT.md',D/'T1133_HISTORY_REPORT.md',D/'T1135_VELOCITY_REPORT.md',D/'T1149_TAIL_REPORT.md',E/'t1102_packet.py',R/'t1129_entry/REGISTRATION.json']+[E/n+'.py' for n in files if n.startswith('t') and '/t' not in n]:
  if p.exists():pins.setdefault(rel(p),x.sha(p))
 # include all exact files actually checked by source list and registrations
 for p in [E/f't{n}.py' for n in ['1097_returns','1100_timing','1102_coordination','1107_transfer','1109_fork','1110_natural','1111_early','1124_two','1130_turn','1137_hold','915_pair','965_policy','1091_r1_exporter','1091_r1_native_export','1095_gate_v2','1091_r1_cold']]+[x.ENV]:
  pins.setdefault(rel(p),x.sha(p))
 verify(g,pins);a=x.read(PREV/'LOCAL_READBACK.json');assert a['status_after']==PRIOR and a['decision']=='NO-GO'
 ids={tuple(retired(a))}
 for k,pair in a['retired_by_role'].items():ids.add(tuple(pair))
 for pid,t in a['retired_predecessors']:ids.add((pid,t))
 # Include the 187 inherited identities plus the five unique T1157 seal
 # identities.  Several T1157 roles share PID/startticks, so counting role
 # records would undercount the retired process set.
 assert len(ids)==192 and STATUS.read_bytes().startswith((PREV/'STATUS_ENTRY.md').read_bytes())
 check(g);O.mkdir();write('REGISTRATION',dict(pins=pins,prior_status=PRIOR,retired_predecessors=[list(z) for z in sorted(ids)],entries=["t1097_returns","t1100_timing","t1102_coordination","t1107_transfer","t1109_fork","t1110_natural","t1111_early","t1124_two","t1130_turn","t1137_hold"],seconds=150,bytes=16*2**20,mode='AST_AND_MATH_ONLY',**x.identity(),**BASE));print('registered',len(pins),len(ids),digest('REGISTRATION'))
def run(fn):
 with x.locked(),contextlib.ExitStack() as st:
  f=st.enter_context((R.parent/'.stage_native_exclusive.lock').open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);services();g=x.Guard();check(g);assert x.sha(STATUS)==PRIOR
  if fn is register:assert not O.exists()
  else:r=get('REGISTRATION');assert digest('REGISTRATION')==os.environ['T1158_REG_SHA'];retired(r);verify(g,r['pins'])
  try:fn(g,st)
  except BaseException:
   x.write((O if O.is_dir() else D)/('T1158_FAIL_'+str(time.time_ns())+'.json'),dict(stage=fn.__name__,trace=traceback.format_exc(),**x.identity(),**BASE));raise
if __name__=='__main__':run(register)
