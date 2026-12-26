from pathlib import Path
import fcntl,sys,time,traceback,shutil,os
import t1082_audit as base_mod
from t1082_audit import R,E,D,read,write,s,t,workers,base,fixed,guard,_sha,_retired,ledger
import t1087_updates as model
from unittest.mock import patch
OUT=s.pilot.OUT=R/'t1092_finalize'
AUTH=s.pilot.AUTH=D/'T1092_FINALIZE_AUTHORIZATION.json'
RUN=R/'t1090_continuation'; OLD=R/'t1087_updates'; RUNAUTH=D/'T1090_CONTINUATION_AUTHORIZATION.json'
ROLES=['zero','verify','audit','close']
HERE=Path(__file__).resolve()
SRC=[HERE,E/'t1092_chain.sh',D/'T1092_FINALIZE_PROTOCOL.md',RUNAUTH,RUN/'solve/RESULT.json',RUN/'solveqr/RESULT.json',RUN/'FROZEN.json',RUN/'revisit/RESULT.json',RUN/'revisitqr/RESULT.json',OLD/'prefix/RESULT.json',OLD/'prefixqr/RESULT.json',OLD/'prefix/ISOLATION.jsonl',OLD/'prefix/SAMPLING.json',OLD/'prefixqr/ISOLATION.jsonl',OLD/'prefixqr/SAMPLING.json']
def prepare(dry):
 guard(); assert not OUT.exists() and not AUTH.exists() and shutil.disk_usage(R).free>41*2**30
 d=read(RUNAUTH); assert _retired(d['service_pid'],d['service_ticks'])
 for role in ('solve','solveqr','freeze','revisit','revisitqr'):
  assert read(RUN/role/'END.json')['state']=='PASS'
  for f in (RUN/role).rglob('START.json'):
   v=read(f); assert _retired(v['pid'],v['ticks'])
 pins=dict(d['inputs'])
 for f in SRC: assert f.exists() and pins.setdefault(base.pin(f),_sha(f))==_sha(f)
 s.leases.verify_inputs(dict(inputs=pins)); print('READY',len(pins),workers.available_gib(),flush=True)
 if dry:return
 pid=int(os.environ['STAGE_SERVICE_PID'])
 write(AUTH,dict(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),start_ns=time.time_ns(),inputs=pins,roles=ROLES,seconds=600,bytes_max=32*2**20,cpus=workers.topology(),cached_run=True,diagnostic_only=True,physics=0,optimizer_steps=0,actor_updates=0))
 OUT.mkdir(); (OUT/'prefix').mkdir(); (OUT/'prefixqr').mkdir(); shutil.copy2(RUN/'FROZEN.json',OUT/'FROZEN.json')
 for role in ('prefix','prefixqr'):
  for name in ('RESULT.json','ISOLATION.jsonl','SAMPLING.json'): shutil.copy2(OLD/role/name,OUT/role/name)
def end_cached(role):
 if role in ('solve','solveqr','freeze','revisit','revisitqr'): return read(RUN/role/'RESULT.json')
 p=OUT/role; v=read(p/'START.json'); assert v['auth']==fixed.sha(AUTH) and read(p/'END.json')['state']=='PASS'; return read(p/'RESULT.json')
def execute(role,d):
 if role in ('zero','verify'): return model.model.test()
 model.OUT=OUT; model.AUTH=AUTH; model.s.pilot.OUT=OUT; model.s.pilot.AUTH=AUTH
 with patch.object(model.s,'end',end_cached): return model.execute(role,d)
def main(role):
 guard()
 if role in ('dry','prepare'): return prepare(role=='dry')
 d=read(AUTH); assert int(os.environ['STAGE_SERVICE_PID'])==d['service_pid'] and not _retired(d['service_pid'],d['service_ticks'])
 if role!='zero': end_cached(ROLES[ROLES.index(role)-1])
 if role=='close':
  assert end_cached('audit')['state']=='AUDIT_PASS'; files=[AUTH,*SRC,*sorted(f for f in OUT.rglob('*') if f.is_file())]; assert sum(f.stat().st_size for f in files)<d['bytes_max']-2**20; base_mod.t.receipt(files,OUT/'LOCAL_READBACK.json'); return
 out=OUT/role
 model.s.l.record(out,lambda:execute(role,d))
if __name__=='__main__':
 role=sys.argv[1]
 with (R/'.stage_writer.lock').open('rb') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if role in ('dry','prepare','zero','verify','audit','close'): main(role)
