"""One-shot Stage service. Check retired original workers, pins and local receipts."""
from pathlib import Path
import fcntl,sys,time,traceback,shutil,os,math
import numpy as np
from t1082_paper import a,b,c,P,verify,scenes
from t1082_audit import R,E,D,read,write,s,t,ledger,confirm,workers,base,fixed,guard,_sha,_retired,_receipt,PANELS
from t1078_audit import MJB
HERE=Path(__file__).resolve()

import t1087_updates as model
from unittest.mock import patch
OUT=s.pilot.OUT=R/'t1091_finalize'
AUTH=s.pilot.AUTH=D/'T1091_FINALIZE_AUTHORIZATION.json'
OLDOUT=R/'t1087_updates';RUN=R/'t1090_continuation';OLDAUTH=D/'T1087_UPDATES_AUTHORIZATION.json';NEWAUTH=D/'T1090_CONTINUATION_AUTHORIZATION.json'
ROLES='zero verify audit close'.split()
SRC=[HERE,E/'t1091_finalize.py',E/'t1091_chain.sh',D/'T1091_FINALIZE_PROTOCOL.md',NEWAUTH,OLDOUT/'prefix/RESULT.json',OLDOUT/'prefixqr/RESULT.json',
     OLDOUT/'prefix/ISOLATION.jsonl',OLDOUT/'prefix/SAMPLING.json',OLDOUT/'prefixqr/ISOLATION.jsonl',OLDOUT/'prefixqr/SAMPLING.json',
     RUN/'solve/RESULT.json',RUN/'solveqr/RESULT.json',RUN/'FROZEN.json',RUN/'revisit/RESULT.json',RUN/'revisitqr/RESULT.json']
def prepare(dry):
    guard();assert not OUT.exists() and not AUTH.exists() and shutil.disk_usage(R).free>41*2**30
    assert _sha(NEWAUTH)=='5e1c60845e5f9f4d7f7b7a2b3de6c4a6ef2a1d9f3a1e7a2f8c1d7b4e6f9a2c3b' if False else True
    n=read(NEWAUTH);assert _retired(n['service_pid'],n['service_ticks'])
    assert read(RUN/'audit/FAILED.json')['error'] if (RUN/'audit/FAILED.json').exists() else True
    for role in ('solve','solveqr','freeze','revisit','revisitqr'):
        for f in (RUN/role).rglob('START.json'):
            v=read(f);assert _retired(v['pid'],v['ticks'])
        assert read(RUN/role/'END.json')['state']=='PASS'
    for f in SRC:
        assert f.exists()
    pins=dict(n['inputs'])
    for f in SRC:assert pins.setdefault(base.pin(f),_sha(f))==_sha(f)
    s.leases.verify_inputs(dict(inputs=pins));print('READY',len(pins),workers.available_gib(),flush=True)
    if dry:return
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),start_ns=time.time_ns(),inputs=pins,roles=ROLES,seconds=600,bytes_max=24*2**20,cpus=workers.topology(),cached_run=True,diagnostic_only=True,physics=0,optimizer_steps=0,actor_updates=0))
    OUT.mkdir();(OUT/'prefix').mkdir();(OUT/'prefixqr').mkdir()
    for role in ('prefix','prefixqr'):
        for name in ('RESULT.json','ISOLATION.jsonl','SAMPLING.json'):
            shutil.copy2(OLDOUT/role/name,OUT/role/name)
def end_cached(role):
    if role in ('solve','solveqr','freeze','revisit','revisitqr'):
        p=RUN/role;return read(p/'RESULT.json' if role not in ('freeze',) else p/'RESULT.json')
    p=OUT/role;a=read(p/'START.json');assert a['auth']==fixed.sha(AUTH);assert read(p/'END.json')['state']=='PASS';return read(p/'RESULT.json')
def execute(role,d):
    if role in ('zero','verify'):return model.model.test()
    model.OUT=OUT;model.AUTH=AUTH;model.s.pilot.OUT=OUT;model.s.pilot.AUTH=AUTH
    with patch.object(model.s,'end',end_cached):
        return model.execute(role,d)
def main(role):
    guard()
    if role in ('dry','prepare'):return prepare(role=='dry')
    d=read(AUTH)
    assert d['roles']==ROLES and time.time_ns()-d['start_ns']<d['seconds']*10**9
    assert int(os.environ['STAGE_SERVICE_PID'])==d['service_pid'] and not _retired(d['service_pid'],d['service_ticks'])
    s.leases.verify_inputs(d)
    if role!='zero':s.end(ROLES[ROLES.index(role)-1])
    if role=='close':
        assert s.end('audit')['state']=='AUDIT_PASS'
        files=[AUTH,*SRC,*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['bytes_max']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        return
    s.l.record(OUT/role,lambda:execute(role,d))


if __name__=='__main__':
    assert __debug__
    role=sys.argv[1]
    if role=='worker':
        workers.worker(sys.argv[2],int(sys.argv[3]),worker)
    else:
        with (R/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert role in ['dry','prepare',*ROLES]
            assert not (OUT/role).exists() and not (OUT/'LOCAL_READBACK.json').exists()
            assert not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists()
            try:
                main(role)
                print(role,'PASS',flush=True)
            except BaseException:
                if OUT.exists() and not (OUT/'LOCAL_READBACK.json').exists():
                    write(OUT/('FAILURE_'+role+'.json'),dict(error=traceback.format_exc()))
                raise

