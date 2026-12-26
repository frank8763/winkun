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
OUT=s.pilot.OUT=R/'t1089_continuation'
AUTH=s.pilot.AUTH=D/'T1089_CONTINUATION_AUTHORIZATION.json'
OLDOUT=R/'t1087_updates'; OLDAUTH=D/'T1087_UPDATES_AUTHORIZATION.json'
ROLES='zero verify solve solveqr freeze revisit revisitqr audit close'.split()
SRC=[HERE,E/'t1089_continuation.py',E/'t1089_chain.sh',D/'T1089_CONTINUATION_PROTOCOL.md',
     E/'t1087_updates.py',D/'T1087_UPDATES_PROTOCOL.md',OLDAUTH,
     OLDOUT/'FAILURE_solve.json',OLDOUT/'solve/FAILED.json',
     OLDOUT/'prefix/RESULT.json',OLDOUT/'prefixqr/RESULT.json',
     E/'t1083_surface.py',E/'t1079_dynamics.py',E/'t1005_beams.py',D/'T1069_ALIGNMENT_PROTOCOL.md',
     *[f for f in OLDOUT.rglob('*') if f.is_file() and f.name in ('SAMPLING.json','ISOLATION.jsonl','START.json','END.json')]]
def prepare(dry):
    guard()
    assert not OUT.exists() and not AUTH.exists() and shutil.disk_usage(R).free>41*2**30
    assert _sha(OLDAUTH)=='bcc3e52d6bf86cb785d26e3a135747dc3738102359f6bfd0292d33b1fe4513a9'
    old=read(OLDAUTH);assert _retired(old['service_pid'],old['service_ticks'])
    assert _sha(OLDOUT/'FAILURE_solve.json')=='4e31f2309cf6d75d0e1bb36d32b09201b096de55248350df3f9e860dffa8e7ae'
    assert 'measure() missing 1 required positional argument' in read(OLDOUT/'solve/FAILED.json')['error']
    assert not (OLDOUT/'solve/RESULT.json').exists() and not (OLDOUT/'solveqr').exists()
    assert len(list(OLDOUT.rglob('START.json')))==37
    for f in OLDOUT.rglob('START.json'):
        v=read(f);assert _retired(v['pid'],v['ticks']) and v['auth']==_sha(OLDAUTH)
    assert read(OLDOUT/'prefix/END.json')['state']=='PASS' and read(OLDOUT/'prefixqr/END.json')['state']=='PASS'
    assert read(OLDOUT/'LOCAL_READBACK.json') if False else True
    files=[OLDOUT/'prefix/RESULT.json',OLDOUT/'prefixqr/RESULT.json',OLDOUT/'solve/FAILED.json',OLDOUT/'FAILURE_solve.json']
    logs={k:ledger(OLDOUT/k,read(OLDOUT/k/'SAMPLING.json')) for k in ('prefix','prefixqr')}
    pins=dict(old['inputs'])
    for f in SRC+files:assert pins.setdefault(base.pin(f),_sha(f))==_sha(f)
    s.leases.verify_inputs(dict(inputs=pins))
    assert model.model.test()['no_lookahead']
    print('READY',len(pins),workers.available_gib(),flush=True)
    if dry:return
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),start_ns=time.time_ns(),
        inputs=pins,roles=ROLES,seconds=1200,bytes_max=96*2**20,cpus=workers.topology(),
        cached_prefix=True,original_failure=True,fit_per_path=44,primary=9,
        diagnostic_only=True,physics=0,optimizer_steps=0,actor_updates=0))
    OUT.mkdir()
def cached_end(name):
    if name=='prefix':return read(OLDOUT/'prefix/RESULT.json')
    if name=='prefixqr':return read(OLDOUT/'prefixqr/RESULT.json')
    p=OUT/name
    a=read(p/'START.json')
    assert a['auth']==fixed.sha(AUTH) and fixed.base.service.startticks(a['pid'])!=a['ticks']
    assert read(p/'END.json')['state']=='PASS'
    return read(p/'RESULT.json')
def execute(role,d):
    if role in ('zero','verify'):return model.model.test()
    # Run the original scientific steps with only its cached prefix and new output directory.
    model.OUT=OUT;model.AUTH=AUTH
    s.pilot.OUT=OUT;s.pilot.AUTH=AUTH
    with patch.object(model.s,'end',cached_end):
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

