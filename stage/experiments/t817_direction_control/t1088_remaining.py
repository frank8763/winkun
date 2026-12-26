"""One-shot Stage service. Check retired original workers, pins and local receipts."""
from pathlib import Path
import fcntl,sys,time,traceback,shutil,os,math
import numpy as np
from t1082_paper import a,b,c,P,verify,scenes
from t1082_audit import R,E,D,read,write,s,t,ledger,confirm,workers,base,fixed,guard,_sha,_retired,_receipt,PANELS
from t1078_audit import MJB
HERE=Path(__file__).resolve()

import t1087_updates as original
from unittest.mock import patch
OUT=s.pilot.OUT=R/'t1088_remaining'
AUTH=s.pilot.AUTH=D/'T1088_REMAINING_AUTHORIZATION.json'
ROLES='zero verify solve solveqr freeze revisit revisitqr audit close'.split()
SRC=[HERE,E/'t1088_chain.sh',D/'T1088_REMAINING_PROTOCOL.md',original.AUTH,original.HERE,E/'t1087_observe.py',D/'T1087_UPDATES_PROTOCOL.md']
CACHE=original.OUT
def cached(role):
    assert role in ('prefix','prefixqr')
    return read(CACHE/role/'RESULT.json')
def prepare(dry):
    guard()
    assert not OUT.exists() and not AUTH.exists() and shutil.disk_usage(R).free>41*2**30
    assert workers._resources()[0]==workers.CORES and workers.available_gib()>=10
    assert _sha(original.AUTH)=='bcc3e52d6bf86cb785d26e3a135747dc3738102359f6bfd0292d33b1fe4513a9'
    assert _sha(original.OUT/'FAILURE_solve.json')=='4e31f2309cf6d75d0e1bb36d32b09201b096de55248350df3f9e860dffa8e7ae'
    d=read(original.AUTH);assert _retired(d['service_pid'],d['service_ticks'])
    assert 'measure() missing 1 required positional argument' in read(original.OUT/'solve/FAILED.json')['error']
    assert not (original.OUT/'solve/RESULT.json').exists() and not (original.OUT/'solveqr').exists()
    assert not (original.OUT/'FROZEN.json').exists()
    starts=list(original.OUT.rglob('START.json'));assert len(starts)==37
    for f in starts:
        v=read(f);assert _retired(v['pid'],v['ticks']) and v['auth']==_sha(original.AUTH)
        if f.parent.name!='solve':assert read(f.parent/'END.json')['state']=='PASS'
    logs={k:ledger(original.OUT/k,read(original.OUT/k/'SAMPLING.json')) for k in ('prefix','prefixqr')}
    files=sorted(f for f in original.OUT.rglob('*') if f.is_file());assert len(files)==149
    pins=dict(d['inputs'])
    for f in SRC+files:assert pins.setdefault(base.pin(f),_sha(f))==_sha(f)
    s.leases.verify_inputs(dict(inputs=pins))
    confirm(cached('prefix'),cached('prefixqr'))
    assert original.measure(cached('prefix'),False)[0].shape==(192,11,25)
    assert original.model.test()['no_lookahead']
    print('READY',len(pins),workers.available_gib(),flush=True)
    if dry:return
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),start_ns=time.time_ns(),
        inputs=pins,roles=ROLES,seconds=1200,bytes_max=64*2**20,cpus=workers.topology(),original_ledger=logs,
        diagnostic_only=True,fit_per_path=44,first_fits=0,primary=9,physics=0,optimizer_steps=0,actor_updates=0))
    OUT.mkdir()
    t.receipt([original.AUTH,*files,*original.SRC],OUT/'ORIGINALS.json')
def execute(role,d):
    if role=='audit':
        r=s.end('revisitqr');confirm(s.end('revisit'),r)
        data={'dev':s.end('solveqr')['data']}|{tag:q['data'] for tag,q in r.items()}
        for tag,x in data.items():
            ref=read(original.prior.OUT/'audit/RESULT.json')
            if tag!='dev':assert x['truth']==ref['retrospective'][tag]['Roll']['truth']
            assert all(set(z['methods'])==set(original.model.KEYS) for z in x['cuts'].values())
            for j,z in x['cuts'].items():
                for v in z['methods'].values():
                    for col,key in enumerate(('Tilt','Bound')):
                        u=np.array(v['scores'])[:,col];truth=np.array(x['truth'],bool)[:,0]
                        stats=v['safety'][key];allow=u>.05+1e-12
                        assert stats['lost']==np.flatnonzero(~allow&truth).tolist()
                        assert stats['unsafe']==np.flatnonzero(allow&~truth).tolist()
                        assert np.all(np.array(v['scores'])[:,0]>=np.array(v['scores'])[:,1]-1e-12)
        logs={k:ledger(original.OUT/k,read(original.OUT/k/'SAMPLING.json')) for k in ('prefix','prefixqr')}
        assert logs==d['original_ledger'];t.check_receipt(OUT/'ORIGINALS.json')
        return dict(state='AUDIT_PASS',data=data,frozen=s.end('freeze'),ledger={},earlier=logs,original_failure=True,
            diagnostic_only=True,go_new_layout=False,actor_updates=0,optimizer_steps=0,physics=0,solves_per_path=44)
    old=s.end;measure=original.measure
    def end(name):
        return cached(name) if name in ('prefix','prefixqr') else old(name)
    with patch.object(original,'measure',lambda z:measure(z,role in ('solveqr','revisitqr'))),patch.object(s,'end',end),patch.object(original,'OUT',OUT):
        # cached() must always point to the already completed evidence.
        return original.execute(role,d)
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

