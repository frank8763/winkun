"""Bounded readout trial over independently recounted fixed-policy traces."""
import fcntl
import os
from pathlib import Path
import sys
import time
import traceback

from t1002_timing_trial import dataset
import t1003_readback as fresh
from t1003_readback import D,E,R,s,t,plan,fixed,base,read,write
import t1004_risk_readout as probe

AUTH=D/'T1004_RISK_READOUT_AUTHORIZATION.json'
OUT=R/'t1004_risk_readout'
PRE=R/'t1004_risk_preflight'
OLD=R/'t997_rate'
OLD_AUTH=D/'T997_RATE_AUTHORIZATION.json'
FORECAST=R/'t998_rate/estimate/RESULT.json'
SOURCE=D/'T998_RATE_AUTHORIZATION.json'
PROTOCOL=D/'T1003_RISK_READOUT_PROTOCOL.md'
PRIOR=D/'T1002_TIMING_REP_AUTHORIZATION.json'
EARLIER=R/'t1002_timing_rep/estimate/RESULT.json'
FILES=[Path(__file__).resolve(),Path(probe.__file__),PROTOCOL,E/'t1004_risk_fixture.py',E/'t1004_chain.sh',
       D/'T1004_FROZEN_BASELINE_NOTE.md',E/'t1002_timing_trial.py',E/'t1002_probe.py',E/'t999_head.py',
       E/'t996_trace.py',E/'t986_memory.py']
CPU=14
last_check=0.


def guard():
    global last_check
    now=time.monotonic()
    if now-last_check>=.10:
        assert os.sched_getaffinity(0)=={CPU} and os.getenv('CUDA_VISIBLE_DEVICES')==''
        limit=now+120.
        while s.workers._resources()[0]!=s.workers.CORES:
            assert time.monotonic()<limit
            time.sleep(.25)
        last_check=time.monotonic()
    s.guard()


def register():
    guard()
    assert s.workers.topology()==s.smt.topology()
    assert not OUT.exists() and not AUTH.exists()
    assert fixed.sha(fresh.AUTH)==fresh.EXPECTED
    assert fixed.sha(OLD_AUTH)=='3cb72e9f0e1b5e700677615699eb496a8348a3bb7c18b49829f5f70975aabfba'
    assert fixed.sha(SOURCE)=='a2ed4a84061ca0fe56b67fb605a7d51f8918ef4212df28cac0ef0acc552fef94'
    assert fixed.sha(PRIOR)=='2b9859f0fc38f1c87b1842104e10e59d2542c80ec97d5edac194cb97cf9d555b'
    a,_,_=fresh.prior()
    detail=read(fresh.REPORT/'DETAIL.json')
    assert detail['eligible'] and detail['state']=='COLD_RECOUNT_PASS'
    assert detail['auth']==fresh.EXPECTED and detail['totals']==a['totals'] and a['missing']==0
    fresh_config=read(fresh.AUTH)
    old=read(SOURCE)
    assert fixed.base.service.startticks(old['service_pid'])!=old['service_ticks']
    prev=read(FORECAST.parents[1]/'audit/RESULT.json')
    assert prev['state']=='AUDIT_PASS' and prev['sha']==fixed.sha(FORECAST)
    prev_probe=read(EARLIER.parents[1]/'audit/RESULT.json')
    assert prev_probe['state']=='AUDIT_PASS' and prev_probe['sha']==fixed.sha(EARLIER)
    pre=read(PRE/'RESULT.json')
    assert pre['synthetic_pass'] and pre['solves']==144 and pre['maximum']<=probe.TOL
    inputs=dict(fresh_config['inputs'])
    for file,hash_value in old['inputs'].items():
        assert inputs.setdefault(file,hash_value)==hash_value
    for file in [fresh.OUT/'LOCAL_READBACK.json',OLD/'LOCAL_READBACK.json',fresh.REPORT/'LOCAL_READBACK.json',
                 FORECAST.parents[1]/'LOCAL_READBACK.json',EARLIER.parents[1]/'LOCAL_READBACK.json',
                 PRE/'LOCAL_READBACK.json']:
        t.check_receipt(file)
        inputs[base.pin(file)]=fixed.sha(file)
        for m in read(file)['members']:
            assert inputs.setdefault(m['path'],m['sha256'])==m['sha256']
    for f in [*FILES,fresh.AUTH,SOURCE,OLD_AUTH,FORECAST,PRIOR,EARLIER,fresh.s.FIT]:
        inputs[base.pin(f)]=fixed.sha(f)
    s.leases.verify_inputs(dict(inputs=inputs))
    used=sum(f.stat().st_size for p in (fresh.OUT,fresh.REPORT,PRE) for f in p.rglob('*') if f.is_file())
    assert used+32*2**20<2**30
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(inputs=inputs,service_pid=pid,service_ticks=fixed.base.service.startticks(pid),
          test=fresh.EXPECTED,train=fixed.sha(OLD_AUTH),model=fixed.sha(SOURCE),size=used,
          physical=0,optimizer_steps=0,actor_updates=0,solves_per_path=144,cpu=CPU))
    OUT.mkdir()
    print('T1004 REGISTERED',fixed.sha(AUTH),len(inputs),flush=True)


def center_independent(rows,cold):
    data=read(fresh.OUT/'score/RESULT.json')['rows'][:192]
    for x,r in zip(rows,data,strict=True):
        guard()
        assert x['key']==r['key'] and r['arm']=='center'
        if cold:
            _,p,g=plan.load(fixed.ROOT/r['source'])
            safe=bool(p[-1,4] and not p[-1,3] and not p[-1,6] and g[:,20:23].min()>=.05)
            assert r['clear']==safe
        else:
            safe=r['clear']
        x['center']=safe
    assert sum(x['center'] for x in rows)==read(fresh.REPORT/'DETAIL.json')['by_arm']['center']['clear']


def preflight():
    from t1004_risk_fixture import exercise
    assert not PRE.exists() and not AUTH.exists() and not OUT.exists()
    guard()
    PRE.mkdir()
    result=exercise(PRE,write,read,guard)
    write(PRE/'RESULT.json',result)
    t.receipt([*FILES,*sorted(f for f in PRE.iterdir() if f.is_file())],PRE/'LOCAL_READBACK.json')
    print('T1004 PREFLIGHT',result,flush=True)


def run(role):
    guard()
    if role=='preflight':
        return preflight()
    if role=='prepare':
        return register()
    spec=read(AUTH)
    s.leases.verify_inputs(spec)
    assert fixed.base.service.startticks(spec['service_pid'])==spec['service_ticks']
    assert int(os.environ['STAGE_SERVICE_PID'])==spec['service_pid']
    assert not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists()
    s.pilot.OUT,s.pilot.AUTH=OUT,AUTH
    if role=='close':
        a=s.end('audit')
        assert a['state']=='AUDIT_PASS' and a['sha']==fixed.sha(OUT/'estimate/RESULT.json')
        files=[AUTH,*FILES,*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<32*2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('T1004 READBACK',a['maximum'],len(files),flush=True)
        return

    def compute():
        cold=(role=='audit')
        prior=dataset(OLD,OLD_AUTH,cold)
        rows=dataset(fresh.OUT,fresh.AUTH,cold)
        center_independent(rows,cold)
        result=probe.run(prior,rows,read(FORECAST),read(EARLIER)['weights'],cold,guard)
        assert result['solves']==144
        if not cold:
            return result
        observed=s.end('estimate')
        error=probe.compare(observed,result)
        return dict(state='AUDIT_PASS',sha=fixed.sha(OUT/'estimate/RESULT.json'),maximum=error,
                    **{k:result[k] for k in ('summary','solves','actor_updates',
                                              'optimizer_steps','physical','missing')})
    s.l.record(OUT/role,compute)
    print('T1004',role,'complete',flush=True)


if __name__=='__main__':
    assert __debug__
    with (R/'.stage_writer.lock').open('rb') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        role=sys.argv[1]
        assert role in ('preflight','prepare','estimate','audit','close')
        assert not (OUT/role).exists() and not (OUT/'LOCAL_READBACK.json').exists()
        try:
            run(role)
        except BaseException:
            if OUT.is_dir() and not (OUT/'LOCAL_READBACK.json').exists():
                write(OUT/f'FAILURE_{role}.json',dict(error=traceback.format_exc()))
            raise
