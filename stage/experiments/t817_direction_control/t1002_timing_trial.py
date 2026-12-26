"""Frozen tests of the T1000 mechanism, with separate estimate and audit processes."""
import fcntl
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import t1001_readback as fresh
import t1002_probe as probe
from t1001_readback import D,E,R,s,t,plan,fixed,base,read,write

AUTH=D/'T1002_TIMING_REP_AUTHORIZATION.json'
OUT=R/'t1002_timing_rep'
PRE=R/'t1002_timing_preflight'
OLD=R/'t997_rate'
OLD_AUTH=D/'T997_RATE_AUTHORIZATION.json'
FORECAST=R/'t998_rate/estimate/RESULT.json'
SOURCE=D/'T998_RATE_AUTHORIZATION.json'
PROTOCOL=D/'T1001_TIMING_REP_PROTOCOL.md'
FILES=[Path(__file__).resolve(),Path(probe.__file__),PROTOCOL,D/'T1002_TIMING_READOUT_NOTE.md',E/'t1002_timing_fixture.py',
       E/'t1002_chain.sh',E/'t999_head.py',E/'t996_trace.py',E/'t986_memory.py']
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
    a,score,_=fresh.prior()
    detail=read(fresh.REPORT/'DETAIL.json')
    assert detail['eligible'] and detail['state']=='COLD_RECOUNT_PASS'
    assert detail['auth']==fresh.EXPECTED and detail['totals']==a['totals'] and a['missing']==0
    verify_timing_support=read(fresh.AUTH)
    old=read(SOURCE)
    assert fixed.base.service.startticks(old['service_pid'])!=old['service_ticks']
    prev=read(FORECAST.parents[1]/'audit/RESULT.json')
    assert prev['state']=='AUDIT_PASS' and prev['sha']==fixed.sha(FORECAST)
    pre=read(PRE/'RESULT.json')
    assert pre['synthetic_pass'] and pre['solves']==252 and pre['maximum']<=probe.TOL
    inputs=dict(verify_timing_support['inputs'])
    inputs.update(old['inputs'])
    for file in [fresh.OUT/'LOCAL_READBACK.json',OLD/'LOCAL_READBACK.json',fresh.REPORT/'LOCAL_READBACK.json',
                 FORECAST.parents[1]/'LOCAL_READBACK.json',PRE/'LOCAL_READBACK.json']:
        t.check_receipt(file)
        inputs[base.pin(file)]=fixed.sha(file)
        for m in read(file)['members']:
            assert inputs.setdefault(m['path'],m['sha256'])==m['sha256']
    for f in [*FILES,fresh.AUTH,SOURCE,OLD_AUTH,FORECAST,fresh.s.FIT]:
        inputs[base.pin(f)]=fixed.sha(f)
    s.leases.verify_inputs(dict(inputs=inputs))
    used=sum(f.stat().st_size for p in (fresh.OUT,fresh.REPORT,PRE) for f in p.rglob('*') if f.is_file())
    assert used+32*2**20<2**30
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(inputs=inputs,service_pid=pid,service_ticks=fixed.base.service.startticks(pid),
          test=fresh.EXPECTED,train=fixed.sha(OLD_AUTH),model=fixed.sha(SOURCE),size=used,
          physical=0,optimizer_steps=0,actor_updates=0,solves_per_path=252,cpu=CPU))
    OUT.mkdir()
    print('T1002 REGISTERED',fixed.sha(AUTH),len(inputs),flush=True)


def crossing(card,cold):
    saved=card['crossings']
    if not cold:
        return saved
    result=[]
    for j in (0,1):
        first,second=card['paths'][j]
        assert first[0]==.5 and second[0]==12.
        distance=card['pose'][1]-card['org'][j][1]
        c=.5+(distance-.5*first[2])/second[2]
        assert 1.<c<12. and abs(c-saved[j])<1.e-12
        result.append(c)
    return result


def dataset(folder,auth,cold):
    d=read(auth)
    data=read(folder/'score/RESULT.json')
    independent=read(folder/'audit/RESULT.json')
    assert independent['score_sha']==fixed.sha(folder/'score/RESULT.json')
    assert independent['analysis']==data['analysis'] and not independent['missing']
    assert independent['analysis']['support']['eligible'] and independent['totals']['n']==576
    all_rows=data['rows']
    out=[]
    for i,row in enumerate(data['analysis']['table']):
        guard()
        key=f'L{i:02d}'
        center=all_rows[i]
        assert row['key']==center['key']==key and center['arm']=='center'
        assert row['family']==i//4 and row['side']==plan.GROUPS[i%4]
        side=row['drive']
        k=side['k']
        assert k==5
        root=fixed.ROOT/center['source']
        if cold:
            x,_,_=plan.load(root)
            x=x['states'][:k+1]
        else:
            with np.load(root/'trace.npz',allow_pickle=False) as trace:
                x=trace['states'][:k+1]
        actions,cost,safety=[],[],[]
        for j,arm in enumerate(('drive_a','drive_b')):
            measured=all_rows[side['first']+j]
            assert measured['arm']==arm and measured['key']==key and measured['k']==k
            if cold:
                z,b,g=plan.load(fixed.ROOT/measured['source'])
                assert np.array_equal(z['states'][:k+1],x)
                assert float(g[:501,20:23].min())==side['prefix_min']
                act=z['actions'][k].tolist()
                gap=0. if bool(b[-1,3]) else float(g[k*100:,20:23].min())
                c=float(np.clip(1.-gap/.1,0.,1.))
                safe=bool(b[-1,4] and not b[-1,3] and not b[-1,6] and g[:,20:23].min()>=.05)
                assert act==measured['action'] and c==measured['cost'] and safe==measured['clear']
            else:
                act,c,safe=measured['action'],measured['cost'],measured['clear']
            actions.append(act)
            cost.append(c)
            safety.append(safe)
        assert cost==side['cost'] and safety==side['clear']
        out.append(dict(x=x,key=key,crossing=crossing(d['cards'][key],cold),actions=actions,
                        prefix=side['prefix_min'],cost=cost,safe=safety))
    assert len(out)==192
    edge=probe.physical(out,cold)
    for name in ('reverse','same'):
        assert edge[name].tolist()==independent['analysis']['support'][name]
    return out


def preflight():
    from t1002_timing_fixture import exercise
    assert not PRE.exists() and not AUTH.exists() and not OUT.exists()
    guard()
    PRE.mkdir()
    result=exercise(PRE,write,read,guard)
    write(PRE/'RESULT.json',result)
    t.receipt([*FILES,*sorted(f for f in PRE.iterdir() if f.is_file())],PRE/'LOCAL_READBACK.json')
    print('T1002 PREFLIGHT',result,flush=True)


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
        print('T1002 READBACK',a['maximum'],len(files),flush=True)
        return

    def compute():
        cold=(role=='audit')
        prior=dataset(OLD,OLD_AUTH,cold)
        new=dataset(fresh.OUT,fresh.AUTH,cold)
        result=probe.run(prior,new,read(FORECAST),s.state(),cold,guard)
        if not cold:
            return result
        observed=s.end('estimate')
        error=probe.compare(observed,result)
        return dict(state='AUDIT_PASS',sha=fixed.sha(OUT/'estimate/RESULT.json'),maximum=error,
                    **{k:result[k] for k in ('summary','coverage','full','solves','actor_updates',
                                              'optimizer_steps','physical','missing')})
    s.l.record(OUT/role,compute)
    print('T1002',role,'complete',flush=True)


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
