"""T1008 fresh layouts. Keep the prior simulator, labels and independent auditors immutable."""
from pathlib import Path
import fcntl,sys,os,time,math,random,traceback
import numpy as np
import t992_trial as v
import t1008_pairs
v.plan=t1008_pairs
from unittest.mock import patch
from t992_trial import (fixed,base,leases,workers,plan,read,write,tracks,net,state,Actor,
                        FIT,ROLES,smt,CAP,cal,l,t)
HERE=Path(__file__).resolve()
D=base.DOC
E=HERE.parent
R=fixed.RUNS
OUT=R/'t1008_timing'
AUTH=D/'T1008_TIMING_AUTHORIZATION.json'
PROTO=v.PROTO=D/'T1008_TIMING_PROTOCOL.md'
SOURCES=v.SOURCES=D/'T1008_TIMING_SOURCES.md'
PRIOR=D/'T1006_CLEARANCE_AUTHORIZATION.json'
CHAIN=v.CHAIN=HERE.with_name('t1008_chain.sh')
for module in (v,v.pilot,v.w,v.legacy,v.oldrun):
    module.AUTH=AUTH;module.OUT=OUT
plan.OUT=plan.codec.OUT=OUT
v.HERE=HERE

def cards():
    u=random.Random(2026121608).uniform
    result={}
    for f in range(48):
        sign=(-1)**(f//6)
        x,y=u(-3.72,-2.61),u(-1.65,1.55)
        xf,xb=u(1.085,1.125),-u(.456,.486)
        midf,midb=u(.808,.822),u(1.068,1.090)
        vr=.219
        third=[x+u(2.38,2.66),y+sign*u(.67,.84)]
        goal=[x+u(1.015,1.125),y+u(-.075,.075)]
        radii=[u(.215,.234),u(.218,.237),.216]
        vf,vb=u(.198,.222),u(.232,.258)
        for n in range(4):
            dyf=midf+(.025 if n<2 else -.025)
            dyb=midb+(.035 if n%2==0 else -.035)
            org=[[x+xf,y+sign*(dyf+vr)],[x+xb,y-sign*(dyb+vr)],third]
            def path(v,s):return [[.5,0.,s*(2*vr-v)],[12.,0.,s*v]]
            paths=[path(vf,-sign),path(vb,sign),[[14.,.01,sign*.04]]]
            result[f'L{4*f+n:02d}']=dict(pose=[x,y,0.],goal=goal,org=org,paths=paths,radii=radii,
                family=f,layout=plan.GROUPS[n],limit=CAP,crossings=[1+dyf/vf,1+dyb/vb])
    return result

v.cards=cards

def register(dry):
    import torch
    assert not OUT.exists() and not AUTH.exists() and not (R/'t1009_transfer').exists()
    assert not (D/'T1009_TRANSFER_AUTHORIZATION.json').exists()
    check=net.check(torch)
    assert fixed.sha(PRIOR)=='07bde0e2868c65ad8870c50caaa263a84f81fcd5697c2432bfa2466d4a1d6e7a'
    prior=read(PRIOR);leases.verify_inputs(prior)
    for doc in (PRIOR,D/'T1007_SPLIT_AUTHORIZATION.json',D/'T998_RATE_AUTHORIZATION.json',D/'T997_RATE_AUTHORIZATION.json'):
        a=read(doc)
        assert fixed.base.service.startticks(a['service_pid'])!=a['service_ticks']
    assert plan.synthetic() and net.digest(state())==plan.STATE and tuple(net.SIGMA)==plan.SCALE
    assert workers.topology()==smt.topology() and plan.OUT==OUT and workers._resources()[0]==workers.CORES
    seals={name:fixed.sha(R/name/'LOCAL_READBACK.json') for name in
           ['t1006_pending','t1006_report','t1007_split','t1007_evidence']}
    assert seals['t1007_evidence']=='5591c0525b6bc71c34868c5b614fba862ecb56d32980ac0c73bdc5730844547d'
    assert seals['t1007_split']=='35b7f80e1e85f491ad41b392d3b3b0da7bfb55b1c4f4e19595740cc495702017'
    assert read(R/'t1007_split/audit/RESULT.json')['summary']['passed']
    assert fixed.sha(R/'t1007_split/estimate/RESULT.json')=='1bc360b4df6a1c9f0145bb43a7879a8bce320a54db0e6f66e702d47f0a1c21ad'
    assert fixed.base.service.startticks(30944)!='598933' and fixed.base.service.startticks(32088)!='627329'
    for name,h in seals.items():
        folder=fixed.RUNS/name
        assert fixed.sha(folder/'LOCAL_READBACK.json')==h
        t.check_receipt(folder/'LOCAL_READBACK.json')
        for f in folder.rglob('START.json'):
            identity=read(f);assert fixed.base.service.startticks(identity['pid'])!=identity['ticks']
    fresh=cards()
    assert len(fresh)==192 and len(set(tuple(c['pose']) for c in fresh.values()))==48
    assert len(set(tuple(c['goal']) for c in fresh.values()))==48
    for i in range(48):
        group=[fresh[f'L{4*i+j:02d}'] for j in range(4)]
        pos=[tracks(c)[1] for c in group]
        for e,(j,k) in enumerate(plan.EDGES):
            a,b=group[j],group[k]
            assert all(a[p]==b[p] for p in ('pose','goal','paths','radii'))
            factor=e//2
            assert a['paths'][1-factor]==b['paths'][1-factor]
            assert a['org'][1-factor]==b['org'][1-factor]
            diff=pos[j]-pos[k];assert np.max(abs(diff-diff[0]))<1.e-12
            assert abs(abs(diff[0,factor,1])-[.05,.07][factor])<1.e-12
            assert a['crossings'][factor]>b['crossings'][factor]
            assert a['crossings'][1-factor]==b['crossings'][1-factor]
    from types import SimpleNamespace
    for arm,cfg in [('T917',{}),('center',plan.centers()[0][2])]:
        assert not Actor(SimpleNamespace(torch=torch),arm,None,None,cfg).q.eps.any()
    for c in fresh.values():
        tracks(c)
        assert all(math.dist(c['org'][i],c['org'][j])>c['radii'][i]+c['radii'][j]
                   for i,j in [(0,1),(0,2),(1,2)])
    sources=[base.DOC/('T'+n+'_AUTHORIZATION.json') for n in
        ['916_YIELD','917_RISK','920_PAIR','921_DELAY','923_WINDOW','924_JOINT','927_TRIO',
        '928_TRIAL','931_REFRESH','934_TRIAL','938_SPEEDCHECK','939_ESCAPE','942_DUAL','945_CLEAR',
        '948_LEAD','949_TRANSFER','951_CROSS','952_TRIAL','955_TRIAL','956_JOINT','957_RETURN','958_SPEED',
        '959_PAIRED','962_SWEEP','963_RISK','965_POLICY','966_CONTROL','968_PAIR','969_SCALE','970_EARLY','971_RANK','973_MOTION','974_SEGMENT','975_EVENT','976_FEASIBLE','977_BREACH','978_POLICY','979_POLICY','980_LOCAL','982_LOCAL','983_TIMING','985_VISIBILITY','988_AXES_RECOVERY','990_TIMING']]
    sources.append(D/'T992_CROSS_RECOVERY_AUTHORIZATION.json')
    sources.append(D/'T994_EFFECT_AUTHORIZATION.json')
    sources.append(D/'T997_RATE_AUTHORIZATION.json')
    sources.append(D/'T1001_TIMING_REP_AUTHORIZATION.json')
    sources.append(D/'T1003_RISK_READOUT_AUTHORIZATION.json')
    sources.append(PRIOR)
    d=l.y.provenance(fresh,sources)
    d['inputs'].update(prior['inputs'])
    for f in [HERE,CHAIN,PROTO,SOURCES,Path(v.__file__),Path(plan.__file__),Path(plan.check.__file__),
              Path(workers.__file__),PRIOR,FIT,D/'NEXT_AFTER_T997.md',D/'T1005_SIGNAL_RESULTS.md',D/'T1005_SIGNAL_AUTHORIZATION.json',
              Path(plan.codec.__file__),D/'T997_RATE_PROTOCOL.md',D/'T998_RATE_PROTOCOL.md', E/'t1008_readback.py',
              E/'t992_readback.py',E/'t990_confirm.py',D/'T1007_SPLIT_RESULTS.md',D/'T1007_SPLIT_AUTHORIZATION.json',
              R/'t1007_split/estimate/RESULT.json',R/'t1007_split/audit/RESULT.json',E/'t1007_features.py',E/'t1007_model.py',E/'t1007_stats.py',*[R/k/'LOCAL_READBACK.json' for k in seals]]:
        k=base.pin(f);sha=fixed.sha(f)
        assert k not in d['inputs'] or d['inputs'][k]==sha
        d['inputs'][k]=sha
    d.update(layout_seed=2026121608,roles=ROLES,preflight=check,slots=plan.BINS,axes=list(plan.AXES),assignment=[plan.when(i) for i in range(192)],roots=192,centers=192,families=48,maximum=576*CAP,
             cap=CAP,policy=plan.STATE,bytes_max=960*2**20,optimizer_steps=0,resource=cal.resource(),cpus=smt.topology())
    leases.verify_inputs(d)
    print('READY',len(d['inputs']),check['policy'],d['resource'],d['min_gap'],flush=True)
    if not dry:
        assert set(range(8,16))==leases.resource_sample()[0]
        assert not (base.DOC/'T1009_TRANSFER_AUTHORIZATION.json').exists()
        d.update(service_pid=int(os.environ['STAGE_SERVICE_PID']),service_ticks=fixed.base.service.startticks(int(os.environ['STAGE_SERVICE_PID'])))
        write(AUTH,d);OUT.mkdir()
        print('REGISTERED',fixed.sha(AUTH),flush=True)

v.register=register

def ready():
    assert not AUTH.exists() and not OUT.exists()
    start=time.monotonic();since=None
    while time.monotonic()-start<600:
        now=time.monotonic()
        if workers._resources()[0]==workers.CORES and workers.available_gib()>=10:
            if since is None:since=now
            if now-since>=15:
                print('clean lease observed',now-since,'seconds',flush=True);return
        else:since=None
        time.sleep(1.)
    raise TimeoutError('no stable Stage CPU window')

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='ready':ready()
    elif sys.argv[1]=='worker':
        workers.worker(sys.argv[2],int(sys.argv[3]),v.assigned)
    else:
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            role=sys.argv[1]
            assert role in ['dry','prepare',*ROLES]
            assert not (OUT/role).exists() and not (OUT/'LOCAL_READBACK.json').exists()
            assert not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists()
            try:
                choose=workers.batch_plan
                with patch.object(workers,'batch_plan',lambda mem:choose(min(14.,mem))):v.run(role)
            except BaseException:
                import traceback
                if OUT.is_dir():write(OUT/('FAILURE_'+role+'.json'),dict(error=traceback.format_exc()))
                raise
