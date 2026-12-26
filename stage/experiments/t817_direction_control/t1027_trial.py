"""T1027 fresh layouts. Keep the prior simulator, labels and independent auditors immutable."""
from pathlib import Path
import fcntl,sys,os,time,math,random,traceback
import numpy as np
import t1027_engine as v
import t1027_pairs
v.plan=t1027_pairs
from unittest.mock import patch
from t1027_engine import (fixed,base,leases,workers,plan,read,write,tracks,net,state,
                        FIT,ROLES,smt,CAP,cal,l,t)
HERE=Path(__file__).resolve()
D=base.DOC
E=HERE.parent
R=fixed.RUNS
OUT=R/'t1027_intervention'
AUTH=D/'T1027_INTERVENTION_AUTHORIZATION.json'
PROTO=v.PROTO=D/'T1026_EARLY_PROTOCOL.md'
SOURCES=v.SOURCES=D/'T1026_EARLY_SOURCES.md'
PRIOR=D/'T1006_CLEARANCE_AUTHORIZATION.json'
CHAIN=v.CHAIN=HERE.with_name('t1027_chain.sh')
for module in (v,v.pilot,v.w,v.legacy,v.oldrun):
    module.AUTH=AUTH;module.OUT=OUT
plan.OUT=plan.codec.OUT=OUT
v.HERE=HERE

from functools import lru_cache
@lru_cache(None)
def alternate():
    params=read(FIT)['models']['ordinary_reward']['state']
    assert net.digest(params)==plan.ALT
    return params
class Actor:
    def __init__(self,L,arm,model,card,cfg):
        i=card['index'];sha=plan.policy(i)
        assert card['policy_sha']==sha
        if arm=='T917':cfg=dict(seed=None,sha=sha,fork=None)
        assert cfg['sha']==sha
        self.q=net.Policy(L.torch,state() if sha==plan.STATE else alternate(),None,CAP//100)
        self.q.eps=plan.perturb(cfg)
        assert net.digest(net.export(self.q.net))==sha
        self.ctrl=None;self.sat=[0,0];self.spin=0
    def command(self,k,x,pose,centers):
        assert k==len(self.q.draws)
        return self.q.step(x)
v.Actor=v.legacy.Actor=v.w.Actor=v.oldrun.Actor=Actor

def cards():
    u=random.Random(2026121627).uniform
    result={}
    for i in range(80):
        sign=(-1)**i;stress=(i//4)%2
        x,y=u(-3.72,-2.61),u(-1.65,1.55)
        xf=u(1.085,1.125)+.04*stress
        xb=-u(.456,.472)+.04 if stress else -u(.456,.486)
        dyf=u(.785,.845);vf=u(.181,.241)
        dyb=u(1.033,1.055) if stress else u(1.033,1.125)
        vb=u(.260,.281) if stress else u(.209,.281)
        vr=.219
        org=[[x+xf,y+sign*(dyf+vr)],[x+xb,y-sign*(dyb+vr)],[x+u(2.38,2.66),y+sign*u(.67,.84)]]
        goal=[x+u(1.015,1.125),y+u(-.075,.075)]
        radii=[u(.215,.234),u(.218,.237),.216]
        def path(v,s):return [[.5,0.,s*(2*vr-v)],[12.,0.,s*v]]
        paths=[path(vf,-sign),path(vb,sign),[[14.,.01,sign*.04]]]
        result[f'L{i:02d}']=dict(pose=[x,y,0.],goal=goal,org=org,paths=paths,radii=radii,
            family=i,index=i,policy_sha=plan.policy(i),long_shift=.04*stress,front_side=sign,
            layout=('ordinary','stress')[stress],limit=CAP,crossings=[1+dyf/vf,1+dyb/vb])
    return result
v.cards=cards
def register(dry):
    import torch,shutil
    from collections import Counter
    assert not OUT.exists() and not AUTH.exists() and shutil.disk_usage(R).free>41*2**30
    check=net.check(torch)
    G=D/'T1024_TIMING_AUTHORIZATION.json'
    assert fixed.sha(G)=='45684ce718d93b69bf7e8157f83a918bce1fcc96fc688e947485601ca23301bd'
    prior=read(G)
    for doc in (G,D/'T1025_TRANSFER_AUTHORIZATION.json',D/'T1026_EARLY_AUTHORIZATION.json'):
        a=read(doc);assert fixed.base.service.startticks(a['service_pid'])!=a['service_ticks']
    folder=R/'t1026_early';seal=folder/'LOCAL_READBACK.json';frozen=folder/'FROZEN.json'
    assert fixed.sha(seal)=='dbbc5249c8a07a95985cb412566e986c560edd39cb1d7e940c96080cfd1eccff'
    t.check_receipt(seal)
    assert read(folder/'audit/RESULT.json')['state']=='AUDIT_PASS' and read(folder/'audit/RESULT.json')['weights']==fixed.sha(frozen)
    for f in folder.rglob('START.json'):
        z=read(f);assert fixed.base.service.startticks(z['pid'])!=z['ticks']
    assert plan.synthetic() and net.digest(state())==plan.STATE and tuple(net.SIGMA)==plan.SCALE and net.digest(alternate())==plan.ALT
    assert workers.topology()==smt.topology() and plan.OUT==OUT and workers._resources()[0]==workers.CORES
    fresh=cards()
    cells=Counter((c['layout'],c['front_side'],c['policy_sha']) for c in fresh.values())
    assert len(cells)==8 and set(cells.values())=={10}
    assert len(set(tuple(c[k]) for c in fresh.values() for k in ['pose','goal']))==160
    from types import SimpleNamespace
    for i in (0,2):
        for arm,cfg in [('T917',{}),('center',plan.centers()[i][2])]:
            assert not Actor(SimpleNamespace(torch=torch),arm,None,fresh[f'L{i:02d}'],cfg).q.eps.any()
    for c in fresh.values():
        tracks(c)
        assert all(math.dist(c['org'][i],c['org'][j])>c['radii'][i]+c['radii'][j] for i,j in [(0,1),(0,2),(1,2)])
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
    sources.extend([PRIOR,D/'T1008_TIMING_AUTHORIZATION.json',D/'T1011_TIMING_AUTHORIZATION.json',D/'T1014_TIMING_AUTHORIZATION.json'])
    sources.append(D/'T1017_TIMING_AUTHORIZATION.json')
    sources.append(D/'T1020_TIMING_AUTHORIZATION.json')
    sources.append(G)
    d=l.y.provenance(fresh,sources)
    d['inputs'].update(prior['inputs'])
    for f in [HERE,CHAIN,PROTO,SOURCES,Path(v.__file__),Path(plan.__file__),Path(plan.check.__file__),E/'t1027_predict.py',
              E/'t1026_early.py',D/'T1026_EARLY_AUTHORIZATION.json',G,FIT,seal,frozen,folder/'audit/RESULT.json',R/'t1025_evidence/LOCAL_READBACK.json',
              R/'t1024_timing/LOCAL_READBACK.json',D/'T1025_JOINT_RESULTS.md',D/'T988_AXES_RESULTS.md',Path(workers.__file__),Path(plan.codec.__file__)]:
        k=base.pin(f);sha=fixed.sha(f)
        assert k not in d['inputs'] or d['inputs'][k]==sha
        d['inputs'][k]=sha
    d.update(layout_seed=2026121627,roles=ROLES,preflight=check,slots=plan.BINS,axes=list(plan.AXES),assignment=plan.SPEC,roots=80,centers=80,families=80,maximum=640*CAP,
             cap=CAP,policy=plan.STATE,policies=[plan.STATE,plan.ALT],per_start_policy=[plan.policy(i) for i in range(80)],bytes_max=960*2**20,optimizer_steps=0,resource=cal.resource(),cpus=smt.topology(),frozen=fixed.sha(frozen))
    leases.verify_inputs(d)
    print('READY',len(d['inputs']),check['policy'],d['resource'],d['min_gap'],flush=True)
    if not dry:
        assert set(range(8,16))==leases.resource_sample()[0]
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
                v.run(role)
            except BaseException:
                import traceback
                if OUT.is_dir():write(OUT/('FAILURE_'+role+'.json'),dict(error=traceback.format_exc()))
                raise
