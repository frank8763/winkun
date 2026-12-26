"""T1024 fresh layouts. Keep the prior simulator, labels and independent auditors immutable."""
from pathlib import Path
import fcntl,sys,os,time,math,random,traceback
import numpy as np
import t992_trial as v
import t1024_pairs
v.plan=t1024_pairs
from unittest.mock import patch
from t992_trial import (fixed,base,leases,workers,plan,read,write,tracks,net,state,Actor,
                        FIT,ROLES,smt,CAP,cal,l,t)
HERE=Path(__file__).resolve()
D=base.DOC
E=HERE.parent
R=fixed.RUNS
OUT=R/'t1024_timing'
AUTH=D/'T1024_TIMING_AUTHORIZATION.json'
PROTO=v.PROTO=D/'T1023_JOINT_PROTOCOL.md'
SOURCES=v.SOURCES=D/'T1023_JOINT_SOURCES.md'
PRIOR=D/'T1006_CLEARANCE_AUTHORIZATION.json'
CHAIN=v.CHAIN=HERE.with_name('t1024_chain.sh')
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
        i=card['family']*4;sha=plan.policy(i)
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
    u=random.Random(2026121624).uniform
    result={}
    for f in range(48):
        sign=(-1)**(f//6)
        x,y=u(-3.72,-2.61),u(-1.65,1.55)
        xf,xb=u(1.085,1.125),-u(.456,.486)
        shift=.040*((f//4)%2)
        xf+=shift;xb+=shift
        midf,midb=u(.808,.822),u(1.068,1.090)
        vr=.219
        third=[x+u(2.38,2.66),y+sign*u(.67,.84)]
        goal=[x+u(1.015,1.125),y+u(-.075,.075)]
        radii=[u(.215,.234),u(.218,.237),.216]
        cf,cb=u(.198,.222),u(.232,.258)
        for n in range(4):
            ds=1 if n<2 else -1
            dv=1 if n%2 else -1
            dyf=midf+(.025*ds if f%2==0 else 0.)
            dyb=midb+(.035*ds if f%2 else 0.)
            vf=cf+(.020*dv if f%2==0 else 0.)
            vb=cb+(.023*dv if f%2 else 0.)
            org=[[x+xf,y+sign*(dyf+vr)],[x+xb,y-sign*(dyb+vr)],third]
            def path(v,s):return [[.5,0.,s*(2*vr-v)],[12.,0.,s*v]]
            paths=[path(vf,-sign),path(vb,sign),[[14.,.01,sign*.04]]]
            result[f'L{4*f+n:02d}']=dict(pose=[x,y,0.],goal=goal,org=org,paths=paths,radii=radii,
                family=f,policy_sha=plan.policy(4*f),long_shift=shift,layout=plan.GROUPS[n],limit=CAP,crossings=[1+dyf/vf,1+dyb/vb])
    return result

v.cards=cards

def register(dry):
    import torch
    assert not OUT.exists() and not AUTH.exists() and not (R/'t1025_transfer').exists()
    assert not (D/'T1025_TRANSFER_AUTHORIZATION.json').exists()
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
    assert fixed.sha(D/'T1008_TIMING_AUTHORIZATION.json')=='a5fe640cc75dcf812a119cf19f0919f4094b8244f8263ada742bc1328df98603'
    for f in ('T1008_TIMING','T1009_TRANSFER','T1010_DIRECT'):
        z=read(D/(f+'_AUTHORIZATION.json'))
        assert fixed.base.service.startticks(z['service_pid'])!=z['service_ticks']
    for name,h in [('t1009_evidence','e55ba8477c058dff9fd1db4581be414335a9e9e9ec9c0a853e8a6aaaa5e87a72'),
                   ('t1010_direct','8d4b588cc09a72590004dd7e7697eb5e7d5c855dada50d92b7f2165a4236f54c')]:
        seals[name]=h
        assert fixed.sha(R/name/'LOCAL_READBACK.json')==h
        t.check_receipt(R/name/'LOCAL_READBACK.json')
    assert read(R/'t1010_direct/AUDIT.json')['state']=='AUDIT_PASS'
    assert fixed.sha(R/'t1010_direct/WEIGHTS.json')=='b466b2fdfd47c107edbff762e101617bd44873a8b3ebf187b1d312a075608be1'
    for f in ('T1011_TIMING','T1012_TRANSFER','T1013_JOINT','T1014_TIMING','T1015_TRANSFER','T1016_RESPONSE'):
        z=read(D/(f+'_AUTHORIZATION.json'))
        assert fixed.base.service.startticks(z['service_pid'])!=z['service_ticks']
    for name,h in [('t1012_evidence','a54bddd11417eaba5b8b9717003b2dc1400f211cbc4b3316136cef6b1241fd3a'),
                   ('t1015_evidence','fa71090a6053e0ae66bd435985ff9d9eff80d0faf9f3e9c634b948bbd26d6642'),('t1016_response','0a6f90d0d9d50681ece3b059fc17b7bd247021cdc672ca68f4881603a5c59398')]:
        seals[name]=h
        assert fixed.sha(R/name/'LOCAL_READBACK.json')==h
        t.check_receipt(R/name/'LOCAL_READBACK.json')
    assert read(R/'t1016_response/AUDIT.json')['state']=='AUDIT_PASS'
    assert fixed.sha(R/'t1016_response/WEIGHTS.json')=='0b21d6f6776539e20fdefaeb793bcd3376662259fd8938f65ff13bc4769f87d1'
    for name in ['T1017_TIMING','T1018_TRANSFER','T1019_ALIGNMENT']:
        rec=read(D/(name+'_AUTHORIZATION.json'))
        assert fixed.base.service.startticks(rec['service_pid'])!=rec['service_ticks']
    for name,h in [('t1018_evidence','2bddc21778519e50de88b04b9dbeb723df900d760e7d3ff564a19f6187c97487'),('t1019_alignment','dec91f78f3a57050708ee5591f3d535eb2cd2bff3db2c208e31d9230ae0312d0')]:
        seals[name]=h
        assert fixed.sha(R/name/'LOCAL_READBACK.json')==h
        t.check_receipt(R/name/'LOCAL_READBACK.json')
    a=read(R/'t1019_alignment/AUDIT.json')
    assert a['state']=='AUDIT_PASS' and a['weights']==fixed.sha(R/'t1019_alignment/WEIGHTS.json') and a['matched']==fixed.sha(R/'t1019_alignment/MATCHED.json')
    assert not a['actor_updates']
    for name in ['T1020_TIMING','T1021_TRANSFER','T1022_CHORD','T1023_JOINT']:
        z=read(D/(name+'_AUTHORIZATION.json'))
        assert fixed.base.service.startticks(z['service_pid'])!=z['service_ticks']
    for name,h in [('t1021_evidence','c8253c28a34328c0f2f00e8208a5e361965c56d1b851c1f41f4d280612bebcd4'),
                   ('t1022_evidence','fa1c52bff109fa53e91ec5ef84638cadfa309fac082867e788272ed486c41d9e'),
                   ('t1023_joint','4db861492241ca1a5bd210cd702c0c17da23661915553e7b7513ea938152b4e6')]:
        seals[name]=h
        assert fixed.sha(R/name/'LOCAL_READBACK.json')==h
        t.check_receipt(R/name/'LOCAL_READBACK.json')
    z=read(R/'t1023_joint/AUDIT.json')
    assert z['state']=='AUDIT_PASS' and z['weights']==fixed.sha(R/'t1023_joint/JOINT.json') and not z['actor_updates']
    assert fixed.sha(FIT)=='19a93bc9175647a957cbfb9c0fe1397164253f5d357a76a29b531b0a2b151ae1'
    assert net.digest(alternate())==plan.ALT and plan.STATE!=plan.ALT
    fresh=cards()
    from collections import Counter
    cells=Counter((v0['family']%2,v0['policy_sha'],v0['long_shift']) for v0 in fresh.values())
    assert len(cells)==8 and set(cells.values())=={24}
    assert len(fresh)==192 and len(set(tuple(c['pose']) for c in fresh.values()))==48
    assert len(set(tuple(c['goal']) for c in fresh.values()))==48
    for i in range(48):
        group=[fresh[f'L{4*i+j:02d}'] for j in range(4)]
        pos=[tracks(c)[1] for c in group]
        for e,(j,k) in enumerate(plan.EDGES):
            a,b=group[j],group[k]
            assert all(a[p]==b[p] for p in ('pose','goal','radii'))
            factor=i%2
            for h in (1-factor,2):
                assert a['paths'][h]==b['paths'][h] and a['org'][h]==b['org'][h]
            if e<2:
                assert a['paths']==b['paths']
                diff=pos[j]-pos[k]
                assert np.max(abs(diff-diff[0]))<1.e-12
                assert abs(abs(diff[0,factor,1])-[.05,.07][factor])<1.e-12
            else:
                assert a['org']==b['org']
                assert abs(abs(b['paths'][factor][1][2])-abs(a['paths'][factor][1][2])-[.04,.046][factor])<1e-12
            assert a['crossings'][factor]>b['crossings'][factor]
            assert a['crossings'][1-factor]==b['crossings'][1-factor]
        assert group[1]['crossings'][i%2]<group[2]['crossings'][i%2]
    from types import SimpleNamespace
    for idx in (0,8):
        for arm,cfg in [('T917',{}),('center',plan.centers()[idx][2])]:
            assert not Actor(SimpleNamespace(torch=torch),arm,None,fresh[f'L{idx:02d}'],cfg).q.eps.any()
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
    sources.extend([PRIOR,D/'T1008_TIMING_AUTHORIZATION.json',D/'T1011_TIMING_AUTHORIZATION.json',D/'T1014_TIMING_AUTHORIZATION.json'])
    sources.append(D/'T1017_TIMING_AUTHORIZATION.json')
    sources.append(D/'T1020_TIMING_AUTHORIZATION.json')
    d=l.y.provenance(fresh,sources)
    d['inputs'].update(prior['inputs'])
    for f in [HERE,CHAIN,PROTO,SOURCES,E/'t1023_joint.py',E/'t1023_law.py',D/'T1023_JOINT_AUTHORIZATION.json',
              R/'t1023_joint/JOINT.json',D/'T1019_ALIGNMENT_PROTOCOL.md',D/'T1021_TRANSFER_AUTHORIZATION.json',D/'T1022_CHORD_AUTHORIZATION.json',E/'t1019_alignment.py',E/'t1019_geometry.py',D/'T1019_ALIGNMENT_AUTHORIZATION.json',
              R/'t1019_alignment/WEIGHTS.json',R/'t1019_alignment/MATCHED.json',D/'T1016_RESPONSE_PROTOCOL.md',D/'T1018_TRANSFER_AUTHORIZATION.json',D/'T1015_TRANSFER_AUTHORIZATION.json',E/'t1016_response.py',R/'t1016_response/WEIGHTS.json',D/'T1016_RESPONSE_AUTHORIZATION.json',D/'T1011_TIMING_PROTOCOL.md',D/'T1012_TRANSFER_AUTHORIZATION.json',R/'t1010_direct/WEIGHTS.json',D/'T1010_DIRECT_AUTHORIZATION.json',D/'T1010_DIRECT_SOURCES.md',D/'T1009_TRANSFER_AUTHORIZATION.json',Path(v.__file__),Path(plan.__file__),Path(plan.check.__file__),
              Path(workers.__file__),PRIOR,FIT,D/'NEXT_AFTER_T997.md',D/'T1005_SIGNAL_RESULTS.md',D/'T1005_SIGNAL_AUTHORIZATION.json',
              Path(plan.codec.__file__),D/'T997_RATE_PROTOCOL.md',D/'T998_RATE_PROTOCOL.md', E/'t1024_readback.py',
              E/'t992_readback.py',E/'t990_confirm.py',D/'T1007_SPLIT_RESULTS.md',D/'T1007_SPLIT_AUTHORIZATION.json',
              R/'t1007_split/estimate/RESULT.json',R/'t1007_split/audit/RESULT.json',E/'t1007_features.py',E/'t1007_model.py',E/'t1007_stats.py',*[R/k/'LOCAL_READBACK.json' for k in seals]]:
        k=base.pin(f);sha=fixed.sha(f)
        assert k not in d['inputs'] or d['inputs'][k]==sha
        d['inputs'][k]=sha
    d.update(layout_seed=2026121624,roles=ROLES,preflight=check,slots=plan.BINS,axes=list(plan.AXES),assignment=[plan.when(i) for i in range(192)],roots=192,centers=192,families=48,maximum=576*CAP,
             cap=CAP,policy=plan.STATE,policies=[plan.STATE,plan.ALT],per_start_policy=[plan.policy(i) for i in range(192)],bytes_max=960*2**20,optimizer_steps=0,resource=cal.resource(),cpus=smt.topology())
    leases.verify_inputs(d)
    print('READY',len(d['inputs']),check['policy'],d['resource'],d['min_gap'],flush=True)
    if not dry:
        assert set(range(8,16))==leases.resource_sample()[0]
        assert not (base.DOC/'T1025_TRANSFER_AUTHORIZATION.json').exists()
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

