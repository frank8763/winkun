"""T1058 independent layouts. Keep the prior simulator, labels and independent auditors immutable."""
from pathlib import Path
import fcntl,sys,os,time,math,random,traceback
import numpy as np
import t1058_engine as v
import t1058_pairs
v.plan=t1058_pairs
from unittest.mock import patch
from t1058_engine import (fixed,base,leases,workers,plan,read,write,tracks,net,state,
                        FIT,ROLES,smt,CAP,cal,l,t)
HERE=Path(__file__).resolve()
D=base.DOC
E=HERE.parent
R=fixed.RUNS
OUT=R/'t1058_factor'
AUTH=D/'T1058_FACTOR_AUTHORIZATION.json'
PROTO=v.PROTO=D/'T1058_FACTOR_PROTOCOL.md'
SOURCES=v.SOURCES=D/'T1058_FACTOR_SOURCES.md'
PRIOR=D/'T1006_CLEARANCE_AUTHORIZATION.json'
CHAIN=v.CHAIN=HERE.with_name('t1058_chain.sh')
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
        action=self.q.step(x)
        if k==4:v.cal30.CENTER=self.q.means[4].copy()
        return action
v.Actor=v.legacy.Actor=v.w.Actor=v.oldrun.Actor=Actor

def cards():
    u=random.Random(2026121758).uniform
    result={}
    for f in range(8):
        stress=(0,1,2,2)[(f//2)%4]
        x,y=u(-3.72,-2.61),u(-1.65,1.55)
        dyf=u(1.005,1.055);dyb=u(1.438,1.470)
        radii=[u(.215,.234),u(.218,.237),.216]
        p1=u(.197,.257);p2=u(.234,.256)
        speeds1=[u(.181,.191),u(.231,.241)];speeds2=[u(.209,.224),u(.271,.281)]
        vf=speeds1[0 if stress==2 else 1];vb=speeds2[1]
        xf=.430+.275+(radii[0]+.050)*math.hypot(1,.058/vf)+(.270+dyf-.5*p1-3.1*vf)*.058/vf
        xf+=(-.006,.006,-.024)[stress]+u(-.002,.002)
        xb=.275-.430-(radii[1]+.050)*math.hypot(1,.046/vb)+(dyb-p2-2.6*vb-.270)*.046/vb
        xb+=u(-.003,.003)
        org=[[x+xf,y+dyf],[x+xb,y-dyb],[x+u(2.38,2.66),y+u(.67,.84)]]
        goal=[x+u(1.015,1.125),y+u(-.075,.075)]
        for v0 in range(4):
            vf=speeds1[v0//2];vb=speeds2[v0%2]
            for side in (0,1):
                i=8*f+2*v0+side;sign=(-1)**side
                result[f'L{i:02d}']=dict(pose=[x,y*sign,0.],goal=[goal[0],goal[1]*sign],org=[[a,b*sign] for a,b in org],
                    paths=[[[.5,0.,-sign*p1],[12.,0.,-sign*vf]],[[1.,0.,sign*p2],[12.,0.,sign*vb]],[[14.,.01,sign*.04]]],
                    radii=radii,family=f,variant=v0,index=i,policy_sha=plan.policy(i),front_side=sign,
                    layout=('ordinary','transition','stress')[stress],limit=CAP)
    return result
v.cards=cards
def register(dry):
    import torch,shutil
    from collections import Counter
    assert not OUT.exists() and not AUTH.exists() and shutil.disk_usage(R).free>41*2**30
    check=net.check(torch)
    G=D/'T1027_INTERVENTION_AUTHORIZATION.json'
    assert fixed.sha(G)=='acb77ccbb4e55dcce39bbd9c2591bfbdcc0e173802722d7c23d05d689237b9fb'
    I=D/'T1029_MATCHED_AUTHORIZATION.json'
    assert fixed.sha(I)=='65c2af045d3dc33058bb2b94def6ea6dbe24ed9c8eb7e9374844582644746095'
    prior=read(I)
    for folder0,sha0 in [('t1029_matched','47e585328a3b1689ebdd0e1bbf2af307a1a7e45eeb2055382f48693476e0627c'),('t1029_evidence','ab76db3393e20b79e1e1216077d3018ce8162281a4f29d09526c7a93f12fe1b7')]:
        p0=R/folder0
        assert fixed.sha(p0/'LOCAL_READBACK.json')==sha0
        t.check_receipt(p0/'LOCAL_READBACK.json')
        for f0 in p0.rglob('START.json'):
            z0=read(f0);assert fixed.base.service.startticks(z0['pid'])!=z0['ticks']
    for doc in (G,I,D/'T1028_COUPLING_AUTHORIZATION.json'):
        a=read(doc);assert fixed.base.service.startticks(a['service_pid'])!=a['service_ticks']
    folder=R/'t1028_coupling';seal=folder/'LOCAL_READBACK.json'
    assert fixed.sha(seal)=='b97bb0bb7f1e57ecf1ce909596bee8fe9a35e14fba545a9f04a118c53518c5ae'
    t.check_receipt(seal)
    assert read(folder/'audit/RESULT.json')['state']=='AUDIT_PASS' and all(g['stable'] for g in read(folder/'audit/RESULT.json')['groups'])
    for f in folder.rglob('START.json'):
        z=read(f);assert fixed.base.service.startticks(z['pid'])!=z['ticks']
    assert plan.synthetic() and net.digest(state())==plan.STATE and tuple(net.SIGMA)==plan.SCALE and net.digest(alternate())==plan.ALT
    assert workers.topology()==smt.topology() and plan.OUT==OUT and workers._resources()[0]==workers.CORES
    for nm,sha in [('t1030_mirror','86bf49bc4bb8d2b98da9b864582b90121fc16e10df3c2d5c1d31b7f650481f6d'),('t1031_evidence','f7bcf6095821ef371f759dc089e03fcaa87aa3cedb39c8ee9dcd604191831fc9')]:
        old=R/nm
        assert fixed.sha(old/'LOCAL_READBACK.json')==sha
        t.check_receipt(old/'LOCAL_READBACK.json')
        for st in old.rglob('START.json'):
            ident=read(st);assert fixed.base.service.startticks(ident['pid'])!=ident['ticks']
    for path,sha in [('t1032_factor','e0e862b9362d2093c3f1b290d16156160b6febbda9562be236c3725118f73e40'),('t1033_accounting','0236c8da90b0a1ba173e831d502be3bc352605cbb1135195437b60e9a5f1b323')]:
        p=R/path/'LOCAL_READBACK.json';assert fixed.sha(p)==sha;t.check_receipt(p)
    for path in ['t1032_factor','t1033_evidence','t1033_reconciliation','t1033_accounting']:
        for file in (R/path).rglob('START.json'):
            ident=read(file);assert fixed.base.service.startticks(ident['pid'])!=ident['ticks']
    fresh=cards()
    cells=Counter((c['layout'],c['front_side'],c['policy_sha']) for c in fresh.values())
    assert len(cells)==12 and set(cells.values())=={4,8}
    assert len(set(tuple(c[k]) for c in fresh.values() for k in ['pose','goal']))==32
    for f in range(32):
        a,b=[fresh[f'L{j:02d}'] for j in (2*f,2*f+1)]
        assert a['policy_sha']==b['policy_sha'] and a['family']==b['family']==f//4
        np.testing.assert_array_equal(tracks(a)[1][:,:3,:]*[1.,-1.],tracks(b)[1][:,:3,:])
    from types import SimpleNamespace
    for i in (0,8):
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
    sources.extend([D/'T1024_TIMING_AUTHORIZATION.json',G,I])
    ref30=D/'T1030_MIRROR_AUTHORIZATION.json'
    ref32=D/'T1032_FACTOR_AUTHORIZATION.json'
    ref34=D/'T1034_FACTOR_AUTHORIZATION.json'
    sources.extend([ref30,ref32,ref34]+[D/f'T{n}_FACTOR_AUTHORIZATION.json' for n in (1037,1040,1044)])
    for name,sha in [('t1040_factor','dd4d2413e6b916cd73014c60a6679feb314bee46a5f6b79c39f4ab0e8bf5b227'),
                     ('t1041_evidence','8061689c44dea25a6daa9b8f16647ad3477dc7e461cb6348c9fcf776cf27ae45'),
                     ('t1044_factor','164622f25ae8831ec130a6a2255857b0c57d27991f2ce9c1ab2b74c31211d630'),
                     ('t1045_evidence','1de6d2a5b1ae3ff42c2f9c452193741f4166b1fd6c07d5325564a91c46da1b56'),
                     ('t1047_reconcile','ed21d2ea2ceb1e44d508c12c5ea19fdeb5e699801340520b5bbca6ee227b2b68')]:
        pp=R/name
        assert fixed.sha(pp/'LOCAL_READBACK.json')==sha
        t.check_receipt(pp/'LOCAL_READBACK.json')
        for f in pp.rglob('START.json'):
            z=read(f);assert fixed.base.service.startticks(z['pid'])!=z['ticks']
    for n in (1037,1040,1044):
        previous=read(D/f'T{n}_FACTOR_AUTHORIZATION.json')
        assert fixed.base.service.startticks(previous['service_pid'])!=previous['service_ticks']
    assert all(c['paths'][1][0][0]==1. for c in fresh.values())
    for folder_id,digest in [('t1034_factor','5365ee4e60d19e10eef9977e1165f3a0de727a802afab8e7df00bcf8a1d51351'),('t1035_evidence','28ea7d68be8a04407a8a019eea7a54932328ce4c048885d5dcfe85c39aff03e9'),('t1036_diagnostic','3088f31e5435d5591a001241d922904c24b7eafb2e81d36bcd51dd5b67f56ca7')]:
        pp=R/folder_id
        assert fixed.sha(pp/'LOCAL_READBACK.json')==digest
        t.check_receipt(pp/'LOCAL_READBACK.json')
        for f in pp.rglob('START.json'):
            z=read(f);assert fixed.base.service.startticks(z['pid'])!=z['ticks']
    assert fixed.sha(R/'t1035_evidence/FROZEN.json')=='139cb2c7294bd7df1b88fe1f575c0ea61b25b6f16f8af5fe1c25cc1fb6a9a6fe'
    from t1052_margin import margin
    assert sum(abs(c['paths'][1][1][2])<abs(c['paths'][1][0][2]) for c in fresh.values())==32
    assert sum(abs(c['paths'][1][1][2])>abs(c['paths'][1][0][2]) for c in fresh.values())==32
    previous=[D/'T1048_FACTOR_AUTHORIZATION.json',D/'T1049_RESPONSE_AUTHORIZATION.json',D/'T1050_ATTRIBUTION_AUTHORIZATION.json']
    for auth in previous[:2]:
        ent=read(auth);assert fixed.base.service.startticks(ent['service_pid'])!=ent['service_ticks']
    pins=[]
    for nm,sha,n in [
       ('t1048_factor','3c0326fd239393ee98ddc628dfe4c62610f0d828a6e98b7a9432f3f213e62519',58),
       ('t1049_response','33373ebc8f144d1cb32d13b8a6720c726a2cb86ee519ffbbfe1cfc24bad4a74e',40),
       ('t1049_paper','c1cd314b2b78f82678021c627c13ad411ca46cb35574c353b7d3c007d929d35a',0),
       ('t1050_attribution','ed076abcb8151e705dcbbc5b495e2a63d26f974599e83a75d45b4bf14e7308ff',2),
       ('t1050_paper','ed7b6288b078fed8bb957e0406c1cd7469ec3e134aa742a668f94d0ad53ae117',0)]:
        folder_n=R/nm;rec=folder_n/'LOCAL_READBACK.json'
        assert fixed.sha(rec)==sha;t.check_receipt(rec);pins.append(rec)
        starts=list(folder_n.rglob('START.json'));assert len(starts)==n
        for st in starts:
            proc=read(st);assert fixed.base.service.startticks(proc['pid'])!=proc['ticks']
    data=R/'t1035_evidence'
    cal_inputs=[data/'FORECAST.json',data/'read/RESULT.json']
    bound=margin(read(cal_inputs[0])['predictions'],read(cal_inputs[1]))
    sources.append(previous[0])
    ref51=D/'T1051_FACTOR_AUTHORIZATION.json'
    ref52=D/'T1052_RESPONSE_AUTHORIZATION.json'
    for auth in (ref51,ref52):
        rec=read(auth)
        assert fixed.base.service.startticks(rec['service_pid'])!=rec['service_ticks']
    sources.append(ref51)
    for name,sha in [('t1051_factor','8c6048048be086c65e97755f15748c6dda756235d92149d463a008ccadd05ed8'),('t1052_response','e8a67fd12fcbcd9eb2f760f36bf9efe034b9fecd49cab6b061722b852e64c3d9'),('t1052_paper','bfdafa0fed6ea5273a6d42238ad429f27a29b6e7bae3471c454e3736ca07882b'),('t1053_calibration','f39d859cc9870572a74741c12ef435b09459ee08932f84c2b08eaf0cfa9311ef')]:
        receipt=R/name/'LOCAL_READBACK.json'
        assert fixed.sha(receipt)==sha;t.check_receipt(receipt);pins.append(receipt)
        for st in (R/name).rglob('START.json'):
            proc=read(st);assert fixed.base.service.startticks(proc['pid'])!=proc['ticks']
    ck=read(R/'t1053_calibration/CHECK.json')
    assert ck['state']=='PASS' and fixed.base.service.startticks(ck['pid'])!=ck['ticks']
    pins.extend([ref52,D/'T1053_CALIBRATION_AUTHORIZATION.json',E/'t1053_uncertainty.py',R/'t1053_calibration/vector.json',R/'t1053_calibration/CHECK.json',E/'t1052_groups.py',D/'T1052_BALANCED_RESULTS.md'])
    sources.append(D/'T1054_FACTOR_AUTHORIZATION.json')
    for nm,sha in [('t1054_factor','23c6f5dac8ac33b9c2a4b1d7be5defe8cfeb12b088c800d26244e1fb970e75ae'),('t1055_response','c6fb404a528de242f59e3559a67bbe71f63cd9f110f0649d1df2d51d004c0e86'),('t1056_order','603dfbdad3e83e1e44e25314e54f0c29641e6e04077ca966b735b0d1ab70df91')]:
        f=R/nm/'LOCAL_READBACK.json'
        assert fixed.sha(f)==sha;t.check_receipt(f);pins.append(f)
    folder57=R/'t1057_split';t.check_receipt(folder57/'LOCAL_READBACK.json')
    ck=read(folder57/'CHECK.json')
    assert ck['state']=='PASS' and fixed.base.service.startticks(ck['pid'])!=ck['ticks']
    pins.extend([D/'T1057_SPLIT_AUTHORIZATION.json',E/'t1057_risk.py',E/'t1057_fit.py',*[folder57/k for k in ('LOCAL_READBACK.json','CHECK.json','vector.json','scalar.json')]])
    leases.verify_inputs(read(D/'T1057_SPLIT_AUTHORIZATION.json'))
    d=l.y.provenance(fresh,sources)
    d['reference_margin']=bound
    for z in pins+previous+cal_inputs+[E/'t1052_margin.py',D/'T1050_ATTRIBUTION_RESULTS.md',D/'T1049_RESPONSE_RESULTS.md',E/'t1049_audit.py',E/'t1049_counts.py',E/'t1049_recount.py']:
        d['inputs'][base.pin(z)]=fixed.sha(z)
    d['inputs'].update(read(ref34)['inputs'])
    d['inputs'].update(read(ref32)['inputs'])
    d['inputs'].update(read(ref30)['inputs'])
    d['inputs'].update(prior['inputs'])
    d['inputs'].update(read(D/'T1028_COUPLING_AUTHORIZATION.json')['inputs'])
    for f in [HERE,CHAIN,PROTO,SOURCES,E/'t1049_update.py',D/'T1047_CORRECTION.md',R/'t1047_reconcile/LOCAL_READBACK.json',
              R/'t1044_factor/LOCAL_READBACK.json',R/'t1045_evidence/LOCAL_READBACK.json',E/'t1031_risk.py',R/'t1034_factor/LOCAL_READBACK.json',R/'t1035_evidence/LOCAL_READBACK.json',R/'t1036_diagnostic/LOCAL_READBACK.json',D/'T1036_DIAGNOSTIC_RESULTS.md',R/'t1035_evidence/FROZEN.json',E/'t1035_risk.py',E/'t1035_audit.py',E/'t1035_stats.py',E/'t1035_recount.py',E/'t1038_readout.py',R/'t1032_factor/LOCAL_READBACK.json',R/'t1033_accounting/LOCAL_READBACK.json',D/'T1033_TEMPORAL_RESULTS.md',R/'t1033_accounting/SEGMENTS.json',R/'t1033_evidence/test_read/RESULT.json',E/'t1033_risk.py',E/'t1033_stats.py',ref30,D/'T1031_RISK_AUTHORIZATION.json',D/'T1031_TIMING_RESULTS.md',R/'t1030_mirror/LOCAL_READBACK.json',R/'t1031_evidence/LOCAL_READBACK.json',R/'t1031_evidence/FROZEN.json',E/'t1031_risk.py',I,R/'t1029_matched/LOCAL_READBACK.json',R/'t1029_evidence/LOCAL_READBACK.json',
              D/'T1029_MATCHED_RESULTS.md',R/'t1029_evidence/SIDE_AND_MARGIN.json',E/'t1029_audit.py',E/'t1007_features.py',E/'t1005_beams.py',Path(v.__file__),Path(plan.__file__),Path(plan.check.__file__),E/'t1058_replay.py',
              E/'t1026_early.py',D/'T1026_EARLY_AUTHORIZATION.json',G,FIT,seal,D/'T1028_COUPLING_AUTHORIZATION.json',D/'T1027_EARLY_RESULTS.md',folder/'audit/RESULT.json',R/'t1025_evidence/LOCAL_READBACK.json',
              R/'t1024_timing/LOCAL_READBACK.json',D/'T1025_JOINT_RESULTS.md',D/'T988_AXES_RESULTS.md',Path(workers.__file__),Path(plan.codec.__file__)]:
        k=base.pin(f);sha=fixed.sha(f)
        assert k not in d['inputs'] or d['inputs'][k]==sha
        d['inputs'][k]=sha
    d.update(layout_seed=2026121758,roles=ROLES,preflight=check,slots=plan.BINS,axes=list(plan.AXES),assignment=plan.SPEC,roots=64,centers=64,families=8,maximum=256*CAP,auxiliary_cap=0,
             cap=CAP,policy=plan.STATE,policies=[plan.STATE,plan.ALT],per_start_policy=[plan.policy(i) for i in range(64)],bytes_max=480*2**20,optimizer_steps=0,resource=cal.resource(),cpus=smt.topology())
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
