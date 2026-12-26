"""T1073 crossed policy, orientation and rear-speed validation. Keep the prior simulator, labels and independent auditors immutable."""
from pathlib import Path
import fcntl,sys,os,time,math,random,traceback
import numpy as np
import t1058_engine as v
import t1071_pairs, t1073_replay
v.plan=t1071_pairs
v.cal30=t1073_replay
from unittest.mock import patch
from t1058_engine import (fixed,base,leases,workers,plan,read,write,tracks,net,state,
                        FIT,ROLES,smt,CAP,cal,l,t)
HERE=Path(__file__).resolve()
D=base.DOC
E=HERE.parent
R=fixed.RUNS
OUT=R/'t1073_cross'
AUTH=D/'T1073_FACTOR_AUTHORIZATION.json'
PROTO=v.PROTO=D/'T1072_PAIR_PROTOCOL.md'
SOURCES=v.SOURCES=D/'T1058_FACTOR_SOURCES.md'
PRIOR=D/'T1006_CLEARANCE_AUTHORIZATION.json'
CHAIN=v.CHAIN=HERE.with_name('t1073_chain.sh')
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
    u=random.Random(2026121773).uniform
    result={}
    for family in range(4):
        x,y=u(-3.72,-2.61),u(-1.65,1.55)
        dyf=u(1.005,1.055);dyb=u(1.438,1.470)+.080
        radii=[u(.215,.234),u(.218,.237),.216]
        p1=u(.197,.257);p2=u(.234,.256)
        vf=u(.231,.241);speeds2=[u(.209,.224),u(.271,.281)]
        vb=speeds2[1]
        xf=.430+.275+(radii[0]+.050)*math.hypot(1,.058/vf)+(.270+dyf-.5*p1-3.1*vf)*.058/vf
        xf+=.006+u(-.001,.001)
        xb=.275-.430-(radii[1]+.050)*math.hypot(1,.046/vb)+(dyb-p2-2.6*vb-.270)*.046/vb
        xb+=.005+u(-.001,.001)
        org=[[x+xf,y+dyf],[x+xb,y-dyb],[x+u(2.38,2.66),y+u(.67,.84)]]
        goal=[x+u(1.015,1.125),y+u(-.075,.075)]
        for level in range(2):
          f=family+4*level
          for h in (0,1):
            for v0 in range(2):
                vb=speeds2[v0%2]
                for side in (0,1):
                    i=8*f+4*h+2*v0+side;sign=(-1)**side
                    result[f'L{i:02d}']=dict(pose=[x,y*sign,0.],goal=[goal[0],goal[1]*sign],org=[[a,b*sign] for j,(a,b) in enumerate(org)],
                        paths=[[[.5,0.,-sign*p1],[12.,0.,-sign*(vf+(-.006,.006)[level])]],[[1.,0.,sign*p2],[12.,0.,sign*vb]],[[14.,.01,sign*.04]]],
                        radii=radii,family=f,variant=v0,index=i,policy_sha=plan.policy(i),front_side=sign,
                        controller=h,layout='two_speed_factorial',geometry=family,front_level=level,stratum=f%4,limit=CAP)
    return dict(sorted(result.items()))
v.cards=cards
def register(dry):
    import torch,shutil
    from types import SimpleNamespace
    assert not OUT.exists() and not AUTH.exists() and shutil.disk_usage(R).free>41*2**30
    before=D/'T1063_FRONT_AUTHORIZATION.json'
    assert fixed.sha(before)=='efb01be944d031e6fdef2f4e3320f9fdc65c8484ef684fc18f289bd7dce65ca8'
    prior=read(before)
    pins=dict(prior['inputs'])
    extras=[before,D/'T1059_RESPONSE_AUTHORIZATION.json',D/'T1060_L15_MINIMAL_VALIDATION.md',D/'T1061_L15_INDEPENDENT_READBACK.md',D/'T1059_SWAP_RESULTS.md',D/'T1062_MINIMAL_RESULTS.md',PROTO,CHAIN,HERE,E/'t1073_replay.py',E/'t1071_pairs.py',E/'t1071_review.py',E/'t1071_stats.py',E/'t1071_reader.py',E/'t1059_audit.py',E/'t1059_cross.py',E/'t1053_uncertainty.py',E/'t1049_update.py',E/'t1035_risk.py',E/'t1035_audit.py',E/'t990_confirm.py',E/'t1006_readback.py',E/'t969_analysis.py',E/'t1031_risk.py',E/'t1057_risk.py']
    extras.extend([E/'t1065_margin.py',D/'T1065_CAL_AUTHORIZATION.json',R/'t1065_cal/BUFFER.json',R/'t1065_cal/audit/RESULT.json',D/'T1063_FRONT_RESULTS.md',D/'T1064_BEAM_RESULTS.md',R/'t1057_split/vector.json',R/'t1057_split/scalar.json',E/'t1058_engine.py'])
    auth67=D/'T1067_POSE_AUTHORIZATION.json'
    auth66=D/'T1066_CROSS_AUTHORIZATION.json'
    pose=R/'t1067_pose/FROZEN.json'
    assert fixed.sha(auth67)=='82f0a16d155920c2b6babc6e5fe80b4e56680f8aa674c5690335a5b19d05e28d'
    assert fixed.sha(auth66)=='0243d0cb433b75b3b9d71e932f182678490d3bfec0f8266b52cf7a2d6aee23f9'
    assert fixed.sha(pose)=='09c35c0a5e203a7f961696ada8c34913b5eba360f48161f409627677d5c1d915'
    audit67=read(R/'t1067_pose/audit/RESULT.json')
    assert audit67['state']=='AUDIT_PASS' and audit67['frozen_sha']==fixed.sha(pose)
    auth68=D/'T1068_CROSS_AUTHORIZATION.json';auth69=D/'T1069_ALIGNMENT_AUTHORIZATION.json'
    assert fixed.sha(auth68)=='96e6b5c84cf8bf68ce12e0864733f004b45a1f5bf7844d16d42d862a47a48ad6'
    assert fixed.sha(auth69)=='5e3b6b02d290b5f66cd264f6b4f647dc18409a3cc2a541df24ce3e47e8b3bbcf'
    extras.extend([auth68,auth69,E/'t1069_align.py',E/'t1005_beams.py',R/'t1069_align/calibrate/RESULT.json',D/'T1069_ALIGNMENT_PROTOCOL.md',D/'T1067_POSE_PROTOCOL.md'])
    assert read(R/'t1069_align/audit/RESULT.json')['state']=='AUDIT_PASS'
    assert read(R/'t1068_cross/recount/RESULT.json')['state']=='AUDIT_PASS'
    assert sum(read(R/n/'LOCAL_READBACK.json')['bytes'] for n in ('t1067_pose','t1068_cross','t1069_align'))+510*2**20<2**30
    for src in (auth66,auth67,auth68,auth69):
        ss=read(src);assert fixed.base.service.startticks(ss['service_pid'])!=ss['service_ticks']
    extras.extend([auth66,auth67,pose,R/'t1067_pose/audit/RESULT.json',E/'t1067_pose.py',E/'t1067_motion.py',D/'T1066_CROSS_RESULTS.md'])
    assert fixed.sha(R/'t1065_cal/BUFFER.json')=='e81b0b197ddf0fafc61d97f1a28ec9492e34777aa06c9e729d1f877fd4ad54c3'
    assert fixed.sha(D/'T1065_CAL_AUTHORIZATION.json')=='bd20775b30aa7d5e31d7b1e4d893a4c51a9b9aaac09a6a2778378d7591f420e4'
    assert read(R/'t1065_cal/audit/RESULT.json')['state']=='AUDIT_PASS'
    for path in extras[:2]+[D/'T1065_CAL_AUTHORIZATION.json',D/'T1064_BEAM_AUTHORIZATION.json']:
        a=read(path);assert fixed.base.service.startticks(a['service_pid'])!=a['service_ticks']
    for name,digest in [('t1068_cross','78271536bb5c5dcb11cb81c217ba50f579183c787b9559b89acdd9a0587f02a7'),('t1069_align','0a1fd3f4b175220d0397ceb25af516a2eb5642d8e9843726436e274a7af82361'),('t1067_pose','373bbc01b549aacec413071b4ee98fea63ce47f697f60b9eab2d4123bde87dfe'),('t1066_cross','8173d9836822465ccf5066250cbbe99280664506c35cc1f011f39264ac4d0a71'),('t1063_front','ec25924820dae1995300fe0ff7f0ee3bdfaf66ca789c2a3031d7139c146c00c0'),('t1064_beam','20d0cc73d76f89a5f22b402552e13c8c7a49273245073a90dd8bc93371f9cd63'),('t1065_cal','eba3781c1ea6332d0f3ff8320f632cf166dd690d4d3501d01208d759a7e1e933'),('t1062_minimal','63605e106e790ce514702f1a4dd4b4af89d0f35a7621a2388729937b5470cbec'),('t1062_paper','0806ab1bb8c2e0061da0cfea2b73d0e8d38e9adc6e4e99ea90f0c450146f5856'),('t1057_split','ffddc3e8174ab6ebf1dfeba8cf1e4caffd9ceca5916e7877ac7c73c4ea19e044'),('t1058_factor','3810f2b68f64ca99ab4889f142e4f6843fefbc941c9881eebc18ae23f2816c74'),('t1059_response','d59caac1a3b02b76c8e10b75b526354b4e4bab47b940668a8dc7d99a363ebdf8'),('t1059_paper','eb0b422475455c2ff621d8eedea61a5ea589645c14493baf7d2de985e639c18a')]:
        folder=R/name;receipt=folder/'LOCAL_READBACK.json'
        assert fixed.sha(receipt)==digest
        t.check_receipt(receipt);extras.append(receipt)
        for f in folder.rglob('START.json'):
            a=read(f);assert fixed.base.service.startticks(a['pid'])!=a['ticks']
    pair=R/'t1072_pair/FROZEN.json'
    check=R/'t1072_pair/audit/RESULT.json'
    assert fixed.sha(pair)=='b7b73ce0e5e2a8964975f9f32e291349a95865242b33cf8cbcb9016f89d38e8a'
    assert read(check)['state']=='AUDIT_PASS' and read(check)['summary']['sha']==fixed.sha(pair)
    extras.extend([E/'t1073_review.py',E/'t1072_residual.py',pair,check,D/'T1071_FACTOR_PROTOCOL.md'])
    for prior_name,folder,expected,rc in [
        ('T1070_FACTOR','t1070_cross','a51332da154d42e7840fd232f63876caa6aad1309e330a1ded03a0390053d45e','826f7f0cc30db2e05285a017ecc708a60652af5e59a20a20bbe0e222c9cc0f5a'),
        ('T1071_FACTOR','t1071_cross','43e86f5129253c79f5262c9656d90367a0a66d7ddd4422b30a1680eb2d0c2a6e','e7eadd417cff0c492ec4fccdca553151d209b7b576486c18fe3b6d67e4fcf1f4'),
        ('T1072_PAIR','t1072_pair','0f274e2fb0d1c6e7de01fc04b2158bf3e0301021dbd4288d7089d785ce857bb4','6a6da3d7bcb81f7917b5a4d7d7d3f83f47239dd2a6e0af330b66b56e364f6722')]:
        previous=D/(prior_name+'_AUTHORIZATION.json')
        receipt=R/folder/'LOCAL_READBACK.json'
        assert fixed.sha(previous)==expected and fixed.sha(receipt)==rc
        t.check_receipt(receipt)
        a=read(previous)
        assert fixed.base.service.startticks(a['service_pid'])!=a['service_ticks']
        for f in (R/folder).rglob('START.json'):
            a=read(f);assert fixed.base.service.startticks(a['pid'])!=a['ticks']
        extras.extend([previous,receipt])
    assert read(receipt)['bytes']+(450+32)*2**20 < 2**30
    for key,val in read(extras[1])['inputs'].items():
        assert pins.setdefault(key,val)==val
    for f in extras:
        assert pins.setdefault(base.pin(f),fixed.sha(f))==fixed.sha(f)
    assert plan.synthetic() and plan.N==64 and net.digest(state())==plan.STATE and net.digest(alternate())==plan.ALT
    assert workers.topology()==smt.topology() and plan.OUT==OUT and workers._resources()[0]==workers.CORES
    fresh=cards();assert len(fresh)==64 and len({tuple(c['pose']) for c in fresh.values()})==8
    fresh=dict(sorted(fresh.items()))
    for i,c in enumerate(fresh.values()):
        fc=fresh[f'L{i^32:02d}']
        assert c['index']==i and c['geometry']==i//8%4 and c['front_level']==i//32
        assert all(c[k]==fc[k] for k in c if k not in ('index','family','front_level','paths'))
        assert c['paths'][1:]==fc['paths'][1:] and c['paths'][0][0]==fc['paths'][0][0]
        assert abs(abs(fc['paths'][0][1][2]-c['paths'][0][1][2])-.012)<1e-10
        h,u=tracks(c);a=fresh[f'L{i^1:02d}'];b=fresh[f'L{i^2:02d}']
        np.testing.assert_array_equal(u[:,:3]*[1.,-1.],tracks(a)[1][:,:3])
        assert all(b[k]==c[k] for k in c if k not in ('paths','index','variant'))
        assert c['paths'][0::2]==b['paths'][0::2] and c['paths'][1][0]==b['paths'][1][0]
        assert (abs(c['paths'][1][1][2])<abs(c['paths'][1][0][2]))==(i&2==0)
        other=fresh[f'L{i^4:02d}']
        assert all(c[k]==other[k] for k in c if k not in ('index','controller','policy_sha'))
        assert other['policy_sha']!=c['policy_sha'] and c['controller']==(i//4)%2
        assert not Actor(SimpleNamespace(torch=torch),'center',None,c,plan.centers()[i][2]).q.eps.any()
    # Recheck all available previous registered starting poses and goals without filtering outcomes.
    pts=[]
    for k in pins:
        f=fixed.ROOT/k
        if f.parent!=D or not f.name.endswith(('AUTHORIZATION.json','DESIGN.json')):continue
        v0=read(f)
        for c in v0.get('cards',{}).values() if isinstance(v0,dict) and isinstance(v0.get('cards'),dict) else []:
            if 'job' in c and isinstance(c['job'],dict):
                for name in ('fullfield_start_pose','fullfield_goal_xy'):
                    if name in c['job']:pts.append(c['job'][name][:2])
            if 'pose' in c and 'goal' in c:pts.extend([c['pose'][:2],c['goal'][:2]])
    for c in read(R/'t915_pair/motion/RESULT.json')['cards'].values():pts.extend([c['pose'][:2],c['goal'][:2]])
    for z in read(l.y.core.trial.DESIGN)['roots'].values():pts.extend([z['reset']['actual_execution_pose'][:2],z['reset']['goal_xy']])
    gap=min(math.dist(z,n) for n in pts for c in fresh.values() for z in (c['pose'][:2],c['goal']))
    assert gap>1e-6 and len(pts)>1000
    d=dict(inputs=pins,points_checked=len(pts),min_gap=gap,cards=fresh,layout_seed=2026121773,roles=ROLES,review_roles=['vector_forecast','cold_forecast','seal','read','matrix','scalar','recount'],
           preflight=net.check(torch),slots=plan.BINS,axes=list(plan.AXES),assignment=plan.SPEC,roots=64,centers=64,families=4,front_levels=2,maximum=256*CAP,auxiliary_cap=0,
           cap=CAP,policy=plan.STATE,policies=[plan.STATE,plan.ALT],per_start_policy=[plan.policy(i) for i in range(64)],bytes_max=450*2**20,optimizer_steps=0,actor_updates=0,fit=0,resource=cal.resource(),cpus=smt.topology(),seconds=14400,
           threshold_m=.05,pair_sha=fixed.sha(pair),pose_sha=fixed.sha(pose),indices=[[i,i+2] for i in range(64) if i%4<2],policy_indices=[[i,i+4] for i in range(64) if i%8<4],buffer_sha=fixed.sha(R/"t1065_cal/BUFFER.json"),retention=.9,required_families=2,fold=3)
    leases.verify_inputs(d)
    print('READY',len(pins),gap,len(pts),flush=True)
    if not dry:
        assert set(range(8,16))==leases.resource_sample()[0]
        pid=int(os.environ['STAGE_SERVICE_PID'])
        d.update(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),start_ns=time.time_ns())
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
                if role in ('score','review','audit','close'):
                    assert fixed.sha(OUT/'FORECAST.json')==read(OUT/'seal/RESULT.json')['sha']
                    assert v.end('seal')['n']==64
                if role=='close':
                    assert v.end('recount')['state']=='AUDIT_PASS'
                v.run(role)
            except BaseException:
                import traceback
                if OUT.is_dir():write(OUT/('FAILURE_'+role+'.json'),dict(error=traceback.format_exc()))
                raise

