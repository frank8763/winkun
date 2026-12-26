"""Same-prefix, one-action interventions with a frozen feedback continuation."""
import random,sys,time,math,fcntl,hashlib,collections
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t952_trial as ref
from t952_trial import (base,cal,end,fixed,guard,l,leases,legacy,old,oldrun,p,pilot,
                        prev,read,sensor,smt,t,w,write,policy)
import t963_predict as net
HERE=Path(__file__).resolve()
CHAIN=HERE.with_name('t963_chain.sh')
PROTO=base.DOC/'T963_RISK_PROTOCOL.md'
SOURCES=base.DOC/'T963_RISK_SOURCES.md'
AUTH=base.DOC/'T963_RISK_AUTHORIZATION.json'
PRIOR=base.DOC/'T962_SWEEP_AUTHORIZATION.json'
OUT=fixed.RUNS/'t963_risk'
GAIN=ref.OUT/'fit_recovered/RESULT.json'
ORDER=['zero','verify','train','fit','test','score','audit','close']
ACTIONS={'brake_minus':[-1.,-1.],'brake_plus':[-1.,1.],'drive_minus':[1.,-1.],'drive_plus':[1.,1.]}
CAP=1400
START=600
for mod in (pilot,w,legacy,oldrun):
    mod.OUT=OUT
    mod.AUTH=AUTH
p.CAP=CAP

def tracks(card):
    # Historic zero-step fixture also probes the BVH at 38 s. Execution ends at 2.8 s.
    with patch.object(p,'CAP',22000):return ref.tracks(card)
w.tracks=legacy.tracks=tracks

def cards():
    rng=random.Random(2026121503)
    u=rng.uniform;result={}
    for i in range(96):
        side=(-1)**i;front=(i//2)%2==0
        x,y=u(-3.88,-2.68),u(-1.8,1.8)
        xf=u(.765,.975)+(0. if front else .20)
        xb=-u(.382,.545)-( .155 if front else 0.)
        yf,yb=u(.976,1.10),u(1.,1.13)
        vf,vb=u(.203,.269),u(.207,.272)
        r=u(.215,.245)
        org=[[x+xf,y+side*yf],[x+xb,y-side*yb],[x+u(2.08,2.34),y+side*u(.40,.64)]]
        # Exogenous crossing. The reference direction does not rely on pedestrian reactions.
        paths=[[[3.2,u(-.015,.015),-side*vf]],[[3.2,u(-.015,.015),side*vb]],[[3.2,.025,side*.03]]]
        key=f'F{i:02d}' if i<64 else f'H{i-64:02d}'
        result[key]=dict(pose=[x,y,0.],goal=[x+u(2.82,3.14),y],org=org,paths=paths,
              radii=[r,r,.218],limit=CAP,family=i,layout='front' if front else 'rear')
    return result

def jobs(d,role):
    keys=sorted(k for k in d['cards'] if k.startswith('F' if role=='train' else 'H'))
    return [(key,arm,dict(theta=d['theta'],offset=None,gain=d['gain'],action=act)) for arm,act in ACTIONS.items() for key in keys]

class Actor(ref.Actor):
    def __init__(self,L,arm,model,card,cfg):
        if arm=='T917':
            # The historical harness uses this name for preview only.
            self.preview=True
            self.ctrl=None;self.sat=[0,0];self.spin=0
            return
        assert arm in ACTIONS and cfg['action']==ACTIONS[arm]
        self.preview=False;self.intervention=cfg['action']
        super().__init__(L,'T952',model,card,cfg)
    def command(self,k,x,pose,centers):
        if self.preview:
            assert k==0
            return np.asarray([1.,0.],np.float32)
        action=super().command(k,x,None,None)
        if k<6:return np.array([1.,0.],dtype=action.dtype)
        if k==6:return np.asarray(self.intervention,dtype=action.dtype)
        return action

legacy.Actor=w.Actor=oldrun.Actor=Actor
legacy.jobs=jobs

def register(dry=False):
    assert not OUT.exists() and not AUTH.exists()
    saved=read(PRIOR);leases.verify_inputs(saved)
    src=fixed.RUNS/'t962_sweep'
    for folder in (src,fixed.RUNS/'t962_window_review',fixed.RUNS/'t962_paper',fixed.RUNS/'t962_visibility'):
        t.check_receipt(folder/'LOCAL_READBACK.json')
    for f in src.rglob('START.json'):
        j=read(f);assert fixed.base.service.startticks(j['pid'])!=j['ticks']
    assert read(src/'audit/RESULT.json')['state']=='AUDIT_PASS'
    fresh=cards()
    assert len(fresh)==len({tuple(c['pose']) for c in fresh.values()})==96
    for c in fresh.values():tracks(c)
    extra=[base.DOC/('T'+n+'_AUTHORIZATION.json') for n in
           ['916_YIELD','917_RISK','920_PAIR','921_DELAY','923_WINDOW','924_JOINT','927_TRIO',
            '928_TRIAL','931_REFRESH','934_TRIAL','938_SPEEDCHECK','939_ESCAPE','942_DUAL',
            '945_CLEAR','948_LEAD','949_TRANSFER','951_CROSS','952_TRIAL','955_TRIAL','956_JOINT',
            '957_RETURN','958_SPEED','959_PAIRED','962_SWEEP']]
    d=l.y.provenance(fresh,extra);d['inputs'].update(saved['inputs'])
    for f in [HERE,CHAIN,PROTO,SOURCES,PRIOR,GAIN,Path(net.__file__),src/'LOCAL_READBACK.json',
              fixed.RUNS/'t962_window_review/RESULT.json',base.DOC/'T962_SWEEP_RESULTS.md']:
        d['inputs'][base.pin(f)]=fixed.sha(f)
    d.update(roles=ORDER,actions=ACTIONS,theta=saved['theta'],gain=read(GAIN)['gain'],maximum=384*CAP,
        max_bytes=2**30,resource=cal.resource(),cpus=smt.topology(),actor_updates=0,
        predictor_steps=net.STEPS,diagnostic=net.check(),start=START,cap=CAP)
    assert len(jobs(d,'train'))==256 and len(jobs(d,'test'))==128
    leases.verify_inputs(d);guard()
    print('READY',d['diagnostic'],d['min_gap'],d['resource'],flush=True)
    if not dry:
        assert set(range(8,16))==leases.resource_sample()[0]
        write(AUTH,d);OUT.mkdir()
        print('REGISTERED',len(d['inputs']),fixed.sha(AUTH),flush=True)

def collect(work,d,role,cold=False):
    with ExitStack() as stack:
        # No simulation advance allowed during any extraction or audit.
        L,N=l.bind(stack,work,14)
        sys.argv[1]='audit'
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        for name in ('mj_step','mj_step1','mj_step2'):
            stack.enter_context(patch.object(mj,name,base.core.forbid))
        geo=None
        if cold:
            N.start(6,time.time()+1790);stack.callback(N.close)
            first=jobs(d,role)[0][0];h,_=tracks(d['cards'][first])
            with patch.object(p.sc,'layout',lambda model,c:p.layout(model,h)):
                session,_=p.sc.opened(d,first,N.worker,guard,work)
            stack.callback(session.close)
            m=session.env.model;geo=mj,m,mj.MjData(m),old.surface.geometry_pairs(session.env)
        frames=steps=decisions=0;rows={};prefix={}
        for j,(r,actor,z,a,c) in enumerate(legacy.verify(L,d,role)):
            ep=OUT/role/f'slot{j%16}'/str(j//16)
            if cold:
                h,_=tracks(c);p.layout(m,h)
                assert [float(m.geom(n).size[0]) for n in p.NAMES[:3]]==c['radii']
            frames+=sensor.validate(ep,r,a,geo,c,tracks,p,guard)
            key,arm=r['key'],r['arm']
            assert len(a)>START and len(z['states'])>=7
            assert r['outcome'] in ('collision','timeout') and set(r['contacts'])<=set(p.NAMES[:2])
            assert np.array_equal(z['actions'][:6],np.tile([1.,0.],(6,1)))
            assert np.array_equal(z['actions'][6],ACTIONS[arm])
            g=np.load(ep/'geometry.npy',allow_pickle=False,mmap_mode='r')
            sha=hashlib.sha256()
            for block in (a[:START],g[:START+1],z['states'][:7],z['actions'][:6],z['ids'][:7],z['initial']):
                sha.update(block.tobytes())
            assert prefix.setdefault(key,sha.hexdigest())==sha.hexdigest()
            if cold:
                gaps=[min(.25,max(0.,min(map(float,g[START:,col])))) for col in [20,21]]
                gaps.append(min(gaps))
            else:
                gaps=np.clip(np.min(g[START:,20:22],axis=0),0,.25).tolist()
                gaps.append(float(np.clip(g[START:,20:23].min(),0,.25)))
            assert np.min(g[START:,22])>.25
            if r['contacts']:
                for name in r['contacts']:gaps[p.NAMES.index(name)]=0.
                gaps[-1]=0.
            steps+=len(a);decisions+=len(z['actions'])
            features=net.features(z['states'][:7])
            v=rows.setdefault(key,dict(x=features,arms={},prefix=prefix[key],layout=c['layout']))
            assert v['x']==features and arm not in v['arms']
            v['arms'][arm]=dict(gap=gaps,contacts=r['contacts'],steps=len(a),stopped=r['stopped_hit'])
        assert len(rows)==(64 if role=='train' else 32)
        assert all(list(v['arms'])==list(ACTIONS) for v in rows.values())
        return dict(rows=rows,physics=steps,decisions=decisions),frames
def run(role):
    cal.resource()
    if role in ('dry','prepare'):return register(role=='dry')
    d=read(AUTH);leases.verify_inputs(d);guard()
    assert d['cards']==cards() and d['actions']==ACTIONS
    if role!='zero':end(ORDER[ORDER.index(role)-1])
    if role=='close':
        a=end('audit')
        assert a['state']=='AUDIT_PASS' and a['score_sha']==fixed.sha(OUT/'score/RESULT.json')
        files=[HERE,PROTO,CHAIN,AUTH,SOURCES,GAIN,Path(net.__file__),*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['max_bytes']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(files),a['summary'],flush=True);return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return prev.native(work,d,role)
        if role in ('train','test'):
            if role=='test':
                assert end('fit')['train_sha']==fixed.sha(OUT/'train/RESULT.json')
                write(work/'FIT_SEAL.json',dict(sha=fixed.sha(OUT/'fit/RESULT.json')))
            slots=smt.supervise(work,d,role,HERE)
            return [slots[j%16][str(j//16)] for j in range(len(jobs(d,role)))]
        if role=='fit':
            data,_=collect(work,d,'train')
            return dict(train=data,model=net.fit(data['rows'],guard),train_sha=fixed.sha(OUT/'train/RESULT.json'))
        if role=='score':
            data,_=collect(work,d,'test')
            return dict(test=data,analysis=net.score(data['rows'],end('fit')['model']))
        assert role=='audit'
        fit=end('fit');score=end('score')
        assert read(OUT/'test/FIT_SEAL.json')==dict(sha=fixed.sha(OUT/'fit/RESULT.json'))
        frames=steps=decisions=0
        for phase in ('train','test'):
            for i,cpu in enumerate(smt.CPUS):
                assert read(OUT/phase/f'slot{i}'/'START.json')['cpu']==cpu
            v=work/phase;v.mkdir()
            data,n=collect(v,d,phase,True)
            assert data==(fit if phase=='train' else score)[phase]
            frames+=n;steps+=data['physics'];decisions+=data['decisions']
        assert steps<=d['maximum']
        cold=net.fit(fit['train']['rows'],guard)
        assert cold==fit['model']
        check=net.score(score['test']['rows'],cold)
        assert check==score['analysis']
        net.independent(score['test']['rows'],cold,check)
        return dict(state='AUDIT_PASS',physics=steps,decisions=decisions,geometry_rechecked=frames,
           train_physics=fit['train']['physics'],test_physics=score['test']['physics'],train=net.counts(fit['train']['rows']),
           test=net.counts(score['test']['rows']),summary=check['summary'],actor_updates=0,
           predictor_steps=net.STEPS,cold_discarded=net.STEPS,missing=0,score_sha=fixed.sha(OUT/'score/RESULT.json'))
    result=l.record(work,execute)
    print(role,'PASS',len(result),flush=True)

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':
        smt.worker(sys.argv[2],int(sys.argv[3]),prev.native)
    else:
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(sys.argv[1])
