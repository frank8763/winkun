"""Bounded raw-observation recurrent navigation trial. One service, four-arm local policy-gradient trial."""
from pathlib import Path
import sys,time,os,random,math,fcntl,hashlib
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t952_trial as ref
from t952_trial import base,cal,end,fixed,guard,l,leases,legacy,old,oldrun,p,pilot,prev,read,sensor,smt,t,w,write
import t978_policy as net
import t982_update as plan
from functools import lru_cache
HERE=Path(__file__).resolve()
OUT=fixed.RUNS/'t982_local'
PROTO=base.DOC/'T982_LOCAL_PROTOCOL.md'
SOURCES=base.DOC/'T982_LOCAL_SOURCES.md'
AUTH=base.DOC/'T982_LOCAL_AUTHORIZATION.json'
CHAIN=HERE.with_name('t982_chain.sh')
PRIOR=base.DOC/'T980_LOCAL_AUTHORIZATION.json'
ROLES=['zero','verify','fit','refit','test','score','review','audit','close']
TEST=plan.ARMS
CAP=8400
for mod in (pilot,w,legacy,oldrun):
    mod.OUT=OUT;mod.AUTH=AUTH
p.CAP=CAP
def tracks(c):
    with patch.object(p,'CAP',22000):return ref.tracks(c)
w.tracks=legacy.tracks=tracks

def cards():
    u=random.Random(2026121522).uniform
    result={}
    for i in range(32):
        key=f'V{i:02d}'
        sign=(-1)**i;near=(i//2)%2==0
        x,y=u(-3.74,-2.57),u(-1.72,1.58)
        xf=u(1.02,1.20) if near else u(1.32,1.48)
        xb=-u(.58,.68) if near else -u(.35,.51)
        vf,vb=u(.205,.265),u(.195,.26)
        tf,tb=u(4.55,5.62),u(5.11,6.48)
        org=[[x+xf,y+sign*vf*tf],[x+xb,y-sign*vb*tb],[x+u(2.38,2.66),y+sign*u(.67,.84)]]
        paths=[[[12.,u(-.009,.009),-sign*vf]],[[12.,u(-.01,.01),sign*vb]],[[14.,.01,sign*.04]]]
        result[key]=dict(pose=[x,y,0.],goal=[x+u(1.015,1.125),y+u(-.110,.110)],org=org,paths=paths,
            radii=[u(.208,.243),u(.209,.248),.216],layout='front' if near else 'rear',limit=CAP)
    return result

FIT=fixed.RUNS/'t979_policy/fit/RESULT.json'
@lru_cache(None)
def state():
    pars=read(FIT)['models']['ordinary_remaining']['state']
    assert net.digest(pars)==plan.old.STATE
    return pars

TRAIN=fixed.RUNS/'t980_local'
FOLD=fixed.RUNS/'t981_contrast'
def jobs(d,role):
    assert role=='test'
    models=end('fit')['models']
    return [(f'V{i:02d}',arm,dict(sha=plan.old.STATE if not j else models[arm]['sha']))
            for j,arm in enumerate(TEST) for i in range(plan.N)]
class Actor:
    def __init__(self,L,arm,model,card,cfg):
        if arm=='T917':cfg=dict(sha=plan.old.STATE)
        pars=state() if arm in ('T917','frozen') else end('fit')['models'][arm]['state']
        self.q=net.Policy(L.torch,pars,None,CAP//100)
        assert net.digest(net.export(self.q.net))==cfg['sha']
        self.ctrl=None;self.sat=[0,0];self.spin=0
    def command(self,k,x,pose,centers):
        assert k==len(self.q.draws)
        return self.q.step(x)
legacy.Actor=w.Actor=oldrun.Actor=Actor
legacy.jobs=jobs
def register(dry):
    import torch
    assert not OUT.exists() and not AUTH.exists()
    check=net.check(torch)
    assert fixed.sha(PRIOR)=='f676fb12358c7c321391b70029484be49e1e363e9a12795ab14d18c874a1c70f'
    prior=read(PRIOR);leases.verify_inputs(prior)
    assert check['policy']==prior['preflight']['policy']
    assert fixed.base.service.startticks(974101)!='37817822'
    assert int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])>=18*2**20
    seals={'t980_local':'507e613cd274851273ff09d6a269acf2897a847755225b63e1ad39bbb259c1ae',
           't980_report':'819b1d636c9f7c4b55d1ec87b644e7207549a177fd2232d66c61b3ad17d0b718',
           't981_contrast':'97bb8d6820598fd7df8920c23f35bea9ea676c19a40c0ec11403729ca6712933',
           't981_report':'ec833e81b5765913a536b620868a283ef92ebc242267180062d78fa4a34b981b'}
    used=sum(f.stat().st_size for name in seals for f in (fixed.RUNS/name).rglob('*') if f.is_file())
    assert used<570*2**20
    assert read(TRAIN/'audit/RESULT.json')['analysis']['passed'] and not read(FOLD/'audit/RESULT.json')['passed']
    for name,h in seals.items():
        assert fixed.sha(fixed.RUNS/name/'LOCAL_READBACK.json')==h
        root=fixed.RUNS/name
        t.check_receipt(root/'LOCAL_READBACK.json')
        for f in [*root.rglob('START.json'),*root.rglob('start*.json'),*root.rglob('ROLE.json')]:
            v=read(f);assert fixed.base.service.startticks(v['pid'])!=v['ticks']
    fresh=cards()
    assert len(fresh)==32 and len(set(tuple(c['pose']) for c in fresh.values()))==32
    assert len(set(tuple(c['goal']) for c in fresh.values()))==32
    assert net.digest(state())==plan.old.STATE
    assert tuple(net.SIGMA)==plan.old.SCALE and plan.old.K==5
    assert fixed.sha(FIT)==read(fixed.RUNS/'t979_policy/train_audit/RESULT.json')['sha']
    assert plan.synthetic()
    for c in fresh.values():
        tracks(c)
        assert all(math.dist(c['org'][i],c['org'][j])>c['radii'][i]+c['radii'][j]
                   for i,j in [(0,1),(0,2),(1,2)])
    sources=[base.DOC/('T'+n+'_AUTHORIZATION.json') for n in
        ['916_YIELD','917_RISK','920_PAIR','921_DELAY','923_WINDOW','924_JOINT','927_TRIO',
        '928_TRIAL','931_REFRESH','934_TRIAL','938_SPEEDCHECK','939_ESCAPE','942_DUAL','945_CLEAR',
        '948_LEAD','949_TRANSFER','951_CROSS','952_TRIAL','955_TRIAL','956_JOINT','957_RETURN','958_SPEED',
        '959_PAIRED','962_SWEEP','963_RISK','965_POLICY','966_CONTROL','968_PAIR','969_SCALE','970_EARLY','971_RANK','973_MOTION','974_SEGMENT','975_EVENT','976_FEASIBLE','977_BREACH','978_POLICY','979_POLICY','980_LOCAL']]
    d=l.y.provenance(fresh,sources);d['inputs'].update(prior['inputs'])
    for f in [HERE,CHAIN,PROTO,SOURCES,Path(net.__file__),Path(ref.__file__),PRIOR,
             Path(plan.__file__),Path(plan.old.__file__),TRAIN/'score/RESULT.json',FOLD/'audit/RESULT.json',
             base.DOC/'T981_CONTRAST_RESULTS.md',base.DOC/'T980_LOCAL_RESULTS.md',base.DOC/'T981_CONTRAST_AUTHORIZATION.json',
             *[fixed.RUNS/k/'LOCAL_READBACK.json' for k in seals],HERE.with_name('t965_policy.py'),HERE.with_name('t979_trial.py'),HERE.with_name('t979_sampling.py'),FIT,
             base.DOC/'T979_POLICY_RESULTS.md',base.DOC/'T979_POLICY_PROTOCOL.md',base.DOC/'ACTOR_LOCAL_RISK_INTERFACE.md',
             base.DOC/'T978_CREDIT_NOTE.md',fixed.RUNS/'t979_policy/LOCAL_READBACK.json',fixed.RUNS/'t979_report/LOCAL_READBACK.json']:
        d['inputs'][base.pin(f)]=fixed.sha(f)
    d.update(roles=ROLES,preflight=check,slots=plan.BINS,roots=32,train_pairs=96,arms=TEST,maximum=128*CAP,policy=plan.old.STATE,cap=CAP,
        bytes_max=440*2**20,prior_bytes=used,optimizer_steps=3,cold_discarded=3,resource=cal.resource(),cpus=smt.topology())
    leases.verify_inputs(d);assert sum(map(len,plan.BINS['test']))==128
    print('READY',len(d['inputs']),check['policy'],d['resource'],d['min_gap'],flush=True)
    if not dry:
        assert set(range(8,16))==leases.resource_sample()[0]
        write(AUTH,d);OUT.mkdir();print('REGISTERED',fixed.sha(AUTH),flush=True)

def collect(work,d,role,cold):
    with ExitStack() as stack:
        L,N=l.bind(stack,work,14);sys.argv[1]='audit'
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        for name in ('mj_step','mj_step1','mj_step2'):
            stack.enter_context(patch.object(mj,name,base.core.forbid))
        proof=end('verify');assert end('zero')==proof
        spec=jobs(d,role);rows=end(role);geo=None
        if cold:
            N.start(6,time.time()+1790);stack.callback(N.close)
            first=spec[0][0];h,_=tracks(d['cards'][first])
            with patch.object(p.sc,'layout',lambda model,c:p.layout(model,h)):
                session,_=p.sc.opened(d,first,N.worker,guard,work)
            stack.callback(session.close)
            m=session.env.model;geo=mj,m,mj.MjData(m),old.surface.geometry_pairs(session.env)
        for i,cpu in enumerate(smt.CPUS):
            item=read(OUT/role/f'slot{i}/START.json')
            assert item['cpu']==cpu and fixed.base.service.startticks(item['pid'])!=item['ticks']
        traces=[];labels=[];frames=0;prefix={}
        for j,(r,job) in enumerate(zip(rows,spec,strict=True)):
            guard();k,arm,cfg=job;c=d['cards'][k];slot,idx=plan.LOC[role][j];ep=OUT/role/f'slot{slot}'/str(idx)
            n,actor,z,a=legacy.check(L,role,idx*16+slot,r,job,proof,d)
            assert legacy.independently(c,a)==r['exposure']
            if cold:
                h,_=tracks(c);p.layout(m,h)
                assert [float(m.geom(nm).size[0]) for nm in p.NAMES[:3]]==c['radii']
            frames+=sensor.validate(ep,r,a,geo,c,tracks,p,guard)
            initial=hashlib.sha256(z['states'][0].tobytes()).hexdigest()
            assert initial==proof[k]['packet'] and prefix.setdefault(k,initial)==initial
            if arm=='frozen':assert np.array_equal(z['actions'][0],proof[k]['action'])
            mu,latent=np.array(actor.q.means),np.array(actor.q.draws)
            assert np.array_equal(np.tanh(latent).astype('f4'),z['actions'])
            g=np.load(ep/'geometry.npy',allow_pickle=False,mmap_mode='r')
            gap=[float(min(g[:,b])) for b in [20,21,22]] if cold else g[:,20:23].min(0).tolist()
            for name in r['contacts']:gap[p.NAMES.index(name)]=0.
            assert gap[2]>.15 and len(r['contacts'])<=1
            contact=p.NAMES.index(r['contacts'][0]) if r['contacts'] else None
            assert np.array_equal(mu,latent)
            goal=r['outcome']=='arrival'
            labels.append(dict(key=k,arm=arm,goal=goal,clear=bool(goal and min(gap)>=.05),outcome=r['outcome'],
                  gap=gap,steps=n,decisions=len(mu),contact=contact,stopped=r['stopped_hit'],first=z['actions'][0].tolist(),
                  initial=initial,source=base.pin(ep)))
        assert len(prefix)==plan.N
        return labels,frames

counts=plan.counts
def assigned(work,d,role,i):
    assert d['slots']==plan.BINS
    spec=jobs(d,role)
    local=[spec[j] for j in plan.BINS[role][i]]
    # Route the ordered slot through the legacy 8-way harness, once per item.
    batch=[None]*(8*len(local))
    batch[i%8::8]=local
    with patch.object(w,'jobs',lambda *_:batch),patch.object(p,'episode',sensor.measured):
        return w.native(work,d,role,i%8)

def run(role):
    cal.resource()
    if role in ('dry','prepare'):return register(role=='dry')
    d=read(AUTH);leases.verify_inputs(d);guard()
    assert d['cards']==cards() and d['roles']==ROLES
    if role!='zero':end(ROLES[ROLES.index(role)-1])
    if role=='close':
        a=end('audit')
        assert a['state']=='AUDIT_PASS' and a['score_sha']==fixed.sha(OUT/'score/RESULT.json')
        files=[HERE,PROTO,CHAIN,AUTH,SOURCES,Path(net.__file__),Path(plan.__file__),*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['bytes_max']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(files),a['physics'],a['analysis']['passed'],flush=True);return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return prev.native(work,d,role)
        if role in ('fit','refit'):
            import torch
            t.check_receipt(TRAIN/'LOCAL_READBACK.json')
            value=plan.fit(torch,state(),TRAIN,read(TRAIN/'score/RESULT.json')['rows'],role=='refit',guard)
            if role=='fit':return value
            saved=end('fit');err=0.
            for arm in TEST[1:]:
                u=saved['models'][arm];v=value['models'][arm]
                assert net.digest(u['state'])==u['sha'] and net.digest(v['state'])==v['sha']
                for k in u['state']:
                    err=max(err,float(np.max(abs(np.array(u['state'][k])-v['state'][k]))))
                for k in ['kl','max_kl','mean_shift_std']:np.testing.assert_allclose(u[k],v[k],atol=1.e-10,rtol=0.)
            assert err<1.e-10
            for k in ['contrasts','changes','first_mu']:np.testing.assert_allclose(saved[k],value[k],atol=1.e-10,rtol=0.)
            return dict(sha=fixed.sha(OUT/'fit/RESULT.json'),max_parameter_error=err,discarded=3)
        if role=='test':
            assert end('refit')['sha']==fixed.sha(OUT/'fit/RESULT.json')
            write(work/'FIT_SEAL.json',dict(sha=end('refit')['sha']))
            slots=smt.supervise(work,d,role,HERE)
            return [slots[slot][str(idx)] for j in range(len(jobs(d,role))) for slot,idx in [plan.LOC[role][j]]]
        if role in ('score','review'):
            cold=role=='review'
            rows,n=collect(work,d,'test',cold)
            result=dict(rows=rows,analysis=plan.analyze(rows,cold),raw=fixed.sha(OUT/'test/RESULT.json'))
            if not cold:return result
            assert result==end('score')
            return dict(counts=counts(rows),geometry=n,sha=fixed.sha(OUT/'score/RESULT.json'))
        assert role=='audit'
        a=end('review');score=end('score')
        assert fixed.sha(OUT/'score/RESULT.json')==a['sha'] and score['raw']==fixed.sha(OUT/'test/RESULT.json')
        tot=counts(score['rows'])
        assert tot==a['counts'] and tot['n']==128 and tot['steps']<=d['maximum'] and a['geometry']>0
        assert read(OUT/'test/FIT_SEAL.json')['sha']==end('refit')['sha']==fixed.sha(OUT/'fit/RESULT.json')
        assert all(len({r['initial'] for r in score['rows'] if r['key']==k})==1 for k in d['cards'])
        return dict(state='AUDIT_PASS',physics=tot['steps'],decisions=tot['decisions'],geometry_rechecked=a['geometry'],
            totals=tot,analysis=score['analysis'],actor_updates=3,refit=end('refit'),missing=0,score_sha=a['sha'])
    result=l.record(work,execute)
    print(role,'PASS',len(result),flush=True)

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':
        smt.worker(sys.argv[2],int(sys.argv[3]),assigned)
    else:
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            role=sys.argv[1]
            assert role in ['dry','prepare',*ROLES]
            assert not (OUT/role).exists() and not (OUT/'LOCAL_READBACK.json').exists()
            assert not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists()
            try:run(role)
            except BaseException:
                import traceback
                if OUT.is_dir():write(OUT/('FAILURE_'+role+'.json'),dict(error=traceback.format_exc()))
                raise

