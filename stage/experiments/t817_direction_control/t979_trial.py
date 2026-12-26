"""Bounded raw-observation recurrent navigation trial. One service, five matched evaluators."""
from pathlib import Path
import sys,time,os,random,math,fcntl,hashlib
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t952_trial as ref
from t952_trial import base,cal,end,fixed,guard,l,leases,legacy,old,oldrun,p,pilot,prev,read,sensor,smt,t,w,write
import t978_policy as net
import t979_sampling as plan, copy
HERE=Path(__file__).resolve()
OUT=fixed.RUNS/'t979_policy'
PROTO=base.DOC/'T979_POLICY_PROTOCOL.md'
SOURCES=base.DOC/'T979_POLICY_SOURCES.md'
AUTH=base.DOC/'T979_POLICY_AUTHORIZATION.json'
CHAIN=HERE.with_name('t979_chain.sh')
PRIOR=base.DOC/'T978_POLICY_AUTHORIZATION.json'
ROLES=['zero','verify','train','fit','test','score','train_geometry','train_audit','test_audit','audit','close']
TEST=plan.ARMS
CAP=8400
for mod in (pilot,w,legacy,oldrun):
    mod.OUT=OUT;mod.AUTH=AUTH
p.CAP=CAP
def tracks(c):
    with patch.object(p,'CAP',22000):return ref.tracks(c)
w.tracks=legacy.tracks=tracks

def cards():
    u=random.Random(2026121519).uniform
    result={}
    for i in range(48):
        key=f'F{i:02d}' if i<16 else f'H{i-16:02d}'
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
    for i in plan.REAR:
        c=copy.deepcopy(result[f'F{i:02d}'])
        c['org'][1][0]+=.15
        assert c['layout']=='rear' and c['org'][1][0]<c['pose'][0]
        result[f'P{i:02d}']=c
    return result
def jobs(d,role):
    if role=='train':
        return [(key,f'draw{j}',dict(seed=979000+16*j+i,model='initial',sha=d['preflight']['policy']))
                for key,j,i in plan.train_order()]
    assert role=='test'
    fit=end('fit')['models']
    return [(f'H{i:02d}',arm,dict(seed=None,model=arm,sha=d['preflight']['policy'] if arm=='initial' else fit[arm]['sha']))
            for arm in TEST for i in range(32)]
class Actor:
    def __init__(self,L,arm,model,card,cfg):
        if arm=='T917':
            cfg=dict(seed=None,model='initial',sha=read(AUTH)['preflight']['policy'])
        pars=None if cfg['model']=='initial' else end('fit')['models'][cfg['model']]['state']
        self.q=net.Policy(L.torch,pars,cfg['seed'],CAP//100)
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
    assert fixed.sha(PRIOR)=='ea402e9a672e9d178aae64b377912fe88909f2c39e667a327782351a072d8733'
    prior=read(PRIOR);leases.verify_inputs(prior)
    assert check['policy']==prior['preflight']['policy']
    assert fixed.base.service.startticks(961449)!='37599602'
    assert int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])>=18*2**20
    assert fixed.sha(fixed.RUNS/'t978_policy/LOCAL_READBACK.json')=='93946eaa177af12b16617046606a49c9ef8ad9a3af0c5379f716d40922945eb2'
    assert fixed.sha(fixed.RUNS/'t978_report/LOCAL_READBACK.json')=='49c7a789fffc9ce09de47d9198f38369e1b3d7cb7ecbf28e0ec6dec2b4057a59'
    for name in ('t978_policy','t978_report'):
        root=fixed.RUNS/name
        t.check_receipt(root/'LOCAL_READBACK.json')
        for f in [*root.rglob('START.json'),*root.rglob('start*.json'),*root.rglob('ROLE.json')]:
            v=read(f);assert fixed.base.service.startticks(v['pid'])!=v['ticks']
    fresh=cards()
    assert len(fresh)==56 and len(set(tuple(c['pose']) for c in fresh.values()))==48
    assert len(set(tuple(c['goal']) for c in fresh.values()))==48
    for i in plan.REAR:
        changed=copy.deepcopy(fresh[f'F{i:02d}'])
        changed['org'][1][0]+=.15
        assert fresh[f'P{i:02d}']==changed
    for c in fresh.values():
        tracks(c)
        assert all(math.dist(c['org'][i],c['org'][j])>c['radii'][i]+c['radii'][j]
                   for i,j in [(0,1),(0,2),(1,2)])
    sources=[base.DOC/('T'+n+'_AUTHORIZATION.json') for n in
        ['916_YIELD','917_RISK','920_PAIR','921_DELAY','923_WINDOW','924_JOINT','927_TRIO',
        '928_TRIAL','931_REFRESH','934_TRIAL','938_SPEEDCHECK','939_ESCAPE','942_DUAL','945_CLEAR',
        '948_LEAD','949_TRANSFER','951_CROSS','952_TRIAL','955_TRIAL','956_JOINT','957_RETURN','958_SPEED',
        '959_PAIRED','962_SWEEP','963_RISK','965_POLICY','966_CONTROL','968_PAIR','969_SCALE','970_EARLY','971_RANK','973_MOTION','974_SEGMENT','975_EVENT','976_FEASIBLE','977_BREACH','978_POLICY']]
    d=l.y.provenance(fresh,sources);d['inputs'].update(prior['inputs'])
    for f in [HERE,CHAIN,PROTO,SOURCES,Path(net.__file__),Path(ref.__file__),PRIOR,
             Path(plan.__file__),HERE.with_name('t965_policy.py'),HERE.with_name('t978_trial.py'),
             base.DOC/'T978_POLICY_RESULTS.md',base.DOC/'T978_POLICY_PROTOCOL.md',base.DOC/'T978_POLICY_SOURCES.md',
             base.DOC/'T978_CREDIT_NOTE.md',fixed.RUNS/'t978_policy/LOCAL_READBACK.json',fixed.RUNS/'t978_report/LOCAL_READBACK.json']:
        d['inputs'][base.pin(f)]=fixed.sha(f)
    d.update(roles=ROLES,preflight=check,slots=plan.BINS,train_draws=96,heldout=160,arms=TEST,maximum=256*CAP,cap=CAP,
        bytes_max=2**30,optimizer_steps=24,cold_discarded=24,resource=cal.resource(),cpus=smt.topology())
    leases.verify_inputs(d);assert len(jobs(d,'train'))==96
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
            if arm=='initial':assert np.array_equal(z['actions'][0],proof[k]['action'])
            mu,latent=np.array(actor.q.means),np.array(actor.q.draws)
            assert np.array_equal(np.tanh(latent).astype('f4'),z['actions'])
            if cold and cfg['seed'] is not None:
                eps=np.random.default_rng(cfg['seed']).normal(size=latent.shape)
                innovations=(latent-mu)/net.SIGMA
                increments=innovations.copy()
                increments[1:]=(innovations[1:]-net.RHO*innovations[:-1])/math.sqrt(1-net.RHO**2)
                np.testing.assert_allclose(increments,eps,atol=1e-12,rtol=0)
            if role=='train':traces.append((z['states'],mu,latent))
            g=np.load(ep/'geometry.npy',allow_pickle=False,mmap_mode='r')
            gap=[float(min(g[:,b])) for b in [20,21,22]] if cold else g[:,20:23].min(0).tolist()
            for name in r['contacts']:gap[p.NAMES.index(name)]=0.
            assert gap[2]>.15 and len(r['contacts'])<=1
            costs=[max(0.,1.-max(0.,v)/.10) for v in gap[:2]]
            goal=r['outcome']=='arrival';crash=bool(r['contacts'])
            remain=float(np.linalg.norm(z['last'][:2]-z['goal']))
            reward=2.*goal-1.*(crash or r['outcome']=='boundary')-.35*remain-.20*n/CAP
            labels.append(dict(key=k,arm=arm,steps=n,decisions=len(mu),outcome=r['outcome'],gap=gap,
                costs=costs,prefix=net.history(g[:,20:22],len(mu),cold),reward=reward,goal=goal,clear=bool(goal and min(gap)>=.05),stopped=r['stopped_hit'],
                contact=p.NAMES.index(r['contacts'][0]) if crash else None,remain=remain,
                latent_sha=hashlib.sha256(latent.tobytes()).hexdigest()))
        assert len(prefix)==(24 if role=='train' else 32)
        return labels,traces,frames,L.torch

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
        if role in ('train','test'):
            if role=='test':
                assert end('fit')['train_sha']==fixed.sha(OUT/'train/RESULT.json')
                write(work/'FIT_SEAL.json',dict(sha=fixed.sha(OUT/'fit/RESULT.json')))
            slots=smt.supervise(work,d,role,HERE)
            return [slots[slot][str(idx)] for j in range(len(jobs(d,role))) for slot,idx in [plan.LOC[role][j]]]
        if role=='train_geometry':
            labels,_,n,_=collect(work,d,'train',True)
            assert n>0 and labels==end('fit')['labels']
            return dict(counts=counts(labels),geometry=n)
        if role in ('fit','train_audit'):
            cold=role=='train_audit'
            labels,traces,_,T=collect(work,d,'train',False)
            models,support=plan.fit(T,traces,labels,guard,cold=cold)
            result=dict(models=models,support=support,labels=labels,train_sha=fixed.sha(OUT/'train/RESULT.json'))
            if not cold:return result
            assert result==end('fit')
            assert end('train_geometry')['counts']==counts(labels)
            return dict(counts=counts(labels),geometry=end('train_geometry')['geometry'],discarded=sum(len(m['updates']) for m in models.values()),
                states={a:m['sha'] for a,m in models.items()},sha=fixed.sha(OUT/'fit/RESULT.json'))
        if role in ('score','test_audit'):
            cold=role=='test_audit'
            labels,_,n,_=collect(work,d,'test',cold)
            result=dict(labels=labels,analysis=plan.analyze(labels,end('fit')['support'],cold),test_sha=fixed.sha(OUT/'test/RESULT.json'))
            if not cold:return result
            assert result==end('score')
            return dict(counts=counts(labels),geometry=n,sha=fixed.sha(OUT/'score/RESULT.json'))
        assert role=='audit'
        a=end('train_audit');b=end('test_audit');fit=end('fit');score=end('score')
        assert read(OUT/'test/FIT_SEAL.json')==dict(sha=fixed.sha(OUT/'fit/RESULT.json'))==dict(sha=a['sha'])
        assert fixed.sha(OUT/'score/RESULT.json')==b['sha']
        assert fixed.sha(OUT/'train/RESULT.json')==fit['train_sha'] and fixed.sha(OUT/'test/RESULT.json')==score['test_sha']
        assert [a['counts']['n'],b['counts']['n']]==[96,160]
        counts_all=counts(fit['labels']+score['labels'])
        assert counts_all['steps']<=d['maximum']
        updates={k:len(v['updates']) for k,v in fit['models'].items()}
        assert sum(updates.values())==a['discarded']==24
        assert a['geometry'] and b['geometry']
        return dict(state='AUDIT_PASS',physics=counts_all['steps'],decisions=counts_all['decisions'],
            geometry_rechecked=a['geometry']+b['geometry'],train=a['counts'],test=b['counts'],
            analysis=score['analysis'],actor_updates=updates,cold_discarded=a['discarded'],states=a['states'],
            distinct_trained=len(set(a['states'].values())),missing=0,score_sha=b['sha'])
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

