"""Bounded raw-observation recurrent navigation trial. One service, one-step causal probes."""
from pathlib import Path
import sys,time,os,random,math,fcntl,hashlib
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t952_trial as ref
from t952_trial import base,cal,end,fixed,guard,l,leases,legacy,old,oldrun,p,pilot,prev,read,sensor,smt,t,w,write
import t978_policy as net
import t990_pairs as plan
import t988_workers as workers
from functools import lru_cache
HERE=Path(__file__).resolve()
OUT=fixed.RUNS/'t990_timing'
PROTO=base.DOC/'T990_TIMING_PROTOCOL.md'
SOURCES=base.DOC/'T990_TIMING_SOURCES.md'
AUTH=base.DOC/'T990_TIMING_AUTHORIZATION.json'
CHAIN=HERE.with_name('t990_chain.sh')
PRIOR=base.DOC/'T989_CLEARANCE_AUTHORIZATION.json'
ROLES=['zero','verify','center','schedule','measure','score','review','audit','close']

CAP=8400
for mod in (pilot,w,legacy,oldrun):
    mod.OUT=OUT;mod.AUTH=AUTH
p.CAP=CAP
def tracks(c):
    with patch.object(p,'CAP',22000):return ref.tracks(c)
w.tracks=legacy.tracks=tracks

def cards():
    u=random.Random(2026121590).uniform
    result={}
    for f in range(48):
        sign=(-1)**(f//6)
        x,y=u(-3.72,-2.61),u(-1.65,1.55)
        xf,xb=u(1.085,1.125),-u(.456,.486)
        dyf,dyb=u(.798,.832),u(1.054,1.105)
        vr=.219
        org=[[x+xf,y+sign*(dyf+vr)],[x+xb,y-sign*(dyb+vr)],[x+u(2.38,2.66),y+sign*u(.67,.84)]]
        goal=[x+u(1.015,1.125),y+u(-.075,.075)]
        radii=[u(.215,.234),u(.218,.237),.216]
        # Velocities on the last half-second persist through the decision and crossing.
        for n,(vf,vb) in enumerate([(u(.184,.196),u(.153,.168)),(u(.292,.308),u(.256,.274))]):
            def path(v,s):return [[.5,0.,s*(2*vr-v)],[12.,0.,s*v]]
            paths=[path(vf,-sign),path(vb,sign),[[14.,.01,sign*.04]]]
            result[f'L{2*f+n:02d}']=dict(pose=[x,y,0.],goal=goal,org=org,paths=paths,radii=radii,
                family=f,layout='front' if n==0 else 'rear',limit=CAP,crossings=[1+dyf/vf,1+dyb/vb])
    return result

FIT=fixed.RUNS/'t979_policy/fit/RESULT.json'
@lru_cache(None)
def state():
    pars=read(FIT)['models']['ordinary_remaining']['state']
    assert net.digest(pars)==plan.STATE
    return pars


def jobs(d,role):
    if role=='center':return plan.centers()
    assert role=='measure'
    q=end('schedule');plan.configure(q)
    return [tuple(v) for v in q['items']]

class Actor:
    def __init__(self,L,arm,model,card,cfg):
        if arm=='T917':cfg=dict(seed=None,sha=plan.STATE,fork=None)
        self.q=net.Policy(L.torch,state(),None,CAP//100)
        self.q.eps=plan.perturb(cfg)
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

    assert fixed.sha(PRIOR)=='ca7bdd4c4fd1bcef7b43a3aa64eb778fe89524be43558ec4046741ce4fe62d62'
    prior=read(PRIOR);leases.verify_inputs(prior)
    assert fixed.base.service.startticks(1015224)!='38363933' and fixed.base.service.startticks(1005490)!='38273944'
    assert workers.topology()==smt.topology()
    assert plan.synthetic() and net.digest(state())==plan.STATE and tuple(net.SIGMA)==plan.SCALE
    assert plan.OUT==OUT and len(plan.centers())==96 and not (fixed.RUNS/'t984_timing').exists()
    assert workers._resources()[0]==workers.CORES
    assert fixed.base.service.startticks(1025920)!='38533107' and fixed.base.service.startticks(1020318)!='38448852'
    seals={name:fixed.sha(fixed.RUNS/name/'LOCAL_READBACK.json') for name in
        ['t988_axes_recovery','t988_report','t989_clearance','t989_report','t988_evidence']}
    assert seals['t988_evidence']=='db44f3888b9a5e2dea1ca56f8f3722e91d1b40c9b53f817482af32c0ef7ad819'
    for name,h in seals.items():
        folder=fixed.RUNS/name
        assert fixed.sha(folder/'LOCAL_READBACK.json')==h
        t.check_receipt(folder/'LOCAL_READBACK.json')
        for f in folder.rglob('START.json'):
            v=read(f);assert fixed.base.service.startticks(v['pid'])!=v['ticks']
    fresh=cards()
    assert len(fresh)==96 and len(set(tuple(c['pose']) for c in fresh.values()))==48
    assert len(set(tuple(c['goal']) for c in fresh.values()))==48
    for i in range(48):
        a,b=[fresh[f'L{2*i+j:02d}'] for j in (0,1)]
        assert all(a[k]==b[k] for k in ('pose','goal','org','radii'))
        m,n=tracks(a)[1],tracks(b)[1]
        assert np.max(abs(m[500]-n[500]))<1e-12 and np.max(abs(m[250]-n[250]))>.03
        assert all(u>v for u,v in zip(a['crossings'],b['crossings']))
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
        '959_PAIRED','962_SWEEP','963_RISK','965_POLICY','966_CONTROL','968_PAIR','969_SCALE','970_EARLY','971_RANK','973_MOTION','974_SEGMENT','975_EVENT','976_FEASIBLE','977_BREACH','978_POLICY','979_POLICY','980_LOCAL','982_LOCAL','983_TIMING','985_VISIBILITY','988_AXES_RECOVERY']]
    d=l.y.provenance(fresh,sources);d['inputs'].update(prior['inputs'])

    for f in [HERE,CHAIN,PROTO,SOURCES,Path(plan.__file__),Path(plan.check.__file__),Path(workers.__file__),
              PRIOR,FIT,base.DOC/'NEXT_AFTER_T988.md',base.DOC/'T989_CLEARANCE_RESULTS.md',Path(plan.codec.__file__),base.DOC/'T991_MEMORY_PROTOCOL.md',HERE.with_name('t991_memory.py'),HERE.with_name('t991_synthetic.py'),
              *[fixed.RUNS/k/'LOCAL_READBACK.json' for k in seals]]:
        d['inputs'][base.pin(f)]=fixed.sha(f)
    d.update(roles=ROLES,preflight=check,slots=plan.BINS,axes=list(plan.AXES),assignment=[plan.when(i) for i in range(96)],roots=96,centers=96,families=48,maximum=288*CAP,
             cap=CAP,policy=plan.STATE,bytes_max=960*2**20,optimizer_steps=0,resource=cal.resource(),cpus=smt.topology())
    leases.verify_inputs(d)
    print('READY',len(d['inputs']),check['policy'],d['resource'],d['min_gap'],flush=True)
    if not dry:
        assert set(range(8,16))==leases.resource_sample()[0]
        write(AUTH,d);OUT.mkdir()
        print('REGISTERED',fixed.sha(AUTH),flush=True)

def collect(work,d,q,cold):
    with ExitStack() as stack:
        L,N=l.bind(stack,work,14);sys.argv[1]='audit'
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        for name in ('mj_step','mj_step1','mj_step2'):
            stack.enter_context(patch.object(mj,name,base.core.forbid))
        proof=end('verify');assert end('zero')==proof
        spec=plan.centers();geo=None
        if cold:
            N.start(6,time.time()+1790);stack.callback(N.close)
            first=spec[0][0];h,_=tracks(d['cards'][first])
            with patch.object(p.sc,'layout',lambda model,c:p.layout(model,h)):
                session,_=p.sc.opened(d,first,N.worker,guard,work)
            stack.callback(session.close)
            m=session.env.model;geo=mj,m,mj.MjData(m),old.surface.geometry_pairs(session.env)

        labels=[];frames=0;prefix={}
        for role in ('center','measure'):
            for i,cpu in enumerate(smt.CPUS):
                item=read(OUT/role/f'slot{i}/START.json')
                assert item['cpu']==cpu and fixed.base.service.startticks(item['pid'])!=item['ticks']
            spec=jobs(d,role);rows=end(role)
            for j,(r,job) in enumerate(zip(rows,spec,strict=True)):
                guard();k,arm,cfg=job;c=d['cards'][k];slot,idx=plan.LOC[role][j];source=plan.loc(role,j)
                with plan.view(work,source,r) as (root,ep),patch.object(legacy,'OUT',root):
                    n,actor,z,a=legacy.check(L,role,idx*16+slot,r,job,proof,d)
                    assert legacy.independently(c,a)==r['exposure']
                    if cold:
                        h,_=tracks(c);p.layout(m,h)
                        assert [float(m.geom(nm).size[0]) for nm in p.NAMES[:3]]==c['radii']
                    frames+=sensor.validate(ep,r,a,geo,c,tracks,p,guard)
                    initial=hashlib.sha256(z['states'][0].tobytes()).hexdigest()
                    assert initial==proof[k]['packet'] and prefix.setdefault(k,initial)==initial
                    assert np.array_equal(z['actions'][0],proof[k]['action'])
                    mu,latent=np.array(actor.q.means),np.array(actor.q.draws)
                    assert np.array_equal(np.tanh(latent).astype('f4'),z['actions'])
                    g=np.load(ep/'geometry.npy',allow_pickle=False,mmap_mode='r')
                    gap=[float(min(g[:,b])) for b in [20,21,22]] if cold else g[:,20:23].min(0).tolist()
                    for name in r['contacts']:gap[p.NAMES.index(name)]=0.
                    assert gap[2]>.15 and len(r['contacts'])<=1
                    contact=p.NAMES.index(r['contacts'][0]) if r['contacts'] else None
                    labels.append(plan.row(k,arm,cfg,r,mu,latent,z,a,g,gap,contact,cold,q,source))
        assert len(prefix)==plan.N
        return labels,frames

counts=plan.counts

def assigned(work,d,role,i):
    spec=jobs(d,role)
    if role=='center':assert plan.BINS[role]==d['slots'][role]
    local=[spec[j] for j in plan.BINS[role][i]]
    batch=[None]*(8*len(local));batch[i%8::8]=local
    orig=w.metrics
    def packed(ep,c,row):
        metrics=orig(ep,c,row)
        metrics['packed']=plan.store(ep,row)
        return metrics
    with patch.object(w,'jobs',lambda *_:batch),patch.object(p,'episode',sensor.measured),patch.object(w,'metrics',packed):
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
        files=[HERE,PROTO,CHAIN,AUTH,SOURCES,Path(plan.codec.__file__),Path(workers.__file__),Path(plan.check.__file__),Path(net.__file__),Path(plan.__file__),*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['bytes_max']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(files),a['physics'],a['analysis']['support']['passed'],flush=True);return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return prev.native(work,d,role)

        if role=='schedule':
            q=plan.schedule(d)
            assert q==plan.schedule(d,True)
            print('FORKS',len(q['items']),flush=True)
            return q
        if role in ('center','measure'):
            jlist=jobs(d,role)
            slots=workers.supervise(work,d,role,HERE)
            return [slots[slot][str(idx)] for j in range(len(jlist)) for slot,idx in [plan.LOC[role][j]]]
        if role in ('score','review'):
            cold=role=='review'
            q=end('schedule');assert q==plan.schedule(d,cold)
            rows,n=collect(work,d,q,cold)
            result=dict(rows=rows,analysis=plan.analyze(rows,q,cold),raw={r:fixed.sha(OUT/r/'RESULT.json') for r in ('center','schedule','measure')})
            if not cold:return result
            assert result==end('score')
            return dict(counts=counts(rows),geometry=n,sha=fixed.sha(OUT/'score/RESULT.json'))
        assert role=='audit'
        a=end('review');score=end('score')
        assert fixed.sha(OUT/'score/RESULT.json')==a['sha']
        assert all(fixed.sha(OUT/r/'RESULT.json')==v for r,v in score['raw'].items())
        tot=counts(score['rows']);summaries={}
        assert tot==a['counts']==score['analysis']['totals'] and tot['n']==96+len(end('schedule')['items'])
        assert tot['steps']<=d['maximum'] and a['geometry']>0
        for name in ('center','measure'):
            folder=OUT/name;v=read(folder/'SAMPLING.json')
            assert v['ledger_sha256']==fixed.sha(folder/'ISOLATION.jsonl') and v['pauses']==v['resumes']
            summaries[name]=v
        return dict(state='AUDIT_PASS',physics=tot['steps'],decisions=tot['decisions'],geometry_rechecked=a['geometry'],
            totals=tot,analysis=score['analysis'],actor_updates=0,missing=0,score_sha=a['sha'],resources=summaries)
    result=l.record(work,execute)
    print(role,'PASS',len(result),flush=True)

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':
        workers.worker(sys.argv[2],int(sys.argv[3]),assigned)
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

