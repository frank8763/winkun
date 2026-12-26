"""Bounded raw-observation recurrent navigation trial. One service, one-step causal probes."""
from pathlib import Path
import os,sys,time,random,math,fcntl,hashlib
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t952_trial as ref
from t952_trial import base,cal,end,fixed,guard,l,leases,legacy,old,oldrun,p,pilot,prev,read,sensor,smt,t,w,write
import t978_policy as net
import t992_pairs as plan
import t988_workers as workers
from functools import lru_cache
HERE=Path(__file__).resolve()
OUT=fixed.RUNS/'t992_cross'
PROTO=base.DOC/'T992_CROSS_PROTOCOL.md'
SOURCES=base.DOC/'T992_CROSS_SOURCES.md'
AUTH=base.DOC/'T992_CROSS_AUTHORIZATION.json'
CHAIN=HERE.with_name('t992_chain.sh')
PRIOR=base.DOC/'T991_MEMORY_AUTHORIZATION.json'
ROLES=['zero','verify','center','schedule','measure','score','review','audit','close']

CAP=8400
for mod in (pilot,w,legacy,oldrun):
    mod.OUT=OUT;mod.AUTH=AUTH
p.CAP=CAP
def tracks(c):
    with patch.object(p,'CAP',22000):return ref.tracks(c)
w.tracks=legacy.tracks=tracks

def cards():
    u=random.Random(2026121592).uniform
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
        slow_front,fast_back=u(.184,.196),u(.256,.274)
        fast_front=slow_front+u(.016,.064)
        slow_back=fast_back-u(.016,.064)
        for n,(vf,vb) in enumerate([(slow_front,slow_back),(slow_front,fast_back),
                                    (fast_front,slow_back),(fast_front,fast_back)]):
            def path(v,s):return [[.5,0.,s*(2*vr-v)],[12.,0.,s*v]]
            paths=[path(vf,-sign),path(vb,sign),[[14.,.01,sign*.04]]]
            result[f'L{4*f+n:02d}']=dict(pose=[x,y,0.],goal=goal,org=org,paths=paths,radii=radii,
                family=f,layout=plan.GROUPS[n],limit=CAP,crossings=[1+dyf/vf,1+dyb/vb])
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

    assert fixed.sha(PRIOR)=='147d196b3bbcc5fba90bf33edca03ad4efd69c0b7d1ce626c51b7a05f08dc7b9'
    prior=read(PRIOR);leases.verify_inputs(prior)
    assert fixed.base.service.startticks(12187)!='70043' and fixed.base.service.startticks(16085)!='130879'
    assert workers.topology()==smt.topology()
    assert plan.synthetic() and net.digest(state())==plan.STATE and tuple(net.SIGMA)==plan.SCALE
    assert plan.OUT==OUT and len(plan.centers())==192 and not (fixed.RUNS/'t993_edge').exists()
    assert workers._resources()[0]==workers.CORES
    assert fixed.base.service.startticks(1025920)!='38533107' and fixed.base.service.startticks(1020318)!='38448852'
    seals={name:fixed.sha(fixed.RUNS/name/'LOCAL_READBACK.json') for name in
        ['t990_timing','t990_report','t991_memory','t990_evidence']}
    assert seals['t990_evidence']=='d3f521a2d66d6459cd982d92a4d8da92dcaf0ee9f53965527467d9193e01f381'
    for name,h in seals.items():
        folder=fixed.RUNS/name
        assert fixed.sha(folder/'LOCAL_READBACK.json')==h
        t.check_receipt(folder/'LOCAL_READBACK.json')
        for f in folder.rglob('START.json'):
            v=read(f);assert fixed.base.service.startticks(v['pid'])!=v['ticks']
    fresh=cards()
    assert len(fresh)==192 and len(set(tuple(c['pose']) for c in fresh.values()))==48
    assert len(set(tuple(c['goal']) for c in fresh.values()))==48
    for i in range(48):
        group=[fresh[f'L{4*i+j:02d}'] for j in range(4)]
        pos=[tracks(c)[1] for c in group]
        for e,(j,k) in enumerate(plan.EDGES):
            a,b=group[j],group[k]
            assert all(a[p]==b[p] for p in ('pose','goal','org','radii'))
            factor=e//2
            assert a['paths'][1-factor]==b['paths'][1-factor]
            assert np.max(abs(pos[j][500]-pos[k][500]))<1.e-12
            assert np.max(abs(pos[j][250]-pos[k][250]))>.0079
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
    d=l.y.provenance(fresh,sources);d['inputs'].update(prior['inputs'])

    for f in [HERE,CHAIN,PROTO,SOURCES,Path(plan.__file__),Path(plan.check.__file__),Path(workers.__file__),
              PRIOR,FIT,base.DOC/'NEXT_AFTER_T990.md',base.DOC/'T991_MEMORY_RESULTS.md',Path(plan.codec.__file__),base.DOC/'T993_EDGE_PROTOCOL.md',HERE.with_name('t990_confirm.py'),HERE.with_name('t993_memory.py'),HERE.with_name('t993_synthetic.py'),HERE.with_name('t993_trial.py'),HERE.with_name('t993_chain.sh'),HERE.with_name('t992_readback.py'),
              *[fixed.RUNS/k/'LOCAL_READBACK.json' for k in seals]]:
        d['inputs'][base.pin(f)]=fixed.sha(f)
    d.update(roles=ROLES,preflight=check,slots=plan.BINS,axes=list(plan.AXES),assignment=[plan.when(i) for i in range(192)],roots=192,centers=192,families=48,maximum=576*CAP,
             cap=CAP,policy=plan.STATE,bytes_max=960*2**20,optimizer_steps=0,resource=cal.resource(),cpus=smt.topology())
    leases.verify_inputs(d)
    print('READY',len(d['inputs']),check['policy'],d['resource'],d['min_gap'],flush=True)
    if not dry:
        assert set(range(8,16))==leases.resource_sample()[0]
        assert not (base.DOC/'T993_EDGE_AUTHORIZATION.json').exists()
        d.update(service_pid=int(os.environ['STAGE_SERVICE_PID']),service_ticks=fixed.base.service.startticks(int(os.environ['STAGE_SERVICE_PID'])))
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
        assert tot==a['counts']==score['analysis']['totals'] and tot['n']==192+len(end('schedule')['items'])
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
