"""Bounded raw-observation recurrent navigation trial. One service, one-step causal probes."""
from pathlib import Path
import sys,time,os,random,math,fcntl,hashlib
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t952_trial as ref
from t952_trial import base,cal,end,fixed,guard,l,leases,legacy,old,oldrun,p,pilot,prev,read,sensor,smt,t,w,write
import t978_policy as net
import t980_effect as plan
from functools import lru_cache
HERE=Path(__file__).resolve()
OUT=fixed.RUNS/'t980_local'
PROTO=base.DOC/'T980_LOCAL_PROTOCOL.md'
SOURCES=base.DOC/'T980_LOCAL_SOURCES.md'
AUTH=base.DOC/'T980_LOCAL_AUTHORIZATION.json'
CHAIN=HERE.with_name('t980_chain.sh')
PRIOR=base.DOC/'T979_POLICY_AUTHORIZATION.json'
ROLES=['zero','verify','measure','score','review','audit','close']
TEST=plan.ARMS
CAP=8400
for mod in (pilot,w,legacy,oldrun):
    mod.OUT=OUT;mod.AUTH=AUTH
p.CAP=CAP
def tracks(c):
    with patch.object(p,'CAP',22000):return ref.tracks(c)
w.tracks=legacy.tracks=tracks

def cards():
    u=random.Random(2026121520).uniform
    result={}
    for i in range(48):
        key=f'L{i:02d}'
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
    assert net.digest(pars)==plan.STATE
    return pars

def jobs(d,role):
    assert role=='measure'
    return [(f'L{i:02d}',arm,dict(seed=plan.seed(i,j),sha=plan.STATE))
            for j,arm in enumerate(TEST) for i in range(plan.N)]
class Actor:
    def __init__(self,L,arm,model,card,cfg):
        if arm=='T917':cfg=dict(seed=None,sha=plan.STATE)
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
    assert fixed.sha(PRIOR)=='0e6d3ca9948850ce92b5d44b9c0c7d5968d30f3cde48103798b24bd0f90bf662'
    prior=read(PRIOR);leases.verify_inputs(prior)
    assert check['policy']==prior['preflight']['policy']
    assert fixed.base.service.startticks(969133)!='37711412'
    assert int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])>=18*2**20
    assert fixed.sha(fixed.RUNS/'t979_policy/LOCAL_READBACK.json')=='667bc321c0441285952db075103f6213c45143e2016f0595df9ac799072c03d5'
    assert fixed.sha(fixed.RUNS/'t979_report/LOCAL_READBACK.json')=='e905ccbe95074e21e194c430dd8a4626242e7520bc3d25f0fe9a4f00151c66a4'
    for name in ('t979_policy','t979_report'):
        root=fixed.RUNS/name
        t.check_receipt(root/'LOCAL_READBACK.json')
        for f in [*root.rglob('START.json'),*root.rglob('start*.json'),*root.rglob('ROLE.json')]:
            v=read(f);assert fixed.base.service.startticks(v['pid'])!=v['ticks']
    fresh=cards()
    assert len(fresh)==48 and len(set(tuple(c['pose']) for c in fresh.values()))==48
    assert len(set(tuple(c['goal']) for c in fresh.values()))==48
    assert net.digest(state())==plan.STATE
    assert tuple(net.SIGMA)==plan.SCALE and plan.K==5
    assert fixed.sha(FIT)==read(fixed.RUNS/'t979_policy/train_audit/RESULT.json')['sha']
    assert plan.perturb(dict(seed=None)).sum()==0
    for i in range(plan.N):
        for j in range(1,5):
            x=plan.perturb(dict(seed=plan.seed(i,j)))
            assert np.flatnonzero(x.any(axis=1)).tolist()==[plan.K]
    for c in fresh.values():
        tracks(c)
        assert all(math.dist(c['org'][i],c['org'][j])>c['radii'][i]+c['radii'][j]
                   for i,j in [(0,1),(0,2),(1,2)])
    sources=[base.DOC/('T'+n+'_AUTHORIZATION.json') for n in
        ['916_YIELD','917_RISK','920_PAIR','921_DELAY','923_WINDOW','924_JOINT','927_TRIO',
        '928_TRIAL','931_REFRESH','934_TRIAL','938_SPEEDCHECK','939_ESCAPE','942_DUAL','945_CLEAR',
        '948_LEAD','949_TRANSFER','951_CROSS','952_TRIAL','955_TRIAL','956_JOINT','957_RETURN','958_SPEED',
        '959_PAIRED','962_SWEEP','963_RISK','965_POLICY','966_CONTROL','968_PAIR','969_SCALE','970_EARLY','971_RANK','973_MOTION','974_SEGMENT','975_EVENT','976_FEASIBLE','977_BREACH','978_POLICY','979_POLICY']]
    d=l.y.provenance(fresh,sources);d['inputs'].update(prior['inputs'])
    for f in [HERE,CHAIN,PROTO,SOURCES,Path(net.__file__),Path(ref.__file__),PRIOR,
             Path(plan.__file__),HERE.with_name('t965_policy.py'),HERE.with_name('t979_trial.py'),HERE.with_name('t979_sampling.py'),FIT,
             base.DOC/'T979_POLICY_RESULTS.md',base.DOC/'T979_POLICY_PROTOCOL.md',base.DOC/'ACTOR_LOCAL_RISK_INTERFACE.md',
             base.DOC/'T978_CREDIT_NOTE.md',fixed.RUNS/'t979_policy/LOCAL_READBACK.json',fixed.RUNS/'t979_report/LOCAL_READBACK.json']:
        d['inputs'][base.pin(f)]=fixed.sha(f)
    d.update(roles=ROLES,preflight=check,slots=plan.BINS,roots=48,probes=192,centers=48,arms=TEST,maximum=240*CAP,policy=plan.STATE,fork=plan.K,cap=CAP,
        bytes_max=800*2**20,optimizer_steps=0,cold_discarded=0,resource=cal.resource(),cpus=smt.topology())
    leases.verify_inputs(d);assert len(jobs(d,'measure'))==240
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
            assert np.array_equal(z['actions'][0],proof[k]['action'])
            mu,latent=np.array(actor.q.means),np.array(actor.q.draws)
            assert np.array_equal(np.tanh(latent).astype('f4'),z['actions'])
            g=np.load(ep/'geometry.npy',allow_pickle=False,mmap_mode='r')
            gap=[float(min(g[:,b])) for b in [20,21,22]] if cold else g[:,20:23].min(0).tolist()
            for name in r['contacts']:gap[p.NAMES.index(name)]=0.
            assert gap[2]>.15 and len(r['contacts'])<=1
            contact=p.NAMES.index(r['contacts'][0]) if r['contacts'] else None
            labels.append(plan.row(k,arm,cfg,r,mu,latent,z,a,g,gap,contact,cold))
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
        if role=='measure':
            slots=smt.supervise(work,d,role,HERE)
            return [slots[slot][str(idx)] for j in range(len(jobs(d,role))) for slot,idx in [plan.LOC[role][j]]]
        if role in ('score','review'):
            cold=role=='review'
            rows,n=collect(work,d,'measure',cold)
            result=dict(rows=rows,analysis=plan.analyze(rows,cold),raw=fixed.sha(OUT/'measure/RESULT.json'))
            if not cold:return result
            assert result==end('score')
            return dict(counts=counts(rows),geometry=n,sha=fixed.sha(OUT/'score/RESULT.json'))
        assert role=='audit'
        a=end('review');score=end('score')
        assert fixed.sha(OUT/'score/RESULT.json')==a['sha'] and score['raw']==fixed.sha(OUT/'measure/RESULT.json')
        tot=counts(score['rows'])
        assert tot==a['counts'] and tot['n']==240 and tot['steps']<=d['maximum'] and a['geometry']>0
        return dict(state='AUDIT_PASS',physics=tot['steps'],decisions=tot['decisions'],geometry_rechecked=a['geometry'],
            totals=tot,analysis=score['analysis'],actor_updates=0,missing=0,score_sha=a['sha'])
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

