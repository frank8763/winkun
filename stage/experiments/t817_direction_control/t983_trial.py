"""Bounded raw-observation recurrent navigation trial. One service, one-step causal probes."""
from pathlib import Path
import sys,time,os,random,math,fcntl,hashlib
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t952_trial as ref
from t952_trial import base,cal,end,fixed,guard,l,leases,legacy,old,oldrun,p,pilot,prev,read,sensor,smt,t,w,write
import t978_policy as net
import t983_timing as plan
import t983_waves as waves
from functools import lru_cache
HERE=Path(__file__).resolve()
OUT=fixed.RUNS/'t983_timing'
PROTO=base.DOC/'T983_TIMING_PROTOCOL.md'
SOURCES=base.DOC/'T983_TIMING_SOURCES.md'
AUTH=base.DOC/'T983_TIMING_AUTHORIZATION.json'
CHAIN=HERE.with_name('t983_chain.sh')
LOCK=base.DOC/'T983_TIMING_INPUTS.json'
PRIOR=base.DOC/'T982_LOCAL_AUTHORIZATION.json'
ROLES=['zero','verify','measure','score','review','audit','close']
TEST=plan.GROUP
CAP=8400
for mod in (pilot,w,legacy,oldrun):
    mod.OUT=OUT;mod.AUTH=AUTH
p.CAP=CAP
def tracks(c):
    with patch.object(p,'CAP',22000):return ref.tracks(c)
w.tracks=legacy.tracks=tracks

def cards():
    return read(base.DOC/'T980_LOCAL_AUTHORIZATION.json')['cards']

FIT=fixed.RUNS/'t979_policy/fit/RESULT.json'
@lru_cache(None)
def state():
    pars=read(FIT)['models']['ordinary_remaining']['state']
    assert net.digest(pars)==plan.STATE
    return pars

def jobs(d,role):
    assert role=='measure'
    q=d['schedule'];plan.configure(q)
    return [tuple(v) for v in q['items']]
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
    assert not OUT.exists() and not AUTH.exists() and not LOCK.exists()
    check=net.check(torch)
    assert fixed.sha(PRIOR)=='dee1cad5b9124e4dcc2858d91c4b9668406870dc728436bba68959cdb2a9c71c'
    prior=read(PRIOR);leases.verify_inputs(prior)
    assert fixed.base.service.startticks(975421)!='37894957'
    assert int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])>=10*2**20
    assert net.digest(state())==plan.STATE and tuple(net.SIGMA)==plan.SCALE and plan.synthetic()
    seals={'t980_local':'507e613cd274851273ff09d6a269acf2897a847755225b63e1ad39bbb259c1ae',
        't982_local':'838a7adacc5a9bd49cd24a8b76188c9ce116711996a63a256c51463e1a73e07a',
        't982_report':'41b8769f3cecec9c3a18d4751ef92dd099ab122a74144103a8ab2b777ebd4359'}
    for name,h in seals.items():
        root=fixed.RUNS/name;rec=root/'LOCAL_READBACK.json'
        assert fixed.sha(rec)==h
        t.check_receipt(rec)
        for f in root.rglob('START.json'):
            v=read(f);assert fixed.base.service.startticks(v['pid'])!=v['ticks']
    assert read(plan.ROOT/'audit/RESULT.json')['state']=='AUDIT_PASS'
    d=dict(inputs=prior['inputs'].copy(),cards=cards())
    for f in [HERE,CHAIN,PROTO,SOURCES,Path(plan.__file__),Path(plan.old.__file__),Path(waves.__file__),PRIOR,FIT,
              HERE.with_name('t917_risk.py'),base.DOC/'T982_LOCAL_RESULTS.md',base.DOC/'T982_LOCAL_SOURCES.md',
              base.DOC/'T980_LOCAL_AUTHORIZATION.json',*[fixed.RUNS/name/'LOCAL_READBACK.json' for name in seals]]:
        d['inputs'][base.pin(f)]=fixed.sha(f)
    d['inputs'].update({m['path']:m['sha256'] for m in read(plan.ROOT/'LOCAL_READBACK.json')['members'] if '/measure/slot' in m['path']})
    leases.verify_inputs(d)
    print('INPUTS',len(d['inputs']),cal.resource(),flush=True)
    if dry:return
    assert set(range(8,16))==leases.resource_sample()[0]
    # Pin the analysis rule before the first look at real trigger times.
    write(LOCK,d)
    q=plan.schedule();assert q==plan.schedule(True)
    plan.configure(q)
    d.update(roles=ROLES,preflight=check,slots=q['slots'],schedule=q,roots=48,arms=TEST,maximum=192*CAP,
        bytes_max=630*2**20,optimizer_steps=0,resource=cal.resource(),cpus=smt.topology())
    d['inputs'][base.pin(LOCK)]=fixed.sha(LOCK)
    assert 0<len(jobs(d,'measure'))<=192 and all(q['slots']['measure'])
    write(AUTH,d);OUT.mkdir();print('REGISTERED',fixed.sha(AUTH),len(q['items']),flush=True)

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
    plan.configure(d["schedule"])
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
        files=[LOCK,HERE,PROTO,CHAIN,AUTH,SOURCES,Path(net.__file__),Path(plan.__file__),*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['bytes_max']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(files),a['physics'],a['analysis']['passed'],flush=True);return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return prev.native(work,d,role)
        if role=='measure':
            slots=waves.supervise(work,d,role,HERE)
            return [slots[slot][str(idx)] for j in range(len(jobs(d,role))) for slot,idx in [plan.LOC[role][j]]]
        if role in ('score','review'):
            cold=role=='review'
            rows,n=collect(work,d,'measure',cold)
            result=dict(rows=rows,analysis=plan.evidence(d['schedule'],rows,cold),raw=fixed.sha(OUT/'measure/RESULT.json'))
            if not cold:return result
            assert plan.schedule(True)==d['schedule']
            assert result==end('score')
            return dict(counts=counts(rows),geometry=n,sha=fixed.sha(OUT/'score/RESULT.json'))
        assert role=='audit'
        a=end('review');score=end('score')
        assert fixed.sha(OUT/'score/RESULT.json')==a['sha'] and score['raw']==fixed.sha(OUT/'measure/RESULT.json')
        tot=counts(score['rows'])
        assert tot==a['counts'] and tot['n']==len(d['schedule']['items']) and tot['steps']<=d['maximum'] and a['geometry']>0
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

