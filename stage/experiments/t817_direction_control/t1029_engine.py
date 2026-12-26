"""T992 engine, scoped to a variable number of roots. Original driver stays sealed."""
from pathlib import Path
import os,sys,time,random,math,fcntl,hashlib
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t952_trial as ref
from t952_trial import base,cal,end,fixed,guard,l,leases,legacy,old,oldrun,p,pilot,prev,read,sensor,smt,t,w,write
import t978_policy as net
import t1029_pairs as plan
import t1029_calibrate as cal29
import t988_workers as workers
from functools import lru_cache
HERE=Path(__file__).resolve()
OUT=fixed.RUNS/'t1029_matched'
PROTO=base.DOC/'T1029_MATCHED_PROTOCOL.md'
SOURCES=base.DOC/'T1029_MATCHED_SOURCES.md'
AUTH=base.DOC/'T1029_MATCHED_AUTHORIZATION.json'
CHAIN=HERE.with_name('t1029_chain.sh')
PRIOR=base.DOC/'T991_MEMORY_AUTHORIZATION.json'
ROLES=['zero','verify','center','schedule','measure','matched','sequence','score','review','audit','close']

CAP=8400
for mod in (pilot,w,legacy,oldrun):
    mod.OUT=OUT;mod.AUTH=AUTH
p.CAP=CAP
def tracks(c):
    with patch.object(p,'CAP',22000):return ref.tracks(c)
w.tracks=legacy.tracks=tracks

FIT=fixed.RUNS/'t979_policy/fit/RESULT.json'
@lru_cache(None)
def state():
    pars=read(FIT)['models']['ordinary_remaining']['state']
    assert net.digest(pars)==plan.STATE
    return pars


def jobs(d,role):
    if role=='center':return plan.centers()
    assert role in ('measure','sequence')
    q=end('schedule');plan.configure(q)
    return [tuple(v) for v in q['items' if role=='measure' else 'sequence']]

legacy.jobs=jobs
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
        for role in ('center','measure','sequence'):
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
    with patch.object(w,'jobs',lambda *_:batch),patch.object(p,'episode',cal29.measured),patch.object(w,'metrics',packed):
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
        files=[Path(__file__),HERE,HERE.with_name("t1029_calibrate.py"),PROTO,CHAIN,AUTH,SOURCES,Path(plan.codec.__file__),Path(workers.__file__),Path(plan.check.__file__),Path(net.__file__),Path(plan.__file__),*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['bytes_max']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(files),a['physics'],a['analysis']['support']['passed'],flush=True);return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return prev.native(work,d,role)

        if role=='matched':return plan.match_check(end('schedule'))
        if role=='schedule':
            q=plan.schedule(d)
            assert q==plan.schedule(d,True)
            print('FORKS',len(q['items']),flush=True)
            return q
        if role in ('center','measure','sequence'):
            jlist=jobs(d,role)
            slots=workers.supervise(work,d,role,HERE)
            return [slots[slot][str(idx)] for j in range(len(jlist)) for slot,idx in [plan.LOC[role][j]]]
        if role in ('score','review'):
            cold=role=='review'
            q=end('schedule');assert q==plan.schedule(d,cold)
            rows,n=collect(work,d,q,cold)
            result=dict(rows=rows,analysis=plan.analyze(rows,q,cold),raw={r:fixed.sha(OUT/r/'RESULT.json') for r in ('center','schedule','measure','matched','sequence')})
            if not cold:return result
            assert result==end('score')
            return dict(counts=counts(rows),geometry=n,sha=fixed.sha(OUT/'score/RESULT.json'))
        assert role=='audit'
        a=end('review');score=end('score')
        assert fixed.sha(OUT/'score/RESULT.json')==a['sha']
        assert all(fixed.sha(OUT/r/'RESULT.json')==v for r,v in score['raw'].items())
        tot=counts(score['rows']);summaries={}
        assert tot==a['counts']==score['analysis']['totals'] and tot['n']==plan.N*8
        assert tot['steps']<=d['maximum'] and a['geometry']>0
        for name in ('center','measure','sequence'):
            folder=OUT/name;v=read(folder/'SAMPLING.json')
            assert v['ledger_sha256']==fixed.sha(folder/'ISOLATION.jsonl') and v['pauses']==v['resumes']
            summaries[name]=v
        return dict(state='AUDIT_PASS',physics=tot['steps'],aux_steps=end('matched')['clones'],decisions=tot['decisions'],geometry_rechecked=a['geometry'],
            totals=tot,analysis=score['analysis'],actor_updates=0,missing=0,score_sha=a['sha'],resources=summaries)
    result=l.record(work,execute)
    print(role,'PASS',len(result),flush=True)
