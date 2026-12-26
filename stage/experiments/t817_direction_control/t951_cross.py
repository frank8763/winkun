"""Frozen T950 tracking on held-out same-radius scenes. Old/new predictions on identical packets."""
import sys
import time
import fcntl
import math
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t949_transfer as prior
import t950_tracking as repair
from t949_transfer import (base, cal, end, fixed, guard, l, leases, legacy, old, oldrun, p,
                           pilot, pred, prev, read, score, sensor, smt, t, tracks, w, write, FIT, DIGEST)

HERE=Path(__file__).resolve()
PROTO=base.DOC/'T951_CROSS_PROTOCOL.md'
AUTH=base.DOC/'T951_CROSS_AUTHORIZATION.json'
OUT=fixed.RUNS/'t951_cross'
LAST=prior.OUT
PANEL=fixed.RUNS/'t950_panel'
PANEL_AUTH=base.DOC/'T950_PANEL_AUTHORIZATION.json'
ARMS=['T934','T945','brake','T950']
ORDER=['zero','verify','test','score','audit','close']
for mod in (prior,pilot,w,legacy,oldrun):
    mod.OUT=OUT
for mod in (pilot,w,legacy,oldrun):
    mod.AUTH=AUTH


def cards():
    # Fixed new origins, independent dimensions. Balanced change direction across crossing sides.
    layouts=[
        (-3.026, 1.084, 1, 1.832,10.24,.224,12.53, .013,  .000),
        (-2.610,-2.302,-1, 1.947,10.41,.280,12.65, .001, -.014),
        (-3.317, 2.006, 1, 1.918,10.62,.340,12.32, .024, -.025),
        (-2.730,-1.114,-1, 1.889,10.13,.258,12.80, .020,  .013),
        (-3.652,-1.547, 1, 1.912,10.38,.287,12.47,-.012,  .019),
        (-2.999, 1.672,-1, 1.858,10.45,.196,12.29,-.018,  .000),
        (-2.513,-0.725, 1, 1.943,10.49,.364,12.69, .027, -.028),
        (-3.281, 0.834,-1, 1.875,10.02,.208,12.49, .016, -.019)]
    result={}
    for i,(x,y,side,xf,tf,xb,tb,drift,vf) in enumerate(layouts):
        yf=1.956+.018*(i%3)
        yb=2.064+.013*(i%4)
        shadow=i in (1,2,4,7)
        fx=xf-vf*tf
        third=[x+.48+1.74*(fx-.48),y+side*1.74*yf] if shadow else [x+3.329,y-side*1.433]
        org=[[x+fx,y+side*yf],[x+xb-tb*drift,y-side*yb],third]
        v=side*yb/tb
        ratio=1.46 if i in (0,3,5,6) else .61
        radius=.235+.004*(i%3)
        for mode in 'BCD':
            after={'B':[drift,v],'C':[drift,v*ratio],'D':[-.038,-side*.142]}[mode]
            paths=[[[tf+8.,vf,-side*yf/tf]],[[8.,drift,v],[21.,*after]],[[15.,.047,-side*.104]]]
            result[str(i)+mode]=dict(pose=[x,y,0.],goal=[x+2.791+.014*i,y],org=org,paths=paths,
                radii=[radius,radius,.218],limit=p.CAP,family=i,variant=mode)
    return result


def jobs(d,role):
    assert role=='test'
    return [(key,arm,dict(theta=d['theta'],offset=[-1.,0.] if arm=='brake' else None))
            for arm in ARMS for key in sorted(d['cards'])]


class Actor(prev.Actor):
    def __init__(self,L,arm,model,card,cfg):
        if arm!='T950':
            super().__init__(L,arm,model,card,cfg)
            return
        self.L=L
        self.q=repair.make(L,cfg['theta'])
        self.hidden=self.ctrl=None
        self.sat=[0,0]
        self.spin=0
        base.set_stream(self.q,None)


legacy.Actor=w.Actor=oldrun.Actor=Actor
legacy.jobs=jobs


def register():
    assert not OUT.exists() and not AUTH.exists()
    for folder in [PANEL,LAST,fixed.RUNS/'t949_report',prev.OUT]:
        guard()
        t.check_receipt(folder/'LOCAL_READBACK.json')
        for f in folder.rglob('START.json'):
            j=read(f)
            assert fixed.base.service.startticks(j['pid'])!=j['ticks']
    assert read(PANEL/'audit/RESULT.json')['state']=='AUDIT_PASS'
    saved=read(prior.AUTH)
    leases.verify_inputs(saved)
    panel=read(PANEL_AUTH)
    leases.verify_inputs(panel)
    assert fixed.sha(FIT)==DIGEST and saved['theta']==panel['theta']
    assert panel['inputs'][base.pin(Path(repair.__file__))]==fixed.sha(Path(repair.__file__))
    fresh=cards()
    assert len(fresh)==24 and len({tuple(c['pose']) for c in fresh.values()})==8
    for c in fresh.values():
        tracks(c)
    extra=[base.DOC/('T'+n+'_AUTHORIZATION.json') for n in
           ['916_YIELD','917_RISK','920_PAIR','921_DELAY','923_WINDOW','924_JOINT','927_TRIO',
            '928_TRIAL','931_REFRESH','934_TRIAL','938_SPEEDCHECK','939_ESCAPE','942_DUAL',
            '945_CLEAR','948_LEAD','949_TRANSFER']]
    d=l.y.provenance(fresh,extra)
    d['inputs'].update(saved['inputs'])
    for f in [HERE,PROTO,PANEL_AUTH,PANEL/'LOCAL_READBACK.json',PANEL/'audit/RESULT.json',
              LAST/'LOCAL_READBACK.json',LAST/'audit/RESULT.json',Path(repair.__file__),prior.HERE,prior.AUTH]:
        d['inputs'][base.pin(f)]=fixed.sha(f)
    d.update(roles=ORDER,arms=ARMS,theta=saved['theta'],maximum=96*p.CAP,actor_updates=0,
             forecast_updates=0,max_bytes=2**30,threshold=.5,lead_steps=[200,400],forecast_sha=DIGEST,
             resource=cal.resource(),cpus=smt.topology(),synthetic=repair.synthetic())
    leases.verify_inputs(d)
    guard()
    write(AUTH,d)
    OUT.mkdir()
    print('REGISTERED',len(d['inputs']),fixed.sha(AUTH),flush=True)


def analyze(rows, fit, path, cold, known):
    items=[]
    common={}
    for j,(r,z,a,x) in enumerate(rows):
        guard()
        arm=r['arm']
        states=z['states']
        new=repair.features(states)
        assert np.isfinite(new).all()
        if cold:
            cut=len(new)//2
            np.testing.assert_array_equal(new[:cut],repair.features(states[:cut]))
        if not known:
            root=arm,r['key'][0]
            if r['key'][1]=='B':
                common[root]=a[:4000],states[:41],new[:41]
            else:
                for got,ref in zip([a[:4000],states[:41],new[:41]],common[root],strict=True):
                    np.testing.assert_array_equal(got,ref)
        rec={k:r[k] for k in ('key','arm','outcome','steps','stopped_hit','min_gap')}
        assert rec['stopped_hit']==bool(a[-1,3] and math.dist(a[-1,:2],a[-501,:2])<.025)
        data=dict(repaired=new,original=x[:,0])
        for name in ('repaired','original'):
            for h in (200,400):
                weights=fit['heads']['memory'+str(h)]['weights']
                prob=pred.sigmoid(pred.design(data[name],h)@np.asarray(weights))
                data[name+str(h)]=prob
                if h==400:
                    rec[name]=score.classify(r,prob,cold)
                    if cold:
                        alarm=[k for k,v in enumerate(prob) if v>=.5]
                        lead=max([len(a)-100*k for k in alarm if a[-1,3] and 200<=len(a)-100*k<=400],default=None)
                        assert rec[name]['lead_steps']==lead
                        assert rec[name]['false_arrival']==bool(alarm and r['outcome']=='arrival')
        ids={int(c.rsplit('_',1)[1]) for c in r['contacts']}
        rec['hit_visible_early']=any(len(a)-k*100>=200 and ids.intersection(v) for k,v in enumerate(z['ids']))
        rec['hit_in_window']=any(200<=len(a)-k*100<=400 and ids.intersection(v) for k,v in enumerate(z['ids']))
        if known:
            with np.load(LAST/'score'/f'packet{j:02d}.npz') as ref:
                np.testing.assert_array_equal(ref['memory400'],data['original400'])
        dest=path/f'packet{j:02d}.npz'
        if cold:
            with np.load(dest,allow_pickle=False) as f:
                for key,arr in data.items():np.testing.assert_array_equal(arr,f[key])
        else:
            with dest.open('xb') as f:np.savez_compressed(f,**data)
        items.append(rec)
    primary=[r for r in items if r['arm']!='T950']
    assert len(primary)==(96 if known else 72)
    summary={m:score.totals(primary,m) for m in ('original','repaired')}
    main=summary['repaired']
    ok=all(main[v]['events']>=5 and main[v]['rate']>=.80 for v in ('regular','brake'))
    ok=bool(ok and main['all']['arrival'] and main['all']['false_rate']<=.20)
    groups={}
    for arm in sorted({r['arm'] for r in items}):
        group=[v for v in items if v['arm']==arm]
        assert len(group)==(32 if known else 24)
        groups[arm]=dict(n=len(group),physics=sum(v['steps'] for v in group),
            **{tag:sum(v['outcome']==tag for v in group) for tag in ('arrival','collision','timeout','boundary')},
            retained_gap=sum(v['outcome']=='arrival' and v['min_gap']>=.05 for v in group),
            stopped=sum(v['stopped_hit'] for v in group),
            warned=sum(v['stopped_hit'] and v['repaired']['timely'] for v in group))
    return dict(items=items,summary=summary,groups=groups,forecast_gate=ok)

def prior_rows():
    for j,r in enumerate(read(LAST/'test/RESULT.json')):
        guard()
        ep=LAST/'test'/f'slot{j%16}'/str(j//16)
        assert r==read(ep/'DONE.json')
        with np.load(ep/'trace.npz',allow_pickle=False) as ref:
            z=dict(ref)
        a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
        yield r,z,a,pred.features(z['states'])


def offline(work,d,cold):
    assert read(OUT/'test/FIT_SEAL.json')==dict(sha256=DIGEST)
    assert fixed.sha(FIT)==DIGEST
    folder=OUT/'score'
    fit=read(FIT)
    with ExitStack() as stack:
        L,N=l.bind(stack,work,14)
        sys.argv[1]='audit'
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        for name in ['mj_step','mj_step1','mj_step2']:
            stack.enter_context(patch.object(mj,name,base.core.forbid))
        stack.enter_context(patch.object(pred,'fit',base.core.forbid))
        geo=None
        if cold:
            guard()
            N.start(6,time.time()+1790)
            stack.callback(N.close)
            key=sorted(d['cards'])[0]
            h,_=tracks(d['cards'][key])
            with patch.object(p.sc,'layout',lambda model,card:p.layout(model,h)):
                session,_=p.sc.opened(d,key,N.worker,guard,work)
            stack.callback(session.close)
            m=session.env.model
            geo=mj,m,mj.MjData(m),old.surface.geometry_pairs(session.env)
        rows,frames=prior.collect(L,d,geo)
        if not cold:
            (folder/'new').mkdir()
            (folder/'regression').mkdir()
        new=analyze(rows,fit,folder/'new',cold,False)
        known=analyze(prior_rows(),fit,folder/'regression',cold,True)
        assert known['summary']['original']==read(LAST/'audit/RESULT.json')['summary']['memory']
        pairs=[]
        for j in range(24):
            a,z,raw,_=rows[j]
            b,y,other,_=rows[j+72]
            assert a['key']==b['key'] and (a['arm'],b['arm'])==('T934','T950')
            n=min(len(z['actions']),len(y['actions']))
            diff=np.flatnonzero((z['actions'][:n]!=y['actions'][:n]).any(axis=1))
            first=int(diff[0]) if len(diff) else None
            if first is not None:
                assert np.array_equal(z['states'][:first+1],y['states'][:first+1])
            pairs.append(dict(key=a['key'],before=a['outcome'],after=b['outcome'],
                before_gap=a['min_gap'],after_gap=b['min_gap'],same=np.array_equal(raw,other),first_change=first))
        ref,live=new['groups']['T934'],new['groups']['T950']
        lost=[v['key'] for v in pairs if v['before']=='arrival' and v['after']!='arrival']
        gained=[v['key'] for v in pairs if v['after']=='arrival' and v['before']!='arrival']
        gate=bool(not lost and gained and live['collision']<ref['collision'] and
                  live['retained_gap']>=ref['retained_gap'] and live['stopped']<=ref['stopped'] and
                  not live['timeout']+live['boundary'])
        result=dict(new=new,known=known,action_gate=gate,pairs=pairs,lost=lost,gained=gained)
        if not cold:
            return result
        assert result==end('score')
        for i,cpu in enumerate(smt.CPUS):
            assert read(OUT/'test'/f'slot{i}'/'START.json')['cpu']==cpu
        total=sum(v['steps'] for v in new['items'])
        assert total<=d['maximum'] and d['synthetic']==repair.synthetic()
        return dict(state='AUDIT_PASS',physics=total,missing=0,decisions=sum(len(x) for _,_,_,x in rows),
            geometry_rechecked=frames,actor_updates=0,forecast_updates=0,fit_sha=fixed.sha(FIT),
            score_sha=fixed.sha(folder/'RESULT.json'),known=known['summary'],new=new['summary'],
            groups=new['groups'],forecast_gate=new['forecast_gate'],action_gate=gate,
            eligible=bool(gate and new['forecast_gate'] and read(PANEL/'audit/RESULT.json')['eligible']),
            gained=gained,lost=lost,changed=sum(o['first_change'] is not None for o in pairs))


def run(role):
    cal.resource()
    if role=='prepare':
        return register()
    d=read(AUTH)
    leases.verify_inputs(d)
    guard()
    assert d['cards']==cards() and fixed.sha(FIT)==DIGEST
    if role!='zero':
        end(ORDER[ORDER.index(role)-1])
    if role=='close':
        a=end('audit')
        assert a['state']=='AUDIT_PASS' and a['score_sha']==fixed.sha(OUT/'score/RESULT.json')
        files=[HERE,PROTO,AUTH,FIT,Path(repair.__file__),prior.HERE,
               *sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['max_bytes']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(files),a['eligible'])
        return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):
            return prev.native(work,d,role)
        if role in ('score','audit'):
            return offline(work,d,role=='audit')
        assert role=='test'
        write(work/'FIT_SEAL.json',dict(sha256=DIGEST))
        slots=smt.supervise(work,d,role,HERE)
        return [slots[j%16][str(j//16)] for j in range(96)]
    result=l.record(work,execute)
    print(role,'PASS',result.get('eligible',len(result)) if isinstance(result,dict) else len(result),flush=True)


if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':
        smt.worker(sys.argv[2],int(sys.argv[3]),prev.native)
    else:
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(sys.argv[1])
