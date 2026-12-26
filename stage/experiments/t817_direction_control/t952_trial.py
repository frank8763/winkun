"""Matched training-only policy update and held-out causal comparison."""
import t952_policy as policy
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
PROTO=base.DOC/'T952_TRIAL_PROTOCOL.md'
AUTH=base.DOC/'T952_TRIAL_AUTHORIZATION.json'
OUT=fixed.RUNS/'t952_trial'
LAST=fixed.RUNS/'t951_cross'
PREV=base.DOC/'T951_CROSS_AUTHORIZATION.json'
PANEL=fixed.RUNS/'t950_panel'
PANEL_AUTH=base.DOC/'T950_PANEL_AUTHORIZATION.json'
ARMS=['T934','T945','brake','T950','T952']
ORDER=['zero','verify','train','fit','test','score','audit','close']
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
        x+=.071-.013*i
        y-=.086+.019*i
        xf+=.021*(-1)**i
        xb+=.012*(-1)**(i//2)
        tf+=.08
        tb-=.087
        drift-=.002
        yf=1.973+.018*(i%3)
        yb=2.083+.013*(i%4)
        shadow=i in (1,2,4,7)
        fx=xf-vf*tf
        third=[x+.48+1.74*(fx-.48),y+side*1.74*yf] if shadow else [x+3.329,y-side*1.433]
        org=[[x+fx,y+side*yf],[x+xb-tb*drift,y-side*yb],third]
        v=side*yb/tb
        ratio=1.49 if i in (0,3,5,6) else .58
        radius=.233+.004*(i%3)
        for mode in 'BCD':
            after={'B':[drift,v],'C':[drift,v*ratio],'D':[-.038,-side*.142]}[mode]
            paths=[[[tf+8.,vf,-side*yf/tf]],[[8.,drift,v],[21.,*after]],[[15.,.047,-side*.104]]]
            result[str(i)+mode]=dict(pose=[x,y,0.],goal=[x+2.817+.014*i,y],org=org,paths=paths,
                radii=[radius,radius,.218],limit=p.CAP,family=i,variant=mode)
    for i in range(16):
        x=-3.811+.082*i
        y=-2.297+.271*i
        side=(-1)**i
        xf=1.82+.047*(i%5)
        xb=.188+.052*((i*3)%5)
        tf=10.08+.131*(i%4)
        tb=12.27+.117*(i%5)
        drift=(.0,.022,-.016,.012)[(i//2)%4]
        vf=(-.018,.0,.017,-.008)[(i//4)]
        dy=1.935+.02*(i%3)
        v=side*2.11/tb
        org=[[x+xf-vf*tf,y+side*dy],[x+xb-drift*tb,y-side*2.11],[x+3.39,y-side*1.38]]
        mult=(1.,1.42,.64,1.)[(i//2)%4]
        paths=[[[tf+8.,vf,-side*dy/tf]],[[8.,drift,v],[21.,drift,v*mult]],[[15.,.05,-side*.10]]]
        rad=.23+.005*(i%4)
        result['F%02d'%i]=dict(pose=[x,y,0.],goal=[x+2.78+.017*(i%5),y],org=org,
                    paths=paths,radii=[rad,rad,.216],limit=p.CAP,family=8+i,variant='fit')
    return result


PROBES={'base':[0.,0.],'advance':[1.,0.],'joint':[1.,.29]}

def jobs(d,role):
    assert role in ('train','test')
    train=role=='train'
    keys=sorted(k for k in d['cards'] if k.startswith('F')==train)
    g=None if train else end('fit')['gain']
    return [(key,arm,dict(theta=d['theta'],offset=[-1.,0.] if arm=='brake' else None,
            gain=PROBES[arm] if train else g if arm=='T952' else None))
            for arm in (PROBES if train else ARMS) for key in keys]

class Actor(prev.Actor):
    def __init__(self,L,arm,model,card,cfg):
        if arm not in ('T950','T952',*PROBES):
            super().__init__(L,arm,model,card,cfg)
            return
        self.L=L
        self.q=repair.make(L,cfg['theta']) if arm=='T950' else policy.make(L,cfg['theta'],cfg['gain'])
        self.hidden=self.ctrl=None
        self.sat=[0,0]
        self.spin=0
        base.set_stream(self.q,None)


legacy.Actor=w.Actor=oldrun.Actor=Actor
legacy.jobs=jobs


def register():
    assert not OUT.exists() and not AUTH.exists()
    for folder in [PANEL,LAST,fixed.RUNS/'t950_report',prev.OUT]:
        guard()
        t.check_receipt(folder/'LOCAL_READBACK.json')
        for f in folder.rglob('START.json'):
            j=read(f)
            assert fixed.base.service.startticks(j['pid'])!=j['ticks']
    assert read(PANEL/'audit/RESULT.json')['state']=='AUDIT_PASS'
    saved=read(PREV)
    leases.verify_inputs(saved)
    panel=read(PANEL_AUTH)
    leases.verify_inputs(panel)
    assert fixed.sha(FIT)==DIGEST and saved['theta']==panel['theta']
    assert panel['inputs'][base.pin(Path(repair.__file__))]==fixed.sha(Path(repair.__file__))
    fresh=cards()
    assert len(fresh)==40 and len({tuple(c['pose']) for c in fresh.values()})==24
    for c in fresh.values():
        tracks(c)
    extra=[base.DOC/('T'+n+'_AUTHORIZATION.json') for n in
           ['916_YIELD','917_RISK','920_PAIR','921_DELAY','923_WINDOW','924_JOINT','927_TRIO',
            '928_TRIAL','931_REFRESH','934_TRIAL','938_SPEEDCHECK','939_ESCAPE','942_DUAL',
            '945_CLEAR','948_LEAD','949_TRANSFER','951_CROSS']]
    d=l.y.provenance(fresh,extra)
    d['inputs'].update(saved['inputs'])
    for f in [HERE,PROTO,PANEL_AUTH,PANEL/'LOCAL_READBACK.json',PANEL/'audit/RESULT.json',
              LAST/'LOCAL_READBACK.json',LAST/'audit/RESULT.json',Path(repair.__file__),prior.HERE,prior.AUTH,PREV,Path(policy.__file__)]:
        d['inputs'][base.pin(f)]=fixed.sha(f)
    d.update(roles=ORDER,arms=ARMS,theta=saved['theta'],maximum=168*p.CAP,actor_updates=1,probes=PROBES,
             forecast_updates=0,max_bytes=2**31,threshold=.5,lead_steps=[200,400],forecast_sha=DIGEST,
             resource=cal.resource(),cpus=smt.topology(),synthetic=policy.synthetic())
    leases.verify_inputs(d)
    guard()
    write(AUTH,d)
    OUT.mkdir()
    print('REGISTERED',len(d['inputs']),fixed.sha(AUTH),flush=True)


def collect(L,d,geo,role):
    rows=[];frames=0
    for j,(r,q,z,a,c) in enumerate(legacy.verify(L,d,role)):
        ep=OUT/role/f'slot{j%16}'/str(j//16)
        if geo is not None:
            h,_=tracks(c)
            p.layout(geo[1],h)
            assert [float(geo[1].geom(n).size[0]) for n in p.NAMES[:3]]==c['radii']
        frames+=sensor.validate(ep,r,a,geo,c,tracks,p,guard)
        assert r['stopped_hit']==bool(a[-1,3] and math.dist(a[-1,:2],a[-501,:2])<.025)
        rows.append((r,z,a,q))
    assert len(rows)==(48 if role=='train' else 120)
    return rows,frames

def learn(rows,cold):
    # One KL-regularised update of three paired policy masses, distilled to a single mean.
    summary=[]
    for r,z,a,q in rows:
        assert r['key'].startswith('F') and r['arm'] in PROBES
        cost=1.5*(r['outcome'] in ('collision','boundary'))+r['stopped_hit']+max(0.,.08-max(0.,r['min_gap']))/.08
        reward=(r['outcome']=='arrival')-.10*len(a)/p.CAP-.02*r['stopped_s']
        summary.append(dict(key=r['key'],arm=r['arm'],reward=reward,cost=cost,steps=len(a),outcome=r['outcome'],
                            commitment=sum(w>0 for w,s,b in q.commit),gap=r['min_gap']))
    val=np.array([r['reward']-r['cost'] for r in summary]).reshape(3,16)
    delta=(val-val[:1]).mean(axis=1)
    prior=np.array([.15,.425,.425])
    weights=prior*np.exp(delta/.35)
    weights/=weights.sum()
    gain=[float(weights[1:].sum()),float(.29*weights[2]/weights[1:].sum())]
    if cold:
        for i in range(16):
            assert len({r['key'] for r in summary[i::16]})==1
        check=[p*math.exp((sum(row)-sum(val[0]))/(16*.35)) for p,row in zip(prior,val)]
        np.testing.assert_allclose(gain,[sum(check[1:])/sum(check),.29*check[2]/sum(check[1:])],atol=1.e-13,rtol=0)
    return dict(gain=gain,weights=weights.tolist(),advantages=delta.tolist(),rows=summary,
                training_steps=sum(v['steps'] for v in summary),actor_updates=1)

def analyze(rows, fit, path, cold):
    items=[]
    common={}
    for j,(r,z,a,q) in enumerate(rows):
        guard()
        arm=r['arm']
        states=z['states']
        new=policy.features(states)
        assert np.isfinite(new).all()
        if cold:
            cut=len(new)//2
            np.testing.assert_array_equal(new[:cut],policy.features(states[:cut]))
        root=arm,r['key'][0]
        if r['key'][1]=='B':
            common[root]=a[:4000],states[:41],new[:41]
        else:
            for got,ref in zip([a[:4000],states[:41],new[:41]],common[root],strict=True):
                np.testing.assert_array_equal(got,ref)
        rec={k:r[k] for k in ('key','arm','outcome','steps','stopped_hit','min_gap')}
        assert rec['stopped_hit']==bool(a[-1,3] and math.dist(a[-1,:2],a[-501,:2])<.025)
        rec['stopped_s']=r['stopped_s']
        rec['early_s']=float(.2*sum(np.linalg.norm(a[k,:2]-a[k-500,:2])<.025 for k in range(500,min(4000,len(a)),100)))
        rec['commit']=sum(w>0 for w,s,b in getattr(q,'commit',[]))
        data=dict(repaired=new,original=repair.features(states))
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
        dest=path/f'packet{j:02d}.npz'
        if cold:
            with np.load(dest,allow_pickle=False) as f:
                for key,arr in data.items():np.testing.assert_array_equal(arr,f[key])
        else:
            with dest.open('xb') as f:np.savez_compressed(f,**data)
        items.append(rec)
    primary=[r for r in items if r['arm'] in ARMS[:3]]
    assert len(primary)==72
    summary={m:score.totals(primary,m) for m in ('original','repaired')}
    main=summary['repaired']
    ok=all(main[v]['events']>=5 and main[v]['rate']>=.80 for v in ('regular','brake'))
    ok=bool(ok and main['all']['arrival'] and main['all']['false_rate']<=.20)
    groups={}
    for arm in sorted({r['arm'] for r in items}):
        group=[v for v in items if v['arm']==arm]
        assert len(group)==24
        groups[arm]=dict(n=len(group),physics=sum(v['steps'] for v in group),
            **{tag:sum(v['outcome']==tag for v in group) for tag in ('arrival','collision','timeout','boundary')},
            retained_gap=sum(v['outcome']=='arrival' and v['min_gap']>=.05 for v in group),
            early_s=sum(v['early_s'] for v in group),active=sum(v['commit']>0 for v in group),stopped=sum(v['stopped_hit'] for v in group),
            warned=sum(v['stopped_hit'] and v['repaired']['timely'] for v in group))
    return dict(items=items,summary=summary,groups=groups,forecast_gate=ok)

def offline(work,d,role):
    cold=role=='audit'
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
        tf=0
        if role=='fit' or cold:
            train,tf=collect(L,d,geo,'train')
            update=learn(train,cold)
            if not cold:return update
            assert end('fit')==update
        assert read(OUT/'test/FIT_SEAL.json')==dict(warning=DIGEST,control=fixed.sha(OUT/'fit/RESULT.json'))
        rows,frames=collect(L,d,geo,'test')
        new=analyze(rows,fit,folder,cold)
        pairs=[]
        for j in range(24):
            a,z,raw,_=rows[j+72]
            b,y,other,_=rows[j+96]
            assert a['key']==b['key'] and (a['arm'],b['arm'])==('T950','T952')
            n=min(len(z['actions']),len(y['actions']))
            diff=np.flatnonzero((z['actions'][:n]!=y['actions'][:n]).any(axis=1))
            first=int(diff[0]) if len(diff) else None
            if first is not None:
                assert np.array_equal(z['states'][:first+1],y['states'][:first+1])
            pairs.append(dict(key=a['key'],before=a['outcome'],after=b['outcome'],
                before_gap=a['min_gap'],after_gap=b['min_gap'],same=np.array_equal(raw,other),first_change=first))
        ref,live=new['groups']['T950'],new['groups']['T952']
        lost=[v['key'] for v in pairs if v['before']=='arrival' and v['after']!='arrival']
        gained=[v['key'] for v in pairs if v['after']=='arrival' and v['before']!='arrival']
        gate=bool(not lost and gained and live['collision']<ref['collision'] and
                  live['retained_gap']>=ref['retained_gap'] and live['stopped']<=ref['stopped'] and
                  live['early_s']<ref['early_s'] and not live['timeout']+live['boundary'])
        result=dict(new=new,action_gate=gate,pairs=pairs,lost=lost,gained=gained)
        if not cold:
            return result
        assert result==end('score')
        for i,cpu in enumerate(smt.CPUS):
            assert read(OUT/'test'/f'slot{i}'/'START.json')['cpu']==cpu
        total=update['training_steps']+sum(v['steps'] for v in new['items'])
        assert total<=d['maximum'] and d['synthetic']==policy.synthetic()
        return dict(state='AUDIT_PASS',physics=total,missing=0,decisions=sum(len(z["states"]) for _,z,_,_ in train+rows),
            geometry_rechecked=frames+tf,actor_updates=1,training=update["training_steps"],gain=update["gain"],forecast_updates=0,fit_sha=fixed.sha(FIT),
            score_sha=fixed.sha(folder/'RESULT.json'),new=new['summary'],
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
        files=[HERE,PROTO,AUTH,FIT,Path(repair.__file__),prior.HERE,Path(policy.__file__),
               *sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['max_bytes']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(files),a['eligible'])
        return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):
            return prev.native(work,d,role)
        if role in ('fit','score','audit'):
            return offline(work,d,role)
        assert role in ('train','test')
        if role=='test':write(work/'FIT_SEAL.json',dict(warning=DIGEST,control=fixed.sha(OUT/'fit/RESULT.json')))
        slots=smt.supervise(work,d,role,HERE)
        return [slots[j%16][str(j//16)] for j in range(len(jobs(d,role)))]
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
