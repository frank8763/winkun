"""Training-only short braking proxy. Matched two-arm trial on unseen origins."""
import math, random, statistics, time, fcntl, sys
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t952_trial as ref
from t952_trial import (base,cal,end,fixed,guard,l,leases,legacy,old,oldrun,p,pilot,
                        prev,read,sensor,smt,t,tracks,w,write,policy)
HERE=Path(__file__).resolve()
CHAIN=HERE.with_name('t962_chain.sh')
PROTO=base.DOC/'T962_SWEEP_PROTOCOL.md'
AUTH=base.DOC/'T962_SWEEP_AUTHORIZATION.json'
OUT=fixed.RUNS/'t962_sweep'
PRIOR=base.DOC/'T959_PAIRED_AUTHORIZATION.json'
SOURCES=base.DOC/'T962_BRAKE_SOURCES.md'
ARMS=['regular','sweep']
ORDER=['zero','verify','train','fit','test','audit','close']
PROBES=ref.PROBES
for mod in (pilot,w,legacy,oldrun):
    mod.OUT=OUT
    mod.AUTH=AUTH

def cards():
    rng=random.Random(2026121502)
    u=rng.uniform
    new={}
    for i in range(32):
        side=(-1)**i
        shadow=(i//2)%2==0
        x,y=u(-3.82,-2.46),u(-1.96,1.96)
        xf,tf,xb,tb=u(1.68,2.08),u(10.03,11.16),u(.16,.40),u(11.74,12.92)
        drift,vf=u(-.021,.021),u(-.023,.023)
        yf,yb=u(1.945,2.05),u(2.07,2.15)
        fx=xf-vf*tf
        third=[x+.48+1.74*(fx-.48),y+side*1.74*yf] if shadow else [x+3.329,y-side*1.433]
        org=[[x+fx,y+side*yf],[x+xb-tb*drift,y-side*yb],third]
        v=side*yb/tb
        ratio=1.42 if (i//8)%2==0 else .60
        radius=u(.228,.243)
        goal=[x+u(2.84,3.),y]
        # Train: one predeclared condition per root. Test: a moving condition plus a reversal.
        modes='BCDBDCBCDBDCBCDB'[i] if i<16 else ('BD' if (i//4)%2==0 else 'CD')
        tag=f'F{i:02d}' if i<16 else f'H{i-16:02d}'
        for mode in modes:
            after={'B':[drift,v],'C':[drift,v*ratio],'D':[-.038,-side*.142]}[mode]
            paths=[[[tf+8.,vf,-side*yf/tf]],[[8.,drift,v],[21.,*after]],[[15.,.047,-side*.104]]]
            new[tag+mode]=dict(pose=[x,y,0.],goal=goal,org=org,paths=paths,
                radii=[radius,radius,.218],limit=p.CAP,family=i,variant=mode,shadow=shadow)
    return new

def jobs(d,role):
    assert role in ('train','test')
    train=role=='train'
    gains=PROBES if train else end('fit')['gain']
    keys=sorted(k for k in d['cards'] if k.startswith('F' if train else 'H'))
    return [(k,arm,dict(theta=d['theta'],offset=None,gain=gains[arm]))
            for arm in (PROBES if train else ARMS) for k in keys]

class Actor(ref.Actor):
    def __init__(self,L,arm,model,card,cfg):
        super().__init__(L,'T952' if arm in ARMS else arm,model,card,cfg)

legacy.Actor=w.Actor=oldrun.Actor=Actor
legacy.jobs=jobs

def braking(a,c,decel,cold):
    # Pose index 0 is reset. People follow exogenous tracks, unavailable to actor.
    q=np.vstack([c['pose'],a[:,:3]])
    ped=np.concatenate([np.array(c['org'])[None],a[:,7:13].reshape(-1,3,2)])
    idx=np.arange(0,len(q)-400,100)
    assert len(idx)>=4 and decel>0
    grid=idx[:,None]+np.arange(0,401,10)
    pose=q[grid].copy()
    start=q[idx];u=q[idx+100]
    yaw=np.unwrap(np.stack([start[:,2],u[:,2]]),axis=0)
    da=yaw[1]-yaw[0]
    v=np.linalg.norm(u[:,:2]-start[:,:2],axis=1)/.2
    # Travel direction follows signed chord projection. Slip is not modelled.
    mid=yaw[0]+da*.5
    sign=np.where(((u[:,0]-start[:,0])*np.cos(mid)+(u[:,1]-start[:,1])*np.sin(mid))>=0,1.,-1.)
    if not cold:
        t0=np.minimum(.02*np.arange(1,31)[None,:],v[:,None]/decel)
        s=t0*(v[:,None]-.5*decel*t0)
        bend=s*(da/np.maximum(v*.2,1e-12))[:,None]
        chord=s*sign[:,None]*np.sinc(bend/(2*np.pi))
        angle=yaw[1,:,None]+.5*bend
        pose[:,11:,0]=u[:,0,None]+chord*np.cos(angle)
        pose[:,11:,1]=u[:,1,None]+chord*np.sin(angle)
        pose[:,11:,2]=yaw[1,:,None]+bend
    else:
        # Independent complex arc integral and expanded-rectangle implementation below.
        for j in range(len(idx)):
            speed=math.dist(start[j,:2],u[j,:2])/.2
            psi=u[j,2];angle=math.remainder(psi-start[j,2],2*math.pi)
            k=angle/max(.2*speed,1e-12)
            for h in range(1,31):
                t1=min(h/50,speed/decel)
                dist=speed*t1-decel*t1**2/2
                z=dist*k
                offset=dist if abs(z)<1e-13 else np.expm1(1j*z)/(1j*k)
                pt=complex(*u[j,:2])+sign[j]*np.exp(1j*psi)*offset
                pose[j,h+10]=[pt.real,pt.imag,psi+z]
    delta=ped[grid]-pose[:,:,None,:2]
    ang=pose[:,:,None,2]
    if cold:
        local=(delta[...,0]+1j*delta[...,1])*np.exp(-1j*ang)
        x,y=abs(local.real),abs(local.imag)
        gap=np.minimum(np.sqrt(np.maximum(x-.43,0)**2+np.maximum(y-.27,0)**2),
              np.sqrt((x-np.clip(x,.18,.42))**2+(y-np.clip(y,.235,.305))**2))-c['radii']
    else:
        x=delta[...,0]*np.cos(ang)+delta[...,1]*np.sin(ang)
        y=delta[...,1]*np.cos(ang)-delta[...,0]*np.sin(ang)
        gap=ref.pred.footprint(x,y,np.array(c['radii']))
    g=gap.min(axis=(1,2))
    assert np.isfinite(g).all()
    cost=float(np.clip(1-np.sort(g)[:4]/.08,0.,1.).mean())
    return dict(cost=cost,windows=len(idx),not_stopped=int((v>decel*.6).sum()),
                truncated=(len(a)+99)//100-len(idx),overlap=int((g<=0).sum()),minima=g.tolist())

def estimate(L,d,geo=None):
    cold=geo is not None
    rows=[];frames=0;values=[]
    for j,(r,actor,z,a,c) in enumerate(legacy.verify(L,d,'train')):
        guard()
        if cold:
            h,_=tracks(c);p.layout(geo[1],h)
        ep=OUT/'train'/f'slot{j%16}'/str(j//16)
        frames+=sensor.validate(ep,r,a,geo,c,tracks,p,guard)
        assert r['stopped_hit']==bool(a[-1,3] and math.dist(a[-1,:2],a[-501,:2])<.025)
        b=braking(a,c,d['deceleration'],cold)
        reward=(r['outcome']=='arrival')-.1*r['steps']/p.CAP-.02*r['stopped_s']
        cost=1.5*(r['outcome'] in ('collision','boundary'))+r['stopped_hit']+max(0.,.08-max(0.,r['min_gap']))/.08
        rows.append(dict(key=r['key'],arm=r['arm'],reward=reward,cost=cost,brake=b))
        values.append([reward-cost,reward-cost-b['cost']])
    assert len(rows)==48
    gain={}
    for arm,v in zip(ARMS,np.asarray(values).T.reshape(2,3,16),strict=True):
        prior=[.15,.425,.425]
        if cold:
            m=[a*math.exp(math.fsum(row)/(16*.35)) for a,row in zip(prior,v)]
            gain[arm]=[(m[1]+m[2])/sum(m),.29*m[2]/(m[1]+m[2])]
        else:
            m=np.array(prior)*np.exp((v-v[:1]).mean(axis=1)/.35)
            m/=m.sum()
            gain[arm]=[float(m[1:].sum()),float(.29*m[2]/m[1:].sum())]
    assert max(abs(x-y) for x,y in zip(*gain.values()))>1e-12, 'indistinguishable readouts'
    return dict(rows=rows,gain=gain,train_sha=fixed.sha(OUT/'train/RESULT.json')),frames

def fit(work,d):
    with ExitStack() as stack:
        L,_=l.bind(stack,work,14)
        sys.argv[1]='fit'
        return estimate(L,d)[0]

def register(dry=False):
    assert not OUT.exists() and not AUTH.exists()
    saved=read(PRIOR);leases.verify_inputs(saved)
    t.check_receipt((fixed.RUNS/'t959_paired')/'LOCAL_READBACK.json')
    for f in (fixed.RUNS/'t959_paired').rglob('START.json'):
        j=read(f);assert fixed.base.service.startticks(j['pid'])!=j['ticks']
    assert read((fixed.RUNS/'t959_paired')/'audit/RESULT.json')['state']=='AUDIT_PASS'
    fresh=cards()
    assert len(fresh)==48 and len({tuple(c['pose']) for c in fresh.values()})==32
    for c in fresh.values():tracks(c)
    extra=[base.DOC/('T'+n+'_AUTHORIZATION.json') for n in
           ['916_YIELD','917_RISK','920_PAIR','921_DELAY','923_WINDOW','924_JOINT','927_TRIO',
            '928_TRIAL','931_REFRESH','934_TRIAL','938_SPEEDCHECK','939_ESCAPE','942_DUAL',
            '945_CLEAR','948_LEAD','949_TRANSFER','951_CROSS','952_TRIAL','955_TRIAL','956_JOINT',
            '957_RETURN','958_SPEED','959_PAIRED']]
    d=l.y.provenance(fresh,extra)
    d['inputs'].update(saved['inputs'])
    assert fixed.sha(ref.FIT)==ref.DIGEST and p.CAP==22000
    for name in ['t960_xiong','t961_original']:
        src=fixed.RUNS/name
        t.check_receipt(src/'LOCAL_READBACK.json')
        for f in src.rglob('START.json'):
            j=read(f);assert fixed.base.service.startticks(j['pid'])!=j['ticks']
        d['inputs'][base.pin(src/'LOCAL_READBACK.json')]=fixed.sha(src/'LOCAL_READBACK.json')
    for f in [HERE,PROTO,CHAIN,SOURCES,PRIOR,ref.FIT,ref.HERE,fixed.RUNS/'t959_paired/LOCAL_READBACK.json']:
        d['inputs'][base.pin(f)]=fixed.sha(f)
    d.update(roles=ORDER,arms=ARMS,probes=PROBES,theta=saved['theta'],maximum=112*p.CAP,
             deceleration=read(ref.FIT)['deceleration'],analytical_fits=2,neural_updates=0,
             max_bytes=2**30,resource=cal.resource(),cpus=smt.topology())
    assert len(jobs(d,'train'))==48 and 2*sum(k.startswith('H') for k in fresh)==64
    assert 0<d['deceleration']<1
    leases.verify_inputs(d);guard()
    print('READY',d['deceleration'],d['min_gap'],d['resource'],flush=True)
    if not dry:
        assert set(range(8,16))==leases.resource_sample()[0]
        write(AUTH,d);OUT.mkdir()
        print('REGISTERED',len(d['inputs']),fixed.sha(AUTH),flush=True)

def metrics(rows):
    return dict(n=len(rows),physics=sum(r['steps'] for r in rows),
        **{k:sum(r['outcome']==k for r in rows) for k in ['arrival','collision','boundary','timeout']},
        front=sum(p.NAMES[0] in r['contacts'] for r in rows),clear=sum(r['clear'] for r in rows),stopped=sum(r['stopped_hit'] for r in rows),
        min_cm=100*min(r['min_gap'] for r in rows),median_cm=100*statistics.median(r['min_gap'] for r in rows))

def compare(index,arm):
    keys=sorted(index[arm])
    pairs=[]
    for key in keys:
        a,b=index[arm][key],index['sweep'][key]
        both=a['outcome']==b['outcome']=='arrival'
        pairs.append(dict(key=key,delta=int(b['clear'])-int(a['clear']),lost=a['outcome']=='arrival' and not both,
                    gained=b['outcome']=='arrival' and not both,cm=100*(b['min_gap']-a['min_gap']),
                    seconds=.002*(b['steps']-a['steps']) if both else None))
    roots=[sum(r['delta'] for r in pairs if r['key'][1:3]==f'{i:02d}') for i in range(16)]
    rng=np.random.default_rng(962)
    sample=np.array(roots)[rng.integers(0,16,(10000,16))].sum(axis=1)/32
    a,b=[metrics(list(index[n].values())) for n in (arm,'sweep')]
    lost=[v['key'] for v in pairs if v['lost']]
    passed=not lost and sum(roots)>0 and all(b[k]<=a[k] for k in ['front','collision','stopped','timeout','boundary'])
    passed=passed and all(r['delta']>=0 for r in pairs if r['key'].endswith('D'))
    return dict(pairs=pairs,root_delta=roots,interval=np.quantile(sample,[.025,.975]).tolist(),
                lost=lost,gained=[v['key'] for v in pairs if v['gained']],gate=passed)

def audit(work,d):
    with ExitStack() as stack:
        L,N=l.bind(stack,work,14)
        sys.argv[1]='audit'
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        for name in ['mj_step','mj_step1','mj_step2']:
            stack.enter_context(patch.object(mj,name,base.core.forbid))
        guard(); N.start(6,time.time()+1790);stack.callback(N.close)
        key=sorted(d['cards'])[0]
        h,_=tracks(d['cards'][key])
        with patch.object(p.sc,'layout',lambda model,card:p.layout(model,h)):
            session,_=p.sc.opened(d,key,N.worker,guard,work)
        stack.callback(session.close)
        m=session.env.model
        geo=mj,m,mj.MjData(m),old.surface.geometry_pairs(session.env)
        independent,frames=estimate(L,d,geo)
        locked=end('fit')
        assert independent['train_sha']==locked['train_sha']
        assert read(OUT/'test/FIT_SEAL.json')==dict(sha=fixed.sha(OUT/'fit/RESULT.json'))
        for k in ARMS:np.testing.assert_allclose(independent['gain'][k],locked['gain'][k],rtol=0,atol=1.e-13)
        for one,two in zip(locked['rows'],independent['rows'],strict=True):
            a1=one.pop('brake');a2=two.pop('brake')
            assert one==two
            for k in ['minima','cost']:np.testing.assert_allclose(a1.pop(k),a2.pop(k),rtol=0,atol=1.e-10)
            assert a1==a2
        decisions=0;index={arm:{} for arm in ARMS}
        for j,(r,actor,z,a,c) in enumerate(legacy.verify(L,d,'test')):
            ep=OUT/'test'/f'slot{j%16}'/str(j//16)
            h,_=tracks(c);p.layout(m,h)
            assert [float(m.geom(n).size[0]) for n in p.NAMES[:3]]==c['radii']
            frames+=sensor.validate(ep,r,a,geo,c,tracks,p,guard)
            assert r['stopped_hit']==bool(a[-1,3] and math.dist(a[-1,:2],a[-501,:2])<.025)
            decisions+=len(z['states'])
            prefix=(a[:4000],z['states'][:41],z['actions'][:41])
            if c['variant']!='D':anchor=prefix;anchor_id=c['family']
            else:
                assert anchor_id==c['family']
                for v,w0 in zip(prefix,anchor,strict=True):np.testing.assert_array_equal(v,w0)
            rec={k:r[k] for k in ('key','arm','outcome','steps','stopped_hit','min_gap','stopped_s','contacts')}
            rec['clear']=r['outcome']=='arrival' and r['min_gap']>=.05
            index[r['arm']][r['key']]=rec
        assert all(set(rows)=={k for k in d['cards'] if k.startswith('H')} for rows in index.values())
        groups={arm:metrics(list(rows.values())) for arm,rows in index.items()}
        variants={arm:{v:metrics([row for key,row in rows.items() if key.endswith(v)]) for v in 'BCD'}
                  for arm,rows in index.items()}
        train_steps=sum(r['steps'] for r in end('train'))
        total=train_steps+sum(g['physics'] for g in groups.values())
        assert total<=d['maximum']
        for i,cpu in enumerate(smt.CPUS):
            for phase in ('train','test'):assert read(OUT/phase/f'slot{i}'/'START.json')['cpu']==cpu
        return dict(state='AUDIT_PASS',physics=total,decisions=decisions,geometry_rechecked=frames,
            groups=groups,variants=variants,items=index,comparisons={a:compare(index,a) for a in ARMS[:-1]},
            train_steps=train_steps,analytical_fits=2,neural_updates=0,missing=0,control=locked['gain'],test_sha=fixed.sha(OUT/'test/RESULT.json'))

def run(role):
    cal.resource()
    if role in ('dry','prepare'):return register(role=='dry')
    d=read(AUTH);leases.verify_inputs(d);guard()
    assert d['cards']==cards() and d['arms']==ARMS
    if role!='zero':end(ORDER[ORDER.index(role)-1])
    if role=='close':
        a=end('audit')
        assert a['state']=='AUDIT_PASS' and fixed.sha(OUT/'test/RESULT.json')==a['test_sha']
        files=[HERE,PROTO,CHAIN,AUTH,SOURCES,ref.FIT,*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['max_bytes']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(files),a['groups']);return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return prev.native(work,d,role)
        if role=='audit':return audit(work,d)
        if role=='fit':return fit(work,d)
        assert role in ('train','test')
        if role=='test':
            assert end('fit')['train_sha']==fixed.sha(OUT/'train/RESULT.json')
            write(work/'FIT_SEAL.json',dict(sha=fixed.sha(OUT/'fit/RESULT.json')))
        slots=smt.supervise(work,d,role,HERE)
        return [slots[j%16][str(j//16)] for j in range(len(jobs(d,role)))]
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

