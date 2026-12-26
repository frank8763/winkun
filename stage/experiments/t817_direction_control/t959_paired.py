"""Prospective 16-origin, four-arm comparison. No fitting from the evaluation panel."""
import math, random, statistics, time, fcntl, sys
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t952_trial as ref
from t952_trial import (base,cal,end,fixed,guard,l,leases,legacy,old,oldrun,p,pilot,
                        prev,read,sensor,smt,t,tracks,w,write,policy)
HERE=Path(__file__).resolve()
CHAIN=HERE.with_name('t959_chain.sh')
PROTO=base.DOC/'T959_PAIRED_PROTOCOL.md'
AUTH=base.DOC/'T959_PAIRED_AUTHORIZATION.json'
OUT=fixed.RUNS/'t959_paired'
FIT=ref.OUT/'fit_recovered/RESULT.json'
TRAIN=ref.OUT/'train/RESULT.json'
ARMS=['T950','pulse','reward','T952']
ORDER=['zero','verify','test','audit','close']
for mod in (pilot,w,legacy,oldrun):
    mod.OUT=OUT
    mod.AUTH=AUTH

def cards():
    rng=random.Random(2026121501)
    u=rng.uniform
    new={}
    for i in range(16):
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
        ratio=1.42 if (i//4)%2==0 else .60
        radius=u(.228,.243)
        goal=[x+u(2.84,3.),y]
        for mode in 'BCD':
            after={'B':[drift,v],'C':[drift,v*ratio],'D':[-.038,-side*.142]}[mode]
            paths=[[[tf+8.,vf,-side*yf/tf]],[[8.,drift,v],[21.,*after]],[[15.,.047,-side*.104]]]
            new[f'{i:02d}{mode}']=dict(pose=[x,y,0.],goal=goal,org=org,paths=paths,
                radii=[radius,radius,.218],limit=p.CAP,family=i,variant=mode,shadow=shadow)
    return new

def derive(cold=False):
    raw=read(TRAIN); fit=read(FIT)
    starts=[];lengths=[];values=[]
    assert len(raw)==len(fit['rows'])==48 and p.CAP==22000
    for j,(a,r) in enumerate(zip(raw,fit['rows'],strict=True)):
        assert a['key']==r['key']=='F%02d'%(j%16) and a['arm']==r['arm']==list(ref.PROBES)[j//16]
        reward=(a['outcome']=='arrival')-.1*a['steps']/p.CAP-.02*a['stopped_s']
        cost=1.5*(a['outcome'] in ('collision','boundary'))+a['stopped_hit']+max(0.,.08-max(0.,a['min_gap']))/.08
        assert (reward,cost)==(r['reward'],r['cost'])
        values.append([reward,reward-cost])
        if a['arm']=='advance':
            f=ref.OUT/'train'/f'slot{j%16}'/'1/trace.npz'
            assert fixed.sha(f)==a['hashes']['trace.npz']
            mem=policy.tr.Memory(); active=[]
            with np.load(f,allow_pickle=False) as z:
                for k,x in enumerate(z['states']):
                    mem.read(x)
                    if policy.pair(mem,x)[0]>0:active.append(k)
            assert len(active)==r['commitment'] and active
            starts.append(active[0]);lengths.append(len(active))
    lo,width=[math.floor(statistics.median(v)+.5) for v in [starts,lengths]]
    assert 0<lo<lo+width
    gains=[]
    for v in np.array(values).T.reshape(2,3,16):
        prior=[.15,.425,.425]
        if cold:
            m=[a*math.exp(math.fsum(row)/(16*.35)) for a,row in zip(prior,v)]
            gain=[(m[1]+m[2])/sum(m),.29*m[2]/(m[1]+m[2])]
        else:
            masses=np.array(prior)*np.exp((v-v[:1]).mean(axis=1)/.35)
            masses/=masses.sum()
            gain=[float(masses[1:].sum()),float(.29*masses[2]/masses[1:].sum())]
        gains.append(gain)
    np.testing.assert_allclose(gains[1],fit['gain'],atol=1.e-13,rtol=0.)
    assert gains[0]!=gains[1]
    return dict(pulse=[lo,lo+width],reward=gains[0],T952=fit['gain'])

def jobs(d,role):
    assert role=='test'
    return [(key,arm,dict(theta=d['theta'],offset=None,gain=d['control'].get(arm) if arm!='pulse' else None,
                          pulse=d['control']['pulse'] if arm=='pulse' else None))
            for arm in ARMS for key in sorted(d['cards'])]

class Actor(ref.Actor):
    def __init__(self,L,arm,model,card,cfg):
        super().__init__(L,{'pulse':'T950','reward':'T952'}.get(arm,arm),model,card,cfg)
        if arm=='pulse':
            previous=self.q.location
            lo,hi=cfg['pulse']
            def act(h,n):
                mu=previous(h,n)
                if lo<=self.q.track.memory.k<hi:
                    mu=mu.clone()
                    mu[0,0]=1.
                return mu
            self.q.location=act

legacy.Actor=w.Actor=oldrun.Actor=Actor
legacy.jobs=jobs

def register(dry=False):
    assert not OUT.exists() and not AUTH.exists()
    saved=read(ref.AUTH);leases.verify_inputs(saved)
    t.check_receipt(ref.OUT/'LOCAL_READBACK.json')
    for f in ref.OUT.rglob('START.json'):
        j=read(f);assert fixed.base.service.startticks(j['pid'])!=j['ticks']
    assert read(ref.OUT/'audit/RESULT.json')['state']=='AUDIT_PASS'
    fresh=cards()
    assert len(fresh)==48 and len({tuple(c['pose']) for c in fresh.values()})==16
    for c in fresh.values():tracks(c)
    extra=[base.DOC/('T'+n+'_AUTHORIZATION.json') for n in
           ['916_YIELD','917_RISK','920_PAIR','921_DELAY','923_WINDOW','924_JOINT','927_TRIO',
            '928_TRIAL','931_REFRESH','934_TRIAL','938_SPEEDCHECK','939_ESCAPE','942_DUAL',
            '945_CLEAR','948_LEAD','949_TRANSFER','951_CROSS','952_TRIAL','955_TRIAL','956_JOINT',
            '957_RETURN','958_SPEED']]
    d=l.y.provenance(fresh,extra)
    d['inputs'].update(saved['inputs'])
    for f in [HERE,PROTO,CHAIN,ref.AUTH,ref.HERE,ref.OUT/'LOCAL_READBACK.json',TRAIN,FIT,
              *[ref.OUT/'train'/f'slot{i}'/'1/trace.npz' for i in range(16)]]:
        d['inputs'][base.pin(f)]=fixed.sha(f)
    d.update(roles=ORDER,arms=ARMS,theta=saved['theta'],maximum=192*p.CAP,actor_updates=0,
             control=derive(),max_bytes=3*2**30,resource=cal.resource(),cpus=smt.topology())
    assert len(jobs(d,'test'))==192
    leases.verify_inputs(d);guard()
    print('READY',d['control'],d['min_gap'],d['resource'],flush=True)
    if not dry:
        assert set(range(8,16))==leases.resource_sample()[0]
        write(AUTH,d);OUT.mkdir()
        print('REGISTERED',len(d['inputs']),fixed.sha(AUTH),flush=True)

def metrics(rows):
    return dict(n=len(rows),physics=sum(r['steps'] for r in rows),
        **{k:sum(r['outcome']==k for r in rows) for k in ['arrival','collision','boundary','timeout']},
        clear=sum(r['clear'] for r in rows),stopped=sum(r['stopped_hit'] for r in rows),
        min_cm=100*min(r['min_gap'] for r in rows),median_cm=100*statistics.median(r['min_gap'] for r in rows))

def compare(index,arm):
    keys=sorted(index[arm])
    pairs=[]
    for key in keys:
        a,b=index[arm][key],index['T952'][key]
        both=a['outcome']==b['outcome']=='arrival'
        pairs.append(dict(key=key,delta=int(b['clear'])-int(a['clear']),lost=a['outcome']=='arrival' and not both,
                    gained=b['outcome']=='arrival' and not both,cm=100*(b['min_gap']-a['min_gap']),
                    seconds=.002*(b['steps']-a['steps']) if both else None))
    roots=[sum(r['delta'] for r in pairs if r['key'][:2]==f'{i:02d}') for i in range(16)]
    rng=np.random.default_rng(959)
    sample=np.array(roots)[rng.integers(0,16,(10000,16))].sum(axis=1)/48
    a,b=[metrics(list(index[n].values())) for n in (arm,'T952')]
    lost=[v['key'] for v in pairs if v['lost']]
    passed=not lost and sum(roots)>0 and all(b[k]<=a[k] for k in ['collision','stopped','timeout','boundary'])
    return dict(pairs=pairs,root_delta=roots,interval=np.quantile(sample,[.025,.975]).tolist(),
                lost=lost,gained=[v['key'] for v in pairs if v['gained']],gate=passed)

def audit(work,d):
    ctrl=derive(True)
    assert ctrl['pulse']==d['control']['pulse'] and ctrl['T952']==d['control']['T952']
    np.testing.assert_allclose(ctrl['reward'],d['control']['reward'],rtol=0,atol=1.e-13)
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
        frames=decisions=0;index={arm:{} for arm in ARMS}
        for j,(r,actor,z,a,c) in enumerate(legacy.verify(L,d,'test')):
            ep=OUT/'test'/f'slot{j%16}'/str(j//16)
            h,_=tracks(c);p.layout(m,h)
            assert [float(m.geom(n).size[0]) for n in p.NAMES[:3]]==c['radii']
            frames+=sensor.validate(ep,r,a,geo,c,tracks,p,guard)
            assert r['stopped_hit']==bool(a[-1,3] and math.dist(a[-1,:2],a[-501,:2])<.025)
            decisions+=len(z['states'])
            prefix=(a[:4000],z['states'][:41],z['actions'][:41])
            if c['variant']=='B':anchor=prefix
            else:
                for v,w0 in zip(prefix,anchor,strict=True):np.testing.assert_array_equal(v,w0)
            rec={k:r[k] for k in ('key','arm','outcome','steps','stopped_hit','min_gap','stopped_s','contacts')}
            rec['clear']=r['outcome']=='arrival' and r['min_gap']>=.05
            index[r['arm']][r['key']]=rec
        assert all(set(rows)==set(d['cards']) for rows in index.values())
        groups={arm:metrics(list(rows.values())) for arm,rows in index.items()}
        variants={arm:{v:metrics([row for key,row in rows.items() if key.endswith(v)]) for v in 'BCD'}
                  for arm,rows in index.items()}
        total=sum(g['physics'] for g in groups.values())
        assert total<=d['maximum']
        for i,cpu in enumerate(smt.CPUS):
            assert read(OUT/'test'/f'slot{i}'/'START.json')['cpu']==cpu
        return dict(state='AUDIT_PASS',physics=total,decisions=decisions,geometry_rechecked=frames,
            groups=groups,variants=variants,items=index,comparisons={a:compare(index,a) for a in ARMS[:-1]},
            actor_updates=0,missing=0,control=d['control'],test_sha=fixed.sha(OUT/'test/RESULT.json'))

def run(role):
    cal.resource()
    if role in ('dry','prepare'):return register(role=='dry')
    d=read(AUTH);leases.verify_inputs(d);guard()
    assert d['cards']==cards() and d['arms']==ARMS
    if role!='zero':end(ORDER[ORDER.index(role)-1])
    if role=='close':
        a=end('audit')
        assert a['state']=='AUDIT_PASS' and fixed.sha(OUT/'test/RESULT.json')==a['test_sha']
        files=[HERE,PROTO,CHAIN,AUTH,FIT,TRAIN,*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['max_bytes']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(files),a['groups']);return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return prev.native(work,d,role)
        if role=='audit':return audit(work,d)
        assert role=='test'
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
