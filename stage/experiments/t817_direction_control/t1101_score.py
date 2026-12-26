"""Score locked short predictions and fixed interventions without choosing any control."""
import numpy as np,sys,json,gzip,itertools,collections,time,traceback
from pathlib import Path
import t1091_r1_exporter as x
from t1099_value_r2 import predict,O as Q
from t1098_data import pins,XY,A
from t1098_fit import Device
S=x.RUNS/'t1100_timing'
O=x.RUNS/'t1101_contrast'
def readout(history):
    # A fixed-radius circle has two chord solutions. Choose the center beyond the near surface.
    h=np.asarray(history)
    tracks=[[],[]]
    for j,r in enumerate(h):
        rng=r[:48]*6
        hits=(rng<1.5)&(rng>0)
        for sign in [-1,1]:
            ids=np.flatnonzero(hits & (sign*A>0))
            if len(ids)<2:continue
            i,k=ids[0],ids[-1]
            p,q=rng[i]*XY[i],rng[k]*XY[k]
            v=q-p
            length=np.linalg.norm(v)
            if not 1e-6<length<=.44001:continue
            mid=(q+p)/2
            n=np.array([-v[1],v[0]])/length
            center=mid+np.sign(mid@n)*n*math.sqrt(max(0.,.22**2-(length/2)**2))
            cx,cy=center+[.48,0.]
            role=int(cx<.15)
            tracks[role].append([.2*(j+1-len(h)),cx,abs(cy),sign])
    pars=[]
    for vals in tracks:
        if len(vals)<2:pars.append([0.,.8,0.,.21,0.,0.]);continue
        t,px,py,side=np.array(vals).T
        tv=t-t.mean()
        dx,dy=(tv@px)/(tv@tv),(tv@py)/(tv@tv)
        pars.append([px.mean()-dx*t.mean(),py.mean()-dy*t.mean(),dx,-dy,side[-1],len(t)/len(h)])
    p=np.array(pars)
    future=p[:,1]-.6*p[:,3]-.525
    terminal=p[:,1]-.8*p[:,3]-.525
    r=h[-1]
    # All times relative to the current scan. No privileged person IDs, velocities or pose.
    state=np.r_[future,terminal,p.ravel(),r[48],r[49],r[53:56],r[112:119]]
    assert np.isfinite(state).all() and state.shape==(28,)
    return state.tolist()
import math
def outcome(t):
    if t[-1]['status']!='collision':return t[-1]['status']
    return {('real_circle_obs_0',):'front',('real_circle_obs_1',):'rear'}[tuple(t[-1]['contact'])]
def diff(a,b):return a-b
def sign(u):return int(u>1.e-10)-int(u< -1.e-10)
def measure(a,b):
    z=collections.Counter()
    for r,s in zip(a,b):
        u,v=r['outcome'],s['outcome']
        z['n']+=1
        z['gain']+=int(u=='rear' and v=='timeout')
        z['new']+=int(u=='timeout' and v in ('rear','front'))
        z['new_rear']+=int(u=='timeout' and v=='rear')
        z['new_front']+=int(u=='timeout' and v=='front')
        z['transfer']+=int(u=='rear' and v=='front')
        z['still_rear']+=int(u==v=='rear')
        z['gain50']+=int(u=='rear' and s['safe'])
        z['plus50']+=int(not r['safe'] and s['safe'])
        z['minus50']+=int(r['safe'] and not s['safe'])
        z['past900']+=int(v in ('rear','front') and s['steps']>900)
        z['clear']+=int(s['clear'])
        z['safe']+=int(s['safe'])
        z[v]+=1
    return dict(z)
def cross(rs,names,branches,field,models):
    endpoint='short_end' if field=='short' else 'outcome'
    z=collections.Counter()
    details=[]
    fs=sorted(set(n.split('-V')[0] for n in names))
    for f in fs:
        for i,j in itertools.combinations(branches,2):
            a,b=[[rs[f+f'-V{v}-B{k}'] for k in [i,j]] for v in range(2)]
            assert all(q['action']==w['action'] for q,w in zip(a,b))
            delta=[u[field]-v[field] for u,v in [a,b]]
            prod=sign(delta[0])*sign(delta[1])
            key={1:'same',0:'tie',-1:'flip'}[prod]
            z[key]+=1
            if key=='flip':
                z['flip_end_change']+=int(any(l[endpoint]!=r[endpoint] for l,r in (a,b)))
            for m in models:
                pq=[u['pred'][m]-v['pred'][m] for u,v in (a,b)]
                z[key+'_'+m]+=int(all(sign(i)*sign(j)==1 for i,j in zip(delta,pq)))
                z['pred_ties_'+m]+=sum(sign(y)==0 for y in pq)
            if key=='flip':details.append(dict(family=f,arms=[i,j],delta=delta,terminal=[[q[endpoint] for q in t] for t in (a,b)]))
    return dict(counts=dict(z),flips=details)
def score(g):
    assert x.read(S/'cold/RESULT.json')['status']=='PASS'
    reg=x.read(S/'REGISTRATION.json')
    for p,h in x.read(Q/'FROZEN.json')['models'].items():assert x.sha(x.ROOT/p)==h
    model=x.read(Q/'model4.json')
    files=[Path(__file__).resolve(),x.DOC/'T1101_CONTRAST_PROTOCOL.md',x.HERE/'t1101_gpu.py',x.HERE/'t1101_independent.py',x.HERE/'t1098_independent.py',x.HERE/'t1099_value_r2.py',x.HERE/'t1098_data.py',x.HERE/'t1098_fit.py',x.HERE/'t1098_score.py',
           S/'REGISTRATION.json',S/'cold/RESULT.json',S/'cold/AUTH.json',Q/'FROZEN.json',Q/'model4.json',x.DOC/'T1100_TIMING_PROTOCOL.md']
    O.mkdir()
    x.write(O/'REGISTRATION.json',dict(inputs=pins(files),actor_updates=0,**x.identity()))
    cases={}; predrows=[]
    for ep in sorted((S/'physical').glob('slot*/T1100*-B*')):
        g.check()
        name,arm=ep.name.rsplit('-B',1)
        b=int(arm)
        card=reg['cards'][name]
        with gzip.open(ep/'ticks.jsonl.gz','rt') as fp:t=list(map(json.loads,fp))
        ds=list(map(json.loads,(ep/'decisions.jsonl').read_text().splitlines()))
        gaps=np.asarray([z['gap'] for z in t])*1000
        end=outcome(t)
        assert end in ('timeout','front','rear') and (end!='timeout' or len(t)==1800)
        take=400 if b in (0,1,2,3,4,9,10,11) else 500
        hist=ds[:take//100+1]
        a=hist[-1]['command']['a']
        # Require both pedestrians to have passed the far side of the 305-mm half width.
        clear=True
        for j in range(2):
            y=card['origin'][j][1]+len(t)*.002*card['velocity'][j][1]-t[-1]['qpos'][1]
            clear=clear and y*math.copysign(1,card['velocity'][j][1])>.305 and gaps[-1,j]>gaps[-51,j] and gaps[-1,j]>.0
        total=np.array([q['terms'] for q in t[400:]]).sum(0)
        short=t[take:take+400]
        shortg=sum(q['reward'] for q in short)
        case=dict(name=name,b=b,action=a,group=card['group'],outcome=end,steps=len(t),min_mm=gaps.min(0).tolist(),
           at_min=(1+gaps.argmin(0)).tolist(),end_mm=gaps[-1].tolist(),safe=bool(end=='timeout' and gaps.min()>=50),
           clear=bool(end=='timeout' and clear),full_return=float(total.sum()),components=total.tolist(),short=shortg,
           short_end=outcome(short),start=take,rear_rays=[r['frame']['role_ids'].count(1) for r in hist])
        cases[ep.name]=case
        if 1<=b<=8:
            f=readout([z['frame']['packet'] for z in hist])
            case['feature']=f
            predrows.append(dict(feature=f,action_normalized=a,episode_id=ep.name,sums=[],label=dict(rtg=shortg,end=outcome(short))))
    assert len(cases)==720 and len(predrows)==384
    for row in predict(model,predrows):cases[row['id']]['pred']=row['pred']
    names=sorted(reg['cards'])
    arms=[[cases[f'{n}-B{b}'] for n in names] for b in range(15)]
    x.write(O/'CASES.json',cases)
    z=dict(by_arm=[measure(arms[0],arm) for arm in arms],timing={},duration={},cross={},groups={},rmse={})
    for a,b in [(1,5),(2,6),(3,7),(4,8),(9,12),(10,13),(11,14)]:
        z['timing'][f'B{a}-vs-B{b}']=measure(arms[b],arms[a])
    for a,b in [(9,2),(10,3),(11,4),(12,6),(13,7),(14,8)]:
        z['duration'][f'B{a}-vs-B{b}']=measure(arms[b],arms[a])
    for grp in ['rear','buffer','conflict']:
        ids=[i for i,r in enumerate(arms[0]) if r['group']==grp]
        z['groups'][grp]=[measure([arms[0][i] for i in ids],[arm[i] for i in ids]) for arm in arms]
    for start in (1,5):
        bs=range(start,start+4)
        for horizon in ('short','full_return'):
            z['cross'][f'{start}_{horizon}']=cross(cases,names,bs,horizon,['additive','direct','split'] if horizon=='short' else [])
        for modelname in ('state','additive','direct','split'):
            residual=[r['short']-r['pred'][modelname] for j in bs for r in arms[j]]
            z['rmse'][f'{start}_{modelname}']=float(np.mean(np.square(residual))**.5)
    assert pins(files)==x.read(O/'REGISTRATION.json')['inputs']
    x.write(O/'RESULT.json',dict(**z,resources=g.stats(),**x.identity(),actor_updates=0))
if __name__=='__main__':
    with x.locked():
        try:score(x.Guard())
        except Exception:
            if O.exists():x.write(O/f'FAIL_{time.time_ns()}.json',dict(error=traceback.format_exc()))
            raise
