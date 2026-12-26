"""T1241. Frozen pressure test on the common, ordered TRAIN branching ledger."""
from t1178_control import *
from t1165_compare import match
import math, itertools, collections
import numpy as np
M=R/'t1240_motion_response'
O=R/'t1237_risk_direction'
G=R/'t1236_handoff_feasibility'
H=R/'t1238_risk_factors'
P=D/'T1241_SEPARATE_CONSTRAINT.md'
PRIOR='b6fb1c8a091eef1dfd8e264958b9d46773f0477bb9f2d2df0fb1f485d0a41735'
Q=1.9238976427636034
SCALE=7.292501866549102
def freeze():
    assert sha(P)=='213168a2ebb389d670851b883af49f045b8af80bb392be5383c6db576ac8c2c2'
    ack=M/'RECEIPT.sha256'
    pins={rel(ack):'5e94719ac542def803372d818f380f2f8944fae3fda31e270717c7f7d1a6f0d9'}
    for f in (ack,M/'SHA256.txt'):
        verify(pins)
        for s in f.read_text().splitlines():
            assert pins.setdefault(s[66:],s[:64])==s[:64]
    verify(pins)
    reg=load(M/'REGISTRATION.json');ids=set(map(tuple,reg['retired']))
    for p in (M/'REGISTRATION.json',M/'CLOSEOUT.json',M/'LOCAL_READBACK.json',*M.glob('*_IDENTITY.json')):
        w=load(p);ids.add((w['pid'],w['ticks']))
    for f in (M/'FORECAST.json',M/'MAIN_FORECAST.json'):
        for w in load(f)['workers']:ids.add((w['pid'],w['ticks']))
    for d in (M,O):
        assert rel(d/'SEAL.json') in pins
        verify(load(d/'SEAL.json')['files'])
    for p in (O/'MAIN_FORECAST.json',G/'COLD_SUPPORT.json',G/'MAIN_SUPPORT.json',E/'t1165_compare.py',
              *[d/(n+'.json') for d in (M,G,H) for n in ('MAIN','INDEPENDENT')]):
        assert rel(p) in pins
    src=reg['source']
    assert len(src['tasks'])==672 and len(src['pairs'])==448
    return pins,ids,src
def comp(a,b):
    st=dict(exact=0,numeric=0,max_error=0.)
    match(a,b,st);return st
def sg(x):
    return int(x>1e-10)-int(x< -1e-10)
def scalar(z):
    # mu[2], sd[2], p, action[2] per arm
    a,b=z
    def penalty(u,r):
        lo=min(x-Q*y for x,y in zip(u[:2],r[2:4]))
        return 10.*(max(0.,1.-lo/50.)**2)
    def deficit(u):return max(0.,50.-u[0],50.-u[1])
    aa,ab,ba,bb=[penalty(u,r) for u,r in itertools.product(z,repeat=2)]
    mu=math.fsum([aa,-ba,ab,-bb])/2
    sigma=math.fsum([aa,-ab,ba,-bb])/2
    cnt=deficit(a)-deficit(b)
    box=[]
    for corner in itertools.product((-1.,1.),repeat=4):
        adj=[[u[j]+corner[i*2+j]*Q*u[j+2] for j in range(2)] for i,u in enumerate(z)]
        box.append(deficit(adj[0])-deficit(adj[1]))
    radius=0.
    if sg(cnt):
        bad,good=(a,b) if cnt>0 else (b,a)
        exit_bad=deficit(bad)
        enter_good=min(good[:2])-50.
        radius=exit_bad if enter_good>=exit_bad else (exit_bad+enter_good)*.5
    return [cnt,radius,min(box),max(box),aa,ab,ba,bb,mu,sigma,5.*(a[4]-b[4]),
            -.1*math.dist(a[5:],b[5:])**2]
def tensor(values,device):
    import torch as t
    x=t.tensor(values,dtype=t.float64,device=device)
    m=x[:,:,:2];w=x[:,:,2:4]*Q
    def deficit(y):return t.relu(50.-y.amin(-1))
    def diff(p):return p[:,0]-p[:,1]
    c=diff(deficit(m))
    lower,upper=deficit(m+w),deficit(m-w)
    u,v=m.amin(-1).sort(dim=1).values.unbind(1)
    radius=t.where(c.abs()>1e-10,t.minimum(50.-u,(v-u)*.5),t.zeros_like(c))
    mat=deficit(m[:,:,None,:]-w[:,None,:,:]).square()/250.
    mu=diff(mat.mean(2));sc=diff(mat.mean(1))
    anc=-diff(x[:,:,5:]).square().sum(1)/10.
    return t.stack([c,radius,lower[:,0]-upper[:,1],upper[:,0]-lower[:,1],
        *mat.reshape(-1,4).unbind(1),mu,sc,diff(x[:,:,4])*5.,anc],dim=1).cpu().tolist()
def fixture():
    samples=[([50,60],[51,50],0.,0.),([49,80],[70,70],1.,1.),([41,40],[35,90],-5.,2.5),
             ([12,11],[11,12],0.,0.),([0,50],[50,0.5],.5,.25),([55,45],[50,60],5.,2.5)]
    inputs=[[[*map(float,u),.1+i,1.2,.5*i,-.5*i,.26] for i,u in enumerate([a,b])] for a,b,_,_ in samples]
    cold=[scalar(z) for z in inputs]
    for row,(_,_,d,r) in zip(cold,samples):
        assert (row[0],row[1])==(d,r) and row[2]<=d<=row[3]
        assert abs(sum(row[8:10])-row[4]+row[7])<1e-9
    return comp(cold,tensor(inputs,'cpu'))
def predict(src,cold):
    pred=load(M/('FORECAST.json' if cold else 'MAIN_FORECAST.json'))['predictions']
    old=load(O/'MAIN_FORECAST.json')['forecasts']
    assert pred.keys()==old.keys()==src['tasks'].keys()
    arms={};groups={};usable={}
    for n,x in pred.items():
        ids,a,z=old[n]
        assert ids==x['ids'] and a==x['action'] and (x['readout'] is None)==(z is None)
        groups[n]=ids[0]
        if z is None:
            arms[n]=None;continue
        m=x['readout']['minimum'];sd=z[1]
        assert len(m)==len(sd)==len(a)==2 and min(sd)>=0 and 0<=z[2]<=1
        v=[float(q) for q in (*m,*sd,z[2],*a)]
        assert all(map(math.isfinite,v))
        arms[n]=dict(x=v,lo=[float(i-Q*j) for i,j in zip(m,sd)],d=[max(0.,50.-i) for i in m])
    assert len(set(groups.values()))==224
    forecasts={}
    for key,(l,r) in src['pairs'].items():
        assert groups[l]==groups[r]
        forecasts[key]=None
        if arms[l] and arms[r]:usable[key]=[arms[l]['x'],arms[r]['x']]
    assert len(usable)==406 and sum(x is not None for x in arms.values())==610
    if cold:
        vals=[scalar(z) for z in usable.values()]
    else:
        vals=tensor(list(usable.values()),'cuda')
    fields='C radius minC maxC Paa Pab Pba Pbb mu sigma contact anchor'.split()
    for key,row in zip(usable,vals):
        y=forecasts[key]=dict(zip(fields,row,strict=True))
        assert y['minC']<=y['C']+1e-9 and y['C']<=y['maxC']+1e-9
        assert abs(y['mu']+y['sigma']-y['Paa']+y['Pbb'])<=1e-9
    return dict(arms=arms,pairs=forecasts)
def score(src,fc,cold):
    file='INDEPENDENT.json' if cold else 'MAIN.json'
    truth=load(G/file)['findings'];prior=load(M/file)['data']['pairs']
    short=load(H/file)['data']['cases']
    support=load(G/('COLD_SUPPORT.json' if cold else 'MAIN_SUPPORT.json'))['edges']
    result={}
    for key,(a,b) in src['pairs'].items():
        old=prior[key];ref=truth['table'][key]
        k=src['tasks'][a][0];base=k*100
        assert k==src['tasks'][b][0] and support[key]['all'][2]
        pair=[truth['arms'][src['tasks'][x][1]] for x in (a,b)]
        w=fc['pairs'][key];valid=w is not None
        if cold:
            ds=int(ref['safe1'])-int(ref['safe0'])
            dc=int(ref['from_end'] in ('front','rear'))-int(ref['to_end'] in ('front','rear'))
            assert not (ds and dc)
            kind={1:'gain',-1:'loss'}.get(ds,'collision' if dc else 'neither')
            s=ds or dc;full=ref['full'];g=ref['delta']/SCALE
        else:
            safes=[arm['safe'] for arm in pair]
            contact=[arm['end'] in ('front','rear') for arm in pair]
            if safes[0]!=safes[1]:
                kind,s=('loss',-1) if safes[0] else ('gain',1)
            elif contact[0]!=contact[1]:
                kind,s='collision',1 if contact[0] else -1
            else:kind,s='neither',0
            full=min(v['steps'] for v in pair)>=base+300
            g=float(np.diff([z['G'][str(k)] for z in pair])[0]/SCALE)
        same=support[key]['same'][4]
        assert [kind,s,full,valid,same]==[old['kind'],old['s'],old['full'],old['valid'],old['support']]
        r=result[key]=dict(valid=valid,kind=kind,s=s,full=full,supported=same,G=g,k=k,group=ref['group'])
        if s:
            bad=pair[0 if s>0 else 1]
            step=bad['steps'] if kind=='collision' else min((j for j in bad['first'] if j is not None),default=None)
            assert step is not None
            r['time']=step-base
            r['window']='before' if step<=base else ('inside' if step<=base+300 else 'after')
        if full:
            mm=[min(short[x]['mm']) for x in (a,b)]
            r.update(near=mm,near_C=max(0.,50.-mm[0])-max(0.,50.-mm[1]))
        if not valid:continue
        arms=[fc['arms'][x] for x in [a,b]]
        if cold:
            u=math.fsum([g,w['anchor'],w['contact'],w['mu'],w['sigma']])
            lo=[min(z['lo']) for z in arms]
            d=[[float(q) for q in arm['d']] for arm in arms]
            cross=int(max(d[1])==0)-int(max(d[0])==0)
            opposing=(d[0][0]-d[1][0])*(d[0][1]-d[1][1])<0
        else:
            u=float(g+w['anchor']+w['contact']+w['Paa']-w['Pbb'])
            arr=np.array([z['x'] for z in arms])
            lo=np.min(arr[:,:2]-Q*arr[:,2:4],axis=1).tolist()
            dd=np.maximum(0.,50-arr[:,:2]);d=dd.tolist()
            cross=int(np.diff((arr[:,:2].min(1)>=50.).astype(int))[0])
            opposing=bool(np.prod(np.diff(dd,axis=0))<0.)
        assert abs(u-old['new'])<=1e-9 and sg(u)==sg(old['new']),key
        terms=dict(G=g,anchor=w['anchor'],contact=w['contact'],mu=w['mu'],sigma=w['sigma'])
        r.update(terms=terms,U=u,without={t:sg(u-v) for t,v in terms.items()},lower=lo,
           point=[min(z['x'][:2]) for z in arms],deficit=d,active=[sg(z[0]-z[1]) for z in d],
           point_cross=cross,lower_cross=int(lo[1]>=50)-int(lo[0]>=50),opposing=opposing,
           C=w['C'],radius=w['radius'],box=[w['minC'],w['maxC']],
           stable=(1 if w['minC']>1e-10 else -1 if w['maxC']< -1e-10 else 0))
        if s:
            r.update(kept=sg(u)==s,correct=sg(w['C'])==s)
    return result
def group(z):
    both={n:r for n,r in z.items() if r['valid']}
    ids=lambda f:{n for n,r in both.items() if f(r)}
    prev=ids(lambda r:r['kept']);now=ids(lambda r:r['correct'])
    a=dict(total=len(z),n=len(both),prior=len(prev),point=len(now),preserved=len(now&prev),
           fixed=sorted(now-prev),lost=sorted(prev-now),wrong=sorted(ids(lambda r:sg(r['C'])==-r['s'])),
           ties=sorted(ids(lambda r:sg(r['C'])==0)),missing=sorted(z.keys()-both.keys()),
           support=len(ids(lambda r:r['supported'])),stable=len(ids(lambda r:r['stable']==r['s'])),
           stable_wrong=len(ids(lambda r:r['stable']==-r['s'])),
           opposing=len(ids(lambda r:r['opposing'])),cross=len(ids(lambda r:r['point_cross']==r['s'])),
           lower_cross=len(ids(lambda r:r['lower_cross']==r['s'])),
           both_lower_clear=len(ids(lambda r:min(r['lower'])>=50.)),
           without={t:len(ids(lambda r:r['without'][t]==r['s'])) for t in ('G','mu','sigma','contact','anchor')},
           complete=sum(r['full'] for r in both.values()),actual_near_correct=len(ids(lambda r:r['full'] and sg(r['near_C'])==r['s'])),
           times={t:[len(ids(lambda r:r['window']==t)),len(now&ids(lambda r:r['window']==t))] for t in ('before','inside','after')})
    assert len(now)+len(a['wrong'])+len(a['ties'])==len(both)
    return a
def reduce(rows,shadow,arms):
    tab={}
    for name in ('gain','loss','collision','collision_full','ordered'):
        sub={n:r for n,r in rows.items() if r['kind']==name or
            (name=='collision_full' and r['kind']=='collision' and r['full']) or (name=='ordered' and r['s'])}
        a=tab[name]=group(sub)
        test=[shadow[n] for n in sub if shadow[n]['valid']]
        signs=np.asarray([[sg(v['U'])*v['s'],sg(v['C'])*v['s'],v['stable']*v['s']] for v in test])
        assert (signs==1).sum(0).tolist()==[a['prior'],a['point'],a['stable']]
        assert int(((signs[:,0]==1)&(signs[:,1]!=1)).sum())==len(a['lost'])
    assert [[q['total'],q['n'],q['prior']] for q in tab.values()]==[[10,9,8],[5,4,0],[47,45,27],[18,16,tab['collision_full']['prior']],[62,58,35]]
    assert len(rows)==448 and sum(t['valid'] for t in rows.values())==406
    gate=tab['ordered']['preserved']==35 and tab['gain']['point']==9 and tab['loss']['point']==4
    unordered=[r for r in rows.values() if r['s']==0 and r['valid']]
    return dict(directions=tab,criterion_met=gate,unranked=386,unranked_available=len(unordered),
        unranked_changed=sum(sg(v['C'])!=sg(v['U']) for v in unordered),
        unranked_ties=sum(sg(v['C'])==0 for v in unordered),
        lower_clear=sum(bool(v) and min(v['lo'])>=50 for v in arms.values()),
        point_clear=sum(bool(v) and max(v['d'])==0 for v in arms.values()))
def work(role):
    out=start(role)
    try:
        src=load(out/'REGISTRATION.json')['source']
        if role=='FIXTURE':
            finish(out,role,'SIX_BOUNDARY_CHECKS',comparison=fixture())
        elif role in ('FORECAST','MAIN_FORECAST'):
            assert not (out/'INDEPENDENT_START.json').exists()
            x=predict(src,role=='FORECAST')
            finish(out,role,'FROZEN_INPUTS_ONLY',labels_read=False,forecast=x)
        elif role=='SEAL':
            files=[out/(r+'.json') for r in ('FORECAST','MAIN_FORECAST')]
            x,y=[load(f) for f in files]
            assert x['wall_ns']<load(out/'MAIN_FORECAST_START.json')['wall_ns']
            assert not (x['labels_read'] or y['labels_read'] or (out/'INDEPENDENT_START.json').exists())
            st=comp(x['forecast'],y['forecast'])
            finish(out,role,'LOCKED_BEFORE_SCORING',files={rel(f):sha(f) for f in files},comparison=st)
        elif role in ('INDEPENDENT','MAIN'):
            h=load(out/'SEAL.json');verify(h['files'])
            assert h['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            cold=role=='INDEPENDENT'
            z=load(out/('FORECAST.json' if cold else 'MAIN_FORECAST.json'))['forecast']
            finish(out,role,'PAIRED_TRAIN_ONLY',rows=score(src,z,cold),seal=sha(out/'SEAL.json'))
        else:
            assert role=='RESULT'
            a,b=[load(out/(r+'.json')) for r in ('INDEPENDENT','MAIN')]
            assert a['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            stat=comp(a['rows'],b['rows'])
            summary=reduce(b['rows'],a['rows'],load(out/'MAIN_FORECAST.json')['forecast']['arms'])
            finish(out,role,'OFFLINE_DIAGNOSTIC',comparison=stat,summary=summary,
                   audit=sha(out/'INDEPENDENT.json'),main=sha(out/'MAIN.json'),seal=sha(out/'SEAL.json'))
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1241','t1241_separate_constraint',P,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('FIXTURE','FORECAST','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=48,arms=672,histories=224,pairs=448,corners=16,synthetic_pairs=6,forward_calls=0,steps=0))
