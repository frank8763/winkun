"""Stationary-goal invariant. Independent complex arithmetic and direct clamped distances."""
from t1168_io import *
import math, cmath, gzip, struct
from collections import defaultdict
import numpy as np

def measure(a):
    people=[{},{}]
    rays=list(map(float,np.linspace(-.75*math.pi,.75*math.pi,48,dtype='f4')))
    for i,r in enumerate(a):
        for side in (-1,1):
            h=[cmath.rect(6*d,th) for d,th in zip(r[:48],rays) if 0<6*d<1.5 and side*th>0]
            if len(h)<2:continue
            u,w=h[0],h[-1]
            l=abs(u-w)
            if not 1e-6<l<=.44001:continue
            half=(u+w)/2
            normal=1j*(u-w)/l*math.sqrt(max(0.,.0484-l*l/4))
            p=max(half+normal,half-normal,key=abs)+.48
            bag=people[int(p.real<.15)]
            if i in bag:return []
            bag[i]=p-10*complex(*r[51:53])
    return infer(*people,10*complex(*a[-1][51:53]))

def infer(f,r,g):
    both=sorted(f.keys()&r.keys())
    if 5 not in f or len(f)<3 or len(both)<2:return []
    idx=sorted(f)
    a,b=[idx[0],idx[(len(idx)-1)//2]]
    z=f[5];u=(a-5)/5;v=(b-5)/5
    d1=(abs(f[a])**2-abs(z)**2)/u
    d2=(abs(f[b])**2-abs(z)**2)/v
    c=(d2-d1)/(v-u)
    dot=(d1-u*c)/2
    det=c*abs(z)**2-dot**2
    if det<=0 or not abs(z):return []
    choices=[complex(dot,i*math.sqrt(det))/z.conjugate() for i in (-1,1)]
    speed=max(choices,key=lambda p:-p.imag*(g+z).imag)
    def aligned(i):
        rot=(z+speed*((i-5)/5))/f[i]
        return r[i]*rot/abs(rot)
    first,last=both[0],both[-1]
    rear_v=5*(aligned(last)-aligned(first))/(last-first)
    rear=aligned(last)+g+rear_v*((5-last)/5)
    return [[p.real,p.imag,w.real,w.imag] for p,w in [(z+g,speed),(rear,rear_v)]]

def gap(z):
    a,b=abs(z.real),abs(z.imag)
    return min(abs(complex(a-min(max(a,l),u),max(0.,b-e))) for l,u,e in
               ((0.,.43,.27),(.18,.42,.305)))-.22

def outcome(ds):
    hit=[];mins=[]
    for row in zip(*ds):
        hit.append(next((i for i,d in enumerate(row,1) if d<=0),0))
        mins.append(min(row))
    when=min((j for j in hit if j),default=0)
    return [hit,mins,('front' if when==hit[0] else 'rear') if when else 'none',when]

def fixtures():
    for s in (-1,1):
        f={};r={};g=1.7+.04j*s
        for i in range(6):
            h=(i-5)*.2;rot=cmath.exp(.004j*h*s);car=.01*h+.002j*h*h
            goal=(g-car)*rot
            f[i]=(.5+1j*s*(.81-.22*h)-car)*rot-goal
            r[i]=(-.22-1j*s*(.675-.25*h)-car)*rot-goal
        m=infer(f,r,g)
        assert math.dist(m[1],[-.22,-.675*s,0.,.25*s])<1e-10
        assert not infer({},r,g) and not infer(f,{1:r[1]},g)
    for h in (299,300):
        v=outcome([[.2,gap(-.3+( .525+.0005*(h-j-.5))*1j)] for j in range(1,301)])
        assert v[2:]==['rear',h]
    assert outcome([[0.,1.]])[3]==1

def readcar(p):
    car=[]
    with gzip.open(p/'ticks.jsonl.gz') as fp:
        for j,line in enumerate(fp,1):
            if j<600 or j==900:continue
            q=json.loads(line)['qpos']
            w,x,y,z=q[3:7]
            car.append((complex(*q[:2]),cmath.rect(1.,math.atan2(2*(w*z+x*y),1-2*(y*y+z*z)))))
    return car[:j-600],j

def relcar(raw):
    p0,u0=raw[0]
    return [((p-p0)/u0,u/u0) for p,u in raw]

def distances(meas,poses):
    tracks=[(complex(a,b),complex(x,y)) for a,b,x,y in meas]
    return [[gap((p+v*(j/500)-s)/turn) for p,v in tracks] for j,(s,turn) in enumerate(poses,1)]

def run():
    out=start('INDEPENDENT');fixtures()
    obs={};table=defaultdict(list);cars={};paths={};total=0
    for i,p in enumerate(sorted((C/'physical').glob('slot*/T1097*-B*'))):
        if i%24==0:health()
        n=p.name; paths[n]=p
        with (p/'decisions.jsonl').open() as fp:
            next(fp)
            h=[json.loads(next(fp))['frame']['packet'] for _ in range(6)]
        cmd=tuple(h[-1][117:119])
        obs[n]=(cmd,measure(h))
        if '-V0-' in n:
            cars[n],j=readcar(p);total+=j
            assert j==900
            table[cmd].append(n)
    assert len(obs)==572 and len(cars)==352 and len(table)==176
    pred={}; ds={}
    for i,(n,(cmd,m)) in enumerate(obs.items()):
        if i%80==0:health()
        src,=[e for e in table[cmd] if e.split('-V')[0]!=n.split('-V')[0]]
        assert src.split('-B')[1]==n.split('-B')[1]
        if m:ds[n]=distances(m,relcar(cars[src]))
        pred[n]=[src,m,outcome(ds[n]) if m else []]
    path=out/'COLD_FORECAST.json'
    ctl.put(path,pred); seal=sha(path)
    cards=load(C/'REGISTRATION.json')['cards']
    labels=load(R/'t1168_real_support/INDEPENDENT.json')['findings']['rows']
    results={}
    for i,(n,(_,m,_)) in enumerate(pred.items()):
        if i%24==0:health()
        if n not in cars:cars[n],j=readcar(paths[n]);total+=j
        car=cars[n]; a=len(car)
        label=labels[n+':6'];assert a==label[2] and a>=2
        c=cards[n.split('-B')[0]]
        assert c['split']=='TRAIN'
        origin,axis=car[0];true=[]
        for p,v in zip(c['origin'][:2],c['velocity'][:2]):
            w=complex(*v)
            position=(complex(*p)+1.2*w-origin)/axis
            speed=w/axis
            true.append([position.real,position.imag,speed.real,speed.imag])
        pose=relcar(car)
        z=distances(true,pose)
        if m:
            y=distances(m,pose)
            poserr=[abs(complex(b[0]-u[0],b[1]-u[1])+a*.002*complex(b[2]-u[2],b[3]-u[3])) for b,u in zip(m,true)]
            tail=[ds[n][a-2:a],y[-2:],z[-2:]]
            res=[outcome(y),outcome(z),poserr,tail]
        else:res=[[],outcome(z),[],[[],[],z[-2:]]]
        results[n]=[a,label[3],*res]
    assert total==482808 and sha(path)==seal
    finish(out,'INDEPENDENT','COLD_GOAL_INVARIANT',read_main=False,forecast=seal,
           findings=dict(pred=pred,events=results,steps=total,fixtures=4))
if __name__=='__main__':run()
