"""T1315. No previous run is executable through this module."""
import random, math, itertools
import numpy as np
from t1178_control import ROOT,R,D,E,sha,put,load,rel
O=R/'t1315_direct_policy'
P=D/'T1315_DIRECT_POLICY.md'
CTRL=E/'t1315_control.py'
ACT=R/'t979_policy/fit/RESULT.json'
HASH='851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9'
CPUS=(*range(8,16),*range(24,32))
EPS=.12
ETA=.08
CAP=8400
def cards():
    u=random.Random(202612261315).uniform
    result={}
    for split,n in [('TRAIN',4),('EVAL',8)]:
        for stress in (0,2):
            for j in range(n):
                x,y=u(-3.72,-2.61),u(-1.65,1.55)
                xf=u(1.085,1.125)+.02*stress
                xb=-u(.456,.472)+.04 if stress else -u(.456,.486)
                dyf=u(.785,.845)
                dyb=u(1.033,1.055) if stress else u(1.033,1.125)
                org=[[x+xf,y+dyf+.219],[x+xb,y-dyb-.219],[x+u(2.38,2.66),y+u(.67,.84)]]
                goal=[x+u(1.015,1.125),y+u(-.075,.075)]
                radii=[u(.215,.234),u(.218,.237),.216]
                p1=u(.197,.257);p2=u(.157,.229)
                fast=[u(.181,.191),u(.231,.241)];rear=[u(.209,.224),u(.271,.281)]
                v=j%4;side=(j%2)^((j//2)%2)^(j//4);s=(-1)**side
                key='F%02d'%len(result)
                result[key]=dict(pose=[x,y*s,0.],goal=[goal[0],goal[1]*s],
                    origin=[[a,b*s] for a,b in org]+[[39.,36.],[42.,36.]],radius=radii+[.25,.25],
                    paths=[[[.5,0.,-s*p1],[12.,0.,-s*fast[v//2]]],[[.5,0.,s*p2],[12.,0.,s*rear[v%2]]],[[14.,.01,s*.04]]],
                    split=split,stress=bool(stress),family=key,variant=v,side=side,limit=CAP)
    return result

def jobs(group):
    if group=='TRAIN':
        return [('F%02d'%i,'D%d%s'%(j,s)) for i in range(8) for j in range(4) for s in ('p','m')]
    assert group=='EVAL'
    return [('F%02d'%i,a) for i in range(8,24) for a in 'ABC']

def tracks(c):
    a=np.tile(np.asarray(c['origin'])[None],(CAP+1,1,1))
    t=np.arange(CAP+1)*.002
    for i,path in enumerate(c['paths']):
        last=0.
        for end,v,w in path:
            assert end>last and math.hypot(v,w)<.32
            a[:,i]+=np.clip(t-last,0.,end-last)[:,None]*[v,w];last=end
    for i,j in itertools.combinations(range(3),2):
        assert np.linalg.norm(a[:,i]-a[:,j],axis=1).min()>c['radius'][i]+c['radius'][j]
    return a

def base():
    from t965_policy import digest
    z=load(ACT)['models']['ordinary_remaining']['state']
    assert digest(z)==HASH
    return z

def shift(z,v):
    m=z.copy()
    m['head.bias']=(np.array(z['head.bias'])+v[:2]).tolist()
    w=np.asarray(z['head.weight'])
    m['head.weight']=(w+(np.asarray(v[2:])/np.linalg.norm(w,axis=1))[:,None]*w).tolist()
    return m

def states(group):
    z=base()
    if group=='TRAIN':
        return {'D%d%s'%(i,l):shift(z,u*EPS*k) for i,u in enumerate(np.eye(4)) for l,k in [('p',1),('m',-1)]}
    from t965_policy import digest
    seal=load(O/'POLICY_SEAL.json')
    assert seal['A']==HASH and seal['steps']==2
    d={'A':z}
    for a in 'BC':
        p=O/(a+'.json');assert sha(p)==seal['files'][a]
        d[a]=load(p)['state'];assert digest(d[a])==seal[a]
    return d

def costs(r):
    return [r['G'],*[max(0.,1.-d/.05)**2 for d in r['gap'][:2]],
            float(r['outcome']=='collision'),float(r['outcome']!='arrival'),float(not r['safe'])]

def cold_grad(rows):
    def signal(r,j):
        if j==0:return r['G']
        if j<3:return (max(.05-r['gap'][j-1],0)*20)**2
        if j==3:return int(r['outcome']=='collision')
        if j==4:return int(r['outcome']!='arrival')
        return int(r['outcome']!='arrival' or min(r['gap'])<.05)
    y=[]
    for m in range(6):
        n=4 if m==5 else 8
        y.append([math.fsum(signal(rows['F%02d_D%dp'%(i,j)],m)-signal(rows['F%02d_D%dm'%(i,j)],m)
                 for i in range(n))/(n*.24) for j in range(4)])
    return np.array(y)

def cold_direction(g):
    def nnls(A,y,maxiter):
        # Active-set NNLS on the polar cone, independent of GPU face enumeration.
        x=np.zeros(A.shape[1]);p=np.zeros(len(x),bool)
        for _ in range(maxiter):
            w=A.T@(y-A@x)
            if not np.any((~p)&(w>1e-12)):
                assert min(x)>=-1e-11 and abs(w@x)<1e-9
                return x,np.linalg.norm(y-A@x)
            p[np.argmax(np.where(p,-np.inf,w))]=True
            for _ in range(maxiter):
                z=np.zeros_like(x)
                z[p]=np.linalg.lstsq(A[:,p],y,rcond=None)[0]
                bad=p&(z<=0)
                if not bad.any():
                    x=z;break
                frac=np.min(x[bad]/(x[bad]-z[bad]))
                x=x+frac*(z-x)
                p[x<=1e-13]=False;x[~p]=0.
            else:raise ArithmeticError('dual inner')
        raise ArithmeticError('dual iterations')
    norm=lambda a:math.sqrt(math.fsum(float(x)**2 for x in a))
    assert np.isfinite(g).all() and norm(g[0])>1e-12
    r=g[0]/norm(g[0])
    ids=[i for i in range(1,6) if norm(g[i])>1e-12]
    assert ids and min(ids)<=3
    a=np.stack([g[i]/norm(g[i]) for i in ids])
    t=.1*r-sum(a)/len(ids)
    lam,_=nnls(a.T,t,maxiter=300)
    z=t-a.T@lam
    if norm(z)<=1e-10:return r,np.zeros(4)
    return r,z/norm(z)

def gpu_grad(rows):
    import torch as t
    v=t.tensor([costs(rows[k+'_'+a]) for k,a in jobs('TRAIN')],device='cuda',dtype=t.float64).view(8,4,2,6)
    dx=(v[:,:,0]-v[:,:,1])/(2*EPS)
    y=dx.mean(0);y[:,5]=dx[:4,:,5].mean(0)
    return y.T

def gpu_direction(g):
    import torch as t
    norm=t.linalg.vector_norm
    assert t.isfinite(g).all() and norm(g[0])>1e-12
    r=g[0]/norm(g[0]);d=norm(g[1:],dim=1)
    assert (d[:3]>1e-12).any()
    a=(g[1:]/d.clamp(min=1e-12)[:,None])[d>1e-12]
    v=.1*r-a.mean(0)
    candidates=[v] if (a@v<=1e-11).all() else []
    for size in range(1,min(len(a),4)+1):
        for ids in itertools.combinations(range(len(a)),size):
            m=a[list(ids)]
            if int(t.linalg.matrix_rank(m))<size:continue
            u=t.linalg.solve(m@m.T,m@v)
            z=v-m.T@u
            if (u>=-1e-11).all() and (a@z<=1e-11).all():candidates.append(z)
    assert candidates,'KKT unresolved'
    z=min(candidates,key=lambda q:float(norm(q-v)))
    return r.cpu().numpy(),(z/norm(z) if norm(z)>1e-10 else t.zeros_like(r)).cpu().numpy()

def check(g,b,c):
    use=np.linalg.norm(g,axis=1)>1e-12
    gg=g[use]/np.linalg.norm(g[use],axis=1)[:,None]
    slopes=gg@c
    assert np.isfinite(g).all() and use[0] and use[1:4].any()
    assert abs(np.linalg.norm(b)-1)<1e-9 and abs(np.linalg.norm(c)-1)<1e-9
    assert slopes[1:].max()<=1e-9 and min(slopes[1:1+sum(use[1:4])])< -1e-9
    assert np.linalg.norm(b-c)>1e-8
    return dict(available=use.tolist(),gradient=g.tolist(),B=b.tolist(),C=c.tolist(),slopes_B=(g@b).tolist(),
                slopes_C=(g@c).tolist(),cosine=float(b@c))

def as_primary(path):
    with np.load(path/'TRACE.npz',allow_pickle=False) as z:
        n=len(z['reward']);f=z['flags'];ind=np.flatnonzero(z['hit'][-1]).tolist()
        assert not f[:-1].any() and f[-1].any() and not z['hit'][:-1].any()
        assert (0<n<=CAP and bool(ind)==bool(f[-1,0]) and len(z['actions'])==(n+99)//100)
        outcome=next(y for j,y in [(0,'collision'),(3,'offroad'),(1,'arrival'),(2,'timeout')] if f[-1,j])
        gap=z['surface'][:,:3].min(axis=0);gap[ind]=0.
        return dict(steps=n,decisions=len(z['actions']),gap=gap.tolist(),contacts=ind,outcome=outcome,
            G=float(z['reward'].sum()),terms=z['terms'].sum(0).tolist(),safe=bool(outcome=='arrival' and min(gap)>=.05))

def compare(z,y,tol=1e-8):
    if isinstance(z,dict):
        assert set(z)==set(y),(set(z),set(y))
        for k in z:compare(z[k],y[k],tol)
    elif isinstance(z,list):
        assert len(z)==len(y)
        for a,b in zip(z,y):compare(a,b,tol)
    elif isinstance(z,float):
        assert math.isfinite(z) and abs(z-y)<=tol,(z,y)
    else:assert z==y,(z,y)

def score(rows,changed):
    agg={};paired={}
    for a in 'ABC':
        agg[a]={}
        for label,ind in [('ordinary',range(8,16)),('stress',range(16,24)),('all',range(8,24))]:
            rr=[rows['F%02d_%s'%(i,a)] for i in ind]
            agg[a][label]=dict(n=len(rr),safe=sum(x['safe'] for x in rr),
             **{k:sum(x['outcome']==k for x in rr) for k in ['arrival','collision','timeout','offroad']},
             unsafe_arrival=sum(x['outcome']=='arrival' and not x['safe'] for x in rr),
             below=[sum(x['gap'][i]<.05 for x in rr) for i in range(3)],
             mean_G=math.fsum(x['G'] for x in rr)/len(rr),mean_t=math.fsum(.002*x['steps'] for x in rr)/len(rr))
    for a in 'AB':
        d=dict(gain=[],lost=[],arrival_lost=[],below=[[],[],[]],collision=[],timeout=[],offroad=[],changed=changed[a])
        for i in range(8,24):
            k='F%02d'%i
            r,c=rows[k+'_'+a],rows[k+'_C']
            if c['safe'] and not r['safe']:d['gain'].append(k)
            if r['safe'] and not c['safe']:d['lost'].append(k)
            if r['outcome']=='arrival' and c['outcome']!='arrival':d['arrival_lost'].append(k)
            for j in range(3):
                if c['gap'][j]<.05<=r['gap'][j]:d['below'][j].append(k)
            if c['outcome']!='arrival' and c['outcome']!=r['outcome']:d[c['outcome']].append(k)
        paired[a]=d
    gates=dict(old_present=agg['A']['ordinary']['safe']>0,C_no_collision=agg['C']['all']['collision']==0,
               C_no_unsafe_arrival=agg['C']['all']['unsafe_arrival']==0)
    for a,d in paired.items():
        gates[a+'_stress_gain']=any(int(k[1:])>=16 for k in d['gain'])
        gates[a+'_changes']=len(d['changed'])>=2
        gates[a+'_protected']=not any(d[k] for k in ['lost','arrival_lost','collision','timeout','offroad']) and not any(d['below'])
    return dict(metrics=agg,vs=paired,gates=gates,passed=all(gates.values()))
