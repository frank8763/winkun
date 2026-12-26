"""T1310. No path coordinates or terminal labels used here."""
from t1308_cover import *
from functools import lru_cache
from collections import Counter

def rational_mesh():
    def point(i,j):
        def f(x):return struct.unpack('!f',struct.pack('!f',float(x)))[0]
        return f(F(2,25)+F(17,400)*i),f(-F(24,25)+F(12,275)*j)
    boundary={point(i,j) for i in range(0,17,4) for j in range(0,45,2)}
    mids=[];replace=[]
    for i in range(2,16,4):
        for j in range(1,44,2):
            mids.append(point(i,j))
            replace.append({point(i-1,j),point(i+1,j),point(i,j-1),point(i,j+1)})
    return boundary,mids,replace

def array_mesh():
    xx,yy=np.indices((17,45),dtype=np.int64)
    q=(np.stack((352+187*xx,192*yy-4224),axis=2)/4400).astype(np.float32).astype(float)
    def pts(a):return list(map(tuple,a.reshape(-1,2).tolist()))
    pillars=set(pts(q[::4,::2]))
    cells=pts(q[2::4,1::2])
    patch=list(map(set,zip(*(pts(t) for t in (q[1::4,1::2],q[3::4,1::2],q[2::4,:-1:2],q[2::4,2::2])))))
    return pillars,cells,patch

def integer_bound(width,out):
    den=2200*512
    def strip(i):
        a=2*i*width;b=2*192*np.arange(256,dtype=np.int64)
        peak=np.full(256,2**61,dtype=np.int64)
        for cx,cy in [(0,0),(width*512,0),(0,192*512),(width*512,192*512),(width*256,192*256)]:
            square=max((a-cx)**2,(a+2*width-cx)**2)+np.maximum((b-cy)**2,(b+384-cy)**2)
            peak=np.minimum(peak,square)
        return int(peak.max())
    peak=max(poolmap(list(range(256)),strip,out))
    return math.sqrt(peak)/den+2*math.sqrt(2)*EPS

def gpu_bound(width):
    import torch as t
    def arr(a):return t.as_tensor(a,dtype=t.float64,device='cuda')
    extent=arr([width,192])/2200
    corners=arr([[0,0],[0,1],[1,0],[1,1]])
    grid=t.arange(256,device='cuda',dtype=t.float64)
    xy=t.cartesian_prod(grid,grid)
    pts=(xy[:,None,:]+corners[None,:,:])*extent/256
    sites=t.cat((corners,arr([[.5,.5]])))*extent
    distances=t.linalg.vector_norm(pts[:,:,None,:]-sites[None,None,:,:],dim=3)
    return distances.amax(1).amin(1).amax().item()+math.sqrt(8)*EPS

def cpu_dist(pts,centers,out):
    a=np.asarray(pts,dtype=np.float64);b=np.asarray(centers,dtype=np.float64)
    def one(i):
        x,y=pts[i]
        d=(a[:,0]-x)**2+(a[:,1]-y)**2;d[i]=math.inf
        nearest=math.sqrt(float(d.min()))
        ids=np.flatnonzero(((b[:,0]-x)**2+(b[:,1]-y)**2)<CAP**2).tolist() if len(b) else []
        return nearest,ids
    return list(zip(*poolmap(list(range(len(pts))),one,out)))

def cuda_dist(pts,centers,out):
    import torch as t
    resource(out)
    a=t.tensor(pts,dtype=t.float64,device='cuda')
    d=t.linalg.vector_norm(a[:,None]-a[None,:],dim=-1)
    nn=d.fill_diagonal_(t.inf).amin(0).tolist()
    links=[[] for _ in pts]
    if centers:
        b=t.tensor(centers,dtype=t.float64,device='cuda')
        for i,j in t.nonzero(t.linalg.vector_norm(a[:,None]-b[None,:],dim=-1)<CAP).tolist():links[i].append(j)
    return nn,links

def backward(allowed,g1,g2):
    @lru_cache(None)
    def dp(i,prev,remaining):
        if i==88:return 0,0,()
        skip=dp(i+1,False,remaining)
        adj=prev and i%22!=0
        cost=3-int(adj)
        if not allowed[i] or cost>remaining:return skip
        v,b,seq=dp(i+1,True,remaining-cost)
        return min(skip,(v-g1[i]-(g2[i] if adj else 0),b+cost,(i,)+seq))
    return dp(0,False,50)

def forward(allowed,g1,g2):
    frontier={(0,False):(0,())}
    for idx in range(88):
        nxt={}
        for (spent,last),(score,selection) in frontier.items():
            for on in (False,True):
                if on and not allowed[idx]:continue
                share=last and idx%22>0 and on
                amount=spent+int(on)*3-int(share)
                if amount>50:continue
                value=(score-int(on)*g1[idx]-int(share)*g2[idx],selection+((idx,) if on else ()))
                key=(amount,on)
                if key not in nxt or value<nxt[key]:nxt[key]=value
        frontier=nxt
    return min((v,s,seq) for (s,_),(v,seq) in frontier.items())

def assign(n,cold):
    left=760-3*n
    if cold:
        order=[v for v in range(n) for _ in range(3)]
        extra=set()
        for j in range(left):
            start=((2*j+1)*n)//(2*left)
            f=len(order)%32
            p=next(x for x in [(start+d)%n for d in range(n)] if x not in extra and f not in [(3*x+b)%32 for b in range(3)])
            extra.add(p);order.append(p)
        return [[i%32,a] for i,a in enumerate(order)]
    order=np.arange(760,dtype=np.int64)
    site=order//3
    eligible=np.ones((32,n),dtype=bool)
    eligible[order[:3*n]%32,site[:3*n]]=False
    for i in range(3*n,760):
        start=int((i-3*n+.5)*n/left)
        ok=np.flatnonzero(eligible[i%32])
        p=int(ok[np.argmin((ok-start)%n)])
        eligible[:,p]=False;site[i]=p
    return np.stack((order%32,site),axis=1).tolist()

def design(out,cold):
    fs=roster();cloud,meta,seen=records(cold)
    hs=clocks(fs,meta,out,cold)
    W0={(x,y) for fam,k,x,y in cloud}
    assert len(W0)==1731 and all(fam in fs and k in (5,6) for fam,k,x,y in cloud)
    anchors,centers,tiles=(rational_mesh if cold else array_mesh)()
    assert len(anchors)==115 and len(set(centers))==len(tiles)==88
    base=sorted(W0|anchors)
    new=[p not in W0 and p not in anchors for p in centers]
    eligible=[tile<=W0 for tile in tiles]
    dist=cpu_dist if cold else cuda_dist
    nearest,links=dist(base,centers,out)
    single=list(map(int,new));double=[0]*88;fixed=0
    for d,ids in zip(nearest,links):
        if d<CAP:continue
        js=[j for j in ids if new[j]]
        if not js:fixed+=1
        elif len(js)==1:single[js[0]]+=20
        else:
            i,j=js
            assert i+1==j and i//22==j//22
            double[j]+=20
    neg,cost,chosen=(backward if cold else forward)(eligible,single,double)
    store=set(anchors)
    for j,p in enumerate(centers):
        store.update(tiles[j] if j in chosen else {p})
    points=sorted(store);n=len(points)
    assert n==203+cost and 203<=n<=253 and all(.08-EPS<=a<=.76+EPS and abs(b)<=.96+EPS for a,b in points)
    merged=sorted(W0|store)
    actual,_=dist(merged,[],out)
    rank=(95*len(merged)+99)//100
    q=sorted(actual)[rank-1] if cold else float(np.partition(actual,rank-1)[rank-1])
    r=min(CAP,q)
    isolated=sum(x>=CAP for x in actual)
    bound=20*fixed-len(base)-sum(new)-neg
    assert 20*isolated-len(merged)>=bound and (q>=CAP)==(20*isolated>len(merged))
    peaks=[integer_bound(i,out) if cold else gpu_bound(i) for i in (374,187)]
    plan=assign(n,cold);by=[set() for _ in points];conflicts=[]
    for idx,(f,p) in enumerate(plan):
        ep=fs[f]+'-V0-B0';key=(hs[ep],*points[p])
        if key in seen:conflicts.append([idx,ep,p])
        seen.add(key);by[p].add(f)
    assert len(plan)==760 and all(3<=len(g)<=4 and {i%2 for i in g}=={0,1} for g in by)
    assert sorted(Counter(f for f,p in plan).values())==[23]*8+[24]*24
    missing=[ep for ep in hs if not hs[ep]]
    ready=not missing and not conflicts and r==CAP and max(peaks)<=min(r,.055)
    return dict(families=fs,points=points,plan=plan,clocks=hs,conflicts=conflicts,missing=missing,
        summary=dict(eligible=sum(eligible),split=list(chosen),sites=n,triples=4*n-760,quads=760-3*n,
        unique=len(merged),old=1731,rank=rank,isolated=isolated,objective_lower=bound,q95=q,radius=r,
        coarse=peaks[0],fine=peaks[1],mirrors=[sum(f%2==m for f,p in plan) for m in (0,1)],ready=ready))
