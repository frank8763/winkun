"""T1310. Retain all intervals including those already multiply covered by W."""
from t1178_control import *
from t1308_cover import W,H,roster,select,CAP
from t1240_response import resource
from t1290_motion import poolmap
from decimal import Decimal as D0, localcontext
import collections,math,numpy as np,zlib,base64
from t1309_intervals import pack,unpack
from t1308_cover import EPS
def atom(active,src):
    old=set();pro=[]
    for i in active:
        os0,ps=src[i]
        old.update(os0)
        pro.extend(ps)
    return [sorted(old),sorted(pro)]
def exact(points,src,edge,r):
    # Homogeneous integer coordinates keep even the discriminant sign exact.
    a,b=edge
    raw=[v.as_integer_ratio() for pair in [a,b,*points] for v in pair]+[r.as_integer_ratio()]
    den=max(j for i,j in raw)
    nums=[i*(den//j) for i,j in raw]
    x,y,u,v=nums[:4];dx=u-x;dy=v-y;rr=nums[-1]**2;L=dx*dx+dy*dy
    with localcontext() as ctx:
        ctx.prec=65
        changes=collections.defaultdict(list)
        lo=D0(0);hi=D0(1)
        changes[lo]=[];changes[hi]=[]
        left=[];right=[]
        for i,(cx,cy) in enumerate(zip(nums[4:-1:2],nums[5:-1:2])):
            p=cx-x;q=cy-y
            c=p*p+q*q-rr;d=p*dx+q*dy
            if c<=0:left.append(i)
            if c-2*d+L<=0:right.append(i)
            if not L:continue
            disc=d*d-L*c
            if disc<=0 or (d<=0 and c>0) or (d>=L and c-2*d+L>0):continue
            root=D0(disc).sqrt()
            s=lo if c<=0 else (D0(d)-root)/L
            t=hi if c-2*d+L<=0 else (D0(d)+root)/L
            if s<t and t>lo and s<hi:
                changes[s].append((i,True));changes[t].append((i,False))
        ends=[atom(left,src),atom(right,src)]
        if not L:return [ends,[] if ends[0] is None else [[0.,1.,*ends[0]]]]
        active=set();seq=sorted(changes);rows=[]
        for s,t in zip(seq,seq[1:]):
            for i,ad in changes[s]:
                if ad:active.add(i)
                else:active.remove(i)
            z=atom(active,src)
            if z is not None:rows.append([float(s),float(t),*z])
        return [ends,rows]

def project(points,src,edges,r,device,out):
    import torch as t
    arr=lambda x:t.tensor(x,dtype=t.float64,device=device)
    p=arr(points);a,b=arr(edges).unbind(1);d=b-a;L=t.linalg.vector_norm(d,dim=1)
    safe=L.masked_fill(L==0,1.);e=d/safe[:,None]
    w=p[None,:,:]-a[:,None,:]
    left=w.square().sum(2)<=r*r;right=(p[None,:,:]-b[:,None,:]).square().sum(2)<=r*r
    normal=(w[:,:,0]*e[:,None,1]-w[:,:,1]*e[:,None,0]).abs()
    mid=(w*e[:,None,:]).sum(2)
    half=((r-normal)*(r+normal)).clamp_min(0).sqrt()
    lower=((mid-half)/safe[:,None]).clamp(0,1).masked_fill(left,0.)
    upper=((mid+half)/safe[:,None]).clamp(0,1).masked_fill(right,1.)
    valid=(normal<r)&(lower<upper)
    l,h,ok,first,last,zero=[v.cpu().numpy() for v in (lower,upper,valid,left,right,L==0)]
    def cover(idx):
        owners=set()
        for i in idx:
            owners.update(src[i][0])
        return [sorted(owners),sorted(k for i in idx for k in src[i][1])]
    def one(i):
        ends=[cover(np.flatnonzero(data[i]).tolist()) for data in [first,last]]
        if zero[i]:return [ends,[] if ends[0] is None else [[0.,1.,*ends[0]]]]
        ix=np.flatnonzero(ok[i]);u=l[i,ix];v=h[i,ix]
        w=np.unique(np.r_[0.,u,v,1.])
        spans=(u[None,:]<=w[:-1,None])&(v[None,:]>=w[1:,None])
        ans=[]
        for s,tt,mask in zip(w,w[1:],spans):
            z=cover(ix[mask].tolist())
            if z is not None:ans.append([float(s),float(tt),*z])
        return [ends,ans]
    if out is None:return [one(i) for i in range(len(edges))]
    return poolmap(list(range(len(edges))),one,out)

def fixture():
    from t1240_response import compare
    coords=[[0.,0.],[1.,0.],[.5,.5]]
    src=[([],[0,1]),([1],[2]),([2],[])]
    edges=[([0.,0.],[1.,0.]),([0.,0.],[0.,0.]),([0.,0.],[2.,0.])]
    checks=[]
    for r in [.5,.4999999]:
        x=[exact(coords,src,e,r) for e in edges];y=project(coords,src,edges,r,'cpu',None)
        st=compare(x,y);assert st['max_error']<=1e-12
        assert x[0][0]==[[[],[0,1]],[[1],[2]]] and x[1][1]==[[0.,1.,[],[0,1]]]
        assert any(not O and not P for a,b,O,P in x[0][1])==(r<.5)
        assert x[2][0][1]==[[],[]]
        checks.append(st)
    assert [(n-600==300 and event!='missing') for n,event in [(899,'collision'),(900,'collision'),(900,'timeout'),(900,'missing')]]==[False,True,True,False]
    return checks

def atlas(out,cold):
    seal=load(out/'SEAL.json');verify(seal['files'])
    design=load(out/('INDEPENDENT.json' if cold else 'MAIN.json'))['design']
    fs=design['families'];assert fs==roster()
    points=design['points'];plan=design['plan'];r=design['summary']['radius']
    cloud=select((W/('INDEPENDENT.json' if cold else 'TRAIN.json')).read_text(),'cloud')
    old=collections.defaultdict(set);added=collections.defaultdict(list)
    for fam,k,x,y in cloud:
        if k==6:old[x,y].add(fs.index(fam))
    assert len(old)==1041
    for i,(f,p) in enumerate(plan):added[tuple(points[p])].append(i)
    xy=sorted(set(old)|set(added))
    src=[(sorted(old.get(p,[])),added.get(p,[])) for p in xy]
    table=load(H/('COLD_SUPPORT.json' if cold else 'MAIN_SUPPORT.json'))
    assert not table['tick_labels_read'] and table['radius']==CAP
    edges={k:(v['a'],v['b']) for k,v in sorted(table['edges'].items()) if v['k']==6}
    assert len(edges)==416 and len(xy)<=1294
    vals=list(edges.values())
    if cold:views=poolmap(vals,lambda e:exact(xy,src,e,r),out)
    else:views=project(xy,src,vals,r,'cuda',out)
    for ends,spans in views:
        assert spans[0][0]==0 and spans[-1][1]==1 and all(a<b for a,b,_,_ in spans)
        assert all(l[1]==h[0] for l,h in zip(spans,spans[1:]))
    outside=[k for k,e in edges.items() if any(not (.08-EPS<=x<=.76+EPS and abs(y)<=.96+EPS) for x,y in e)]
    return dict(radius=r,coordinates=len(xy),outside=outside,lines=dict(zip(edges,views)))

def scan(view,plan,cold):
    ends,spans=view
    families=[f for f,p in plan]
    if cold:
        alone=min(len(p) for a,b,o,p in spans)
        gaps=[(len(p),j) for j,(a,b,o,p) in enumerate(spans) if not o]
        union,where=min(gaps) if gaps else (761,None)
        lost=set()
        for a,b,o,p in spans:
            if len(o)>1:continue
            d=collections.Counter(families[i] for i in p)
            for fam in o or range(32):
                if len(p)-d[fam]<3:lost.add(fam)
        side=[all(any(families[i]%2==m for i in p) for a,b,o,p in spans) for m in range(2)]
        ep=all(bool(o) or len(p)>=3 for o,p in ends)
    else:
        src=np.array(families,dtype=np.int64)
        counts=np.zeros((len(spans),32),dtype=np.int32)
        stable=np.zeros_like(counts)
        for j,(_,_,o,p) in enumerate(spans):
            counts[j]=np.bincount(src[p],minlength=32)
            stable[j,o]=1
        n=counts.sum(1);base=stable.sum(1)
        alone=int(n.min());need=np.where(base==0,n,761)
        union=int(need.min());where=int(need.argmin()) if union<761 else None
        broken=((base[:,None]-stable)==0)&((n[:,None]-counts)<3)
        lost=set(np.flatnonzero(broken.any(0)).tolist())
        side=(counts.reshape(len(spans),16,2).sum(1)>0).all(0).tolist()
        ep=min((761 if o else len(p)) for o,p in ends)>2
    return dict(new_min=alone,combined_min=union,witness=None if where is None else spans[where],
        mirrors=side,extra_exclusion=sorted(lost),endpoints=ep,old_only=where is None)

def audit(out,cold):
    from t1309_stress import cohort
    check=load(out/'CHECK.json');verify(check['files'])
    z=load(out/('INDEPENDENT.json' if cold else 'MAIN.json'))['design']
    a=unpack(load(out/('COLD_LINES.json' if cold else 'MAIN_LINES.json'))['intervals'])
    lines=a['lines'];groups,context=cohort(cold,sorted(lines))
    values=poolmap(list(lines.values()),lambda v:scan(v,z['plan'],cold),out)
    rows=dict(zip(lines,values))
    summary={}
    for key,names in groups.items():
        sub=[rows[k] for k in names]
        summary[key]=dict(n=len(sub),inside=sum(k not in a['outside'] for k in names),
            fixed_w_only=sum(t['old_only'] for t in sub),both_mirrors_nominal=sum(all(t['mirrors']) for t in sub),
            endpoint_two=sum(t['endpoints'] for t in sub),new_two=sum(t['new_min']>=3 for t in sub),
            combined_two=sum(t['combined_min']>=3 for t in sub),
            min_histogram={str(i):sum(v['combined_min']==i for v in sub) for i in sorted(set(t['combined_min'] for t in sub))},
            new_min=min(t['new_min'] for t in sub),combined_min=min(t['combined_min'] for t in sub),
            two_plus_any_family=sum(not t['extra_exclusion'] for t in sub),
            fragile=[k for k in names if rows[k]['combined_min']<3])
    return dict(summary=summary,groups=groups,context=context,rows=rows,seal=sha(out/'CHECK.json'))
