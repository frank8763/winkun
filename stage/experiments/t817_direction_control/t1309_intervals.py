"""T1309. Interval geometry only. Do not open timing/event or return labels."""
from t1178_control import *
from t1308_cover import W,H,roster,select,CAP
from t1240_response import resource
from t1290_motion import poolmap
from decimal import Decimal as D0, localcontext
import collections,math,numpy as np,zlib,base64
A=R/'t1308_k6_cover'
def pack(obj):
    buf=json.dumps(obj,separators=(',',':'),sort_keys=True,allow_nan=False).encode()
    return base64.b64encode(zlib.compress(buf,6)).decode('ascii')
def unpack(raw):return json.loads(zlib.decompress(base64.b64decode(raw)))
def inputs(cold):
    fs=roster()
    ref=load(A/('INDEPENDENT.json' if cold else 'MAIN.json'))
    z=ref['design'];assert z['ready'] and not ref['labels_read'] and z['radius']==CAP
    actions=z['actions'];imap={tuple(p):i for i,p in enumerate(actions)}
    owner=collections.defaultdict(set);new=collections.defaultdict(list)
    cloud=select((W/('INDEPENDENT.json' if cold else 'TRAIN.json')).read_text(),'cloud')
    for fam,k,x,y in cloud:
        if k==6:owner[imap[x,y]].add(fs.index(fam))
    plan=[];certificate=[]
    for m,s in enumerate(z['sides']):
        assert {i for i,v in owner.items() if any(f%2==m for f in v)}==set(s['existing'])
        named=collections.Counter(j for j,d in s['certificate'])
        for ep,i in s['plan']:
            f=fs.index(ep[:-6]);assert ep==fs[f]+'-V0-B0' and f%2==m
            new[i].append(len(plan));plan.append([f,i]);certificate.append(named[i])
    assert (len(owner),len(plan),len(new))==(1041,760,381)
    ids=sorted(set(owner)|set(new));assert len(ids)==1420
    xy=[actions[j] for j in ids];src=[(sorted(owner.get(j,[])),new.get(j,[])) for j in ids]
    table=load(H/('COLD_SUPPORT.json' if cold else 'MAIN_SUPPORT.json'))
    assert not table['tick_labels_read'] and table['radius']==CAP
    edges={k:(v['a'],v['b']) for k,v in sorted(table['edges'].items()) if v['k']==6}
    assert len(edges)==416
    return dict(families=fs,plan=plan,assigned_blocks=certificate),xy,src,edges

def atom(active,src):
    old=set();pro=[]
    for i in active:
        os0,ps=src[i]
        old.update(os0)
        if len(old)>2:return None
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
            if len(owners)>=3:return None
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
    meta,xy,src,edges=inputs(cold);resource(out)
    vals=list(edges.values())
    if cold:views=poolmap(vals,lambda e:exact(xy,src,e,CAP),out)
    else:views=project(xy,src,vals,CAP,'cuda',out)
    for ends,spans in views:
        assert all(0.<=a<b<=1. for a,b,_,_ in spans)
        assert any(not old for a,b,old,new in spans)
        for old,new in [e for e in ends if e is not None]+[z[2:] for z in spans]:
            assert {o%2 for o in old}|{meta['plan'][j][0]%2 for j in new}=={0,1}
    return dict(meta=meta,lines=dict(zip(edges,views)))
