"""Fixed-site lower bounds and exact small failure sets. No outcome decoding."""
from t1309_intervals import *
from fractions import Fraction
from itertools import product
import re
PRE=R/'t1310_redundant_domain'
def identities(z,cold):
    fs=z['families'];assert fs==roster()
    target=load(R/'t1109_fork/split_manifest.json')['TRAIN']
    assert len(target)==8 and len(set(target))==8
    assert len(fs)==32 and all(x.startswith('T1097-F') for x in fs)
    assert all(x.startswith('T1109-F') and int(hashlib.sha256(('T1091-R1-layout-split-v1|'+x).encode()).hexdigest(),16)%100<60 for x in target)
    if cold:
        codes=lambda ns:[int(n[1:5])*1000+int(n[-4:]) for n in ns]
        same=sorted(set(codes(fs))&set(codes(target)))
        tails=sorted(set(int(p[-4:]) for p in fs)&set(int(q[-4:]) for q in target))
        assert Fraction(636+294,1000)<Fraction(138,100) and Fraction(1014,1000)<Fraction(117,100)
    else:
        same=sorted({1097000+int(p.split('-F')[1]) for p in fs}&{1109000+int(p.split('-F')[1]) for p in target})
        tails=sorted(int(p[-4:]) for p in fs for q in target if p[-4:]==q[-4:])
        assert max(a-b for a,b in product([.537,.636],[-.294,-.106]))<min(1.38+.1*w for w in [0,1])
        assert max(abs(v) for v in [-1.014,.946])<min(abs(v) for v in [-1.17,1.25])
    assert not same and not set(fs)&set(target)
    assert all(fs[f]+'-V0-B0' in z['clocks'] for f,p in z['plan'])
    return dict(target=target,same_id=same,same_suffix=tails,proposals=760,distinct=True)

def points(cold,fs):
    cloud=select((W/('INDEPENDENT.json' if cold else 'TRAIN.json')).read_text(),'cloud')
    own=collections.defaultdict(set)
    for name,k,x,y in cloud:
        if k==6:own[x,y].add(fs.index(name))
    pts=sorted(own)
    assert len(pts)==1041
    return pts,[sorted(own[p]) for p in pts]

def scalar(sites,pts,owners,out):
    unit=5*2**28
    src=np.array(sites+pts);basis=np.rint(src*unit).astype(np.int64)
    assert np.abs(src).max()<=1
    assert np.array_equal(basis[:253]/unit,np.array(sites))
    dx,dy=np.indices((17,17)).reshape(2,-1)-8
    offsets=np.stack((dx,dy),1)*(unit//160)
    rr=Fraction(CAP)**2
    low=math.floor((CAP*unit-3)**2);high=math.ceil((CAP*unit+3)**2)
    def one(i):
        x,y=(basis[i]+offsets).T
        inside=(x*100>=unit*8)&(x*100<=unit*76)&(abs(y)*100<=unit*96)
        ix=np.flatnonzero(inside)
        xx=x[ix,None]-basis[None,:,0];yy=y[ix,None]-basis[None,:,1]
        np.clip(xx,-unit,unit,out=xx);np.clip(yy,-unit,unit,out=yy)
        d=xx*xx+yy*yy
        hit=d<=low
        for j,k in zip(*np.nonzero((d>low)&(d<high))):
            hit[j,k]=(Fraction(int(x[ix[j]]),unit)-Fraction(src[k,0]))**2+(Fraction(int(y[ix[j]]),unit)-Fraction(src[k,1]))**2<=rr
        pos=np.flatnonzero((hit[:,:253].sum(1)==1)&hit[:,i])
        result=[]
        for j in pos:
            f=sorted({v for k in np.flatnonzero(hit[j,253:]) for v in owners[k]})
            result.append([int(ix[j]),f])
        return result
    return poolmap(list(range(253)),one,out)

def tensor(sites,pts,owners,out):
    import torch as t
    make=lambda v:t.as_tensor(v,dtype=t.float64,device='cuda')
    S=make(sites);old=make(pts)
    mask=make([[int(f in row) for f in range(32)] for row in owners])
    delta=t.cartesian_prod(*[t.arange(-8,9,dtype=t.float64,device='cuda')]*2)/160
    rows=[[] for _ in sites]
    for i in range(0,253,16):
        resource(out)
        q=S[i:i+16,None,:]+delta
        ok=((q[:,:,0]>=.08)&(q[:,:,0]<=.76)&(q[:,:,1].abs()<=.96))
        d=t.linalg.vector_norm(q[:,:,None]-S[None,None],dim=-1)<=CAP
        u,v=t.where(ok&(d.sum(2)==1)&(d.gather(2,t.arange(i,i+len(q),device='cuda')[:,None,None].expand(-1,289,1)).squeeze(2)))
        covered=(q[u,v,None,:]-old[None,:,:]).square().sum(2)<=CAP**2
        link=covered.double()@mask>0
        for j,k,vec in zip(u.tolist(),v.tolist(),link.tolist()):rows[i+j].append([k,[f for f,yes in enumerate(vec) if yes]])
    return rows

def limits(data,cold):
    need=[];counts=[0,0,0]
    for row in data:
        if cold:
            x=max([0]+[4 if not f else 3 if len(f)==1 else 0 for j,f in row])
            side=[3*int(any(all(o%2!=m for o in f) for j,f in row)) for m in [0,1]]
        else:
            least=min((len(f) for j,f in row),default=2)
            x=[4,3,0][min(2,least)]
            missing=set().union(*[{0,1}-{o&1 for o in f} for j,f in row])
            side=[3*int(m in missing) for m in range(2)]
        need.append([x,*side]);counts[[0,3,4].index(x)]+=1
    return dict(individual=need,by_need_0_3_4=counts,exclusive=sum(map(len,data)),
                compound=sum(v[0] for v in need),mirrors=sum(sum(v[1:]) for v in need))

def extract(view,plan,cold):
    ends,spans=view
    left=set();right=set();triple=set()
    for a,b,old,p in spans:
        if cold:
            for m,t in enumerate((left,right)):
                if any(f%2==m for f in old):continue
                ids=tuple(i for i in p if plan[i][0]%2==m)
                assert ids
                if len(ids)<=2:t.add(ids)
            if len(p)==3:
                for i in p:
                    f=plan[i][0]
                    if all(v==f for v in old):
                        triple.add((f,*(j for j in p if j!=i)))
        else:
            seen={f&1 for f in old}
            if len(seen)<2:
                for m in {0,1}-seen:
                    small=tuple(idx for idx in p if (idx&1)==m)
                    assert small
                    if len(small)<3:(left,right)[m].add(small)
            if len(old)<2 and len(p)<6:
                by=collections.defaultdict(list)
                for j in p:by[j%32].append(j)
                for f in by:
                    if old and f!=old[0]:continue
                    rem=sorted(set(p)-set(by[f]))
                    if len(rem)==2:triple.add((f,*rem))
        assert len(p)>=3 and a<b
    return [sorted(left),sorted(right),sorted(triple)]

def geometry(out,cold):
    z=load(PRE/('INDEPENDENT.json' if cold else 'MAIN.json'))['design']
    assert z['summary']['ready'] and z['summary']['radius']==CAP and len(z['points'])==253
    plan=z['plan'];assert len(plan)==760 and all(f==i%32 for i,(f,s) in enumerate(plan))
    assert all(len(set(f for f,t in plan if t==s))>=3 for s in range(253))
    ident=identities(z,cold)
    pts,owners=points(cold,z['families'])
    proof=(scalar if cold else tensor)(z['points'],pts,owners,out)
    lower=limits(proof,cold)
    resource(out)
    raw=load(PRE/('COLD_LINES.json' if cold else 'MAIN_LINES.json'))
    assert not raw['labels_read'] and raw['cells']==467947
    iv=unpack(raw['intervals'])
    assert iv['radius']==CAP and not iv['outside']
    lines=iv['lines']
    assert len(lines)==416 and {re.search('T1109-F[0-9]{4}',n)[0] for n in lines}==set(ident['target'])
    rows=poolmap(list(lines.values()),lambda v:extract(v,plan,cold),out)
    return dict(proof=proof,lower=lower,identities=ident,failures=dict(zip(lines,rows)))
