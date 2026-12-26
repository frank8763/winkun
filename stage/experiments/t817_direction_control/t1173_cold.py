"""Independent W reference construction and exact lower envelope at the previous failure."""
from t1168_io import *
import math,hashlib
from itertools import product,combinations
from fractions import Fraction as F
V=R/'t1172_train_vertex'
U=R/'t1168_real_support'
def train(out):
    tr=load(U/'INDEPENDENT.json')['findings']
    ref=load(R/'t1171_train_tiling/INDEPENDENT.json')['findings']
    owners=sorted(load(R/'t1097_returns/split_manifest.json')['TRAIN'])
    seen={(v['observation_hash'],*v['action_normalized']) for v in read('TRAIN')}
    seen|={(v[0],*v[1]) for v in tr['rows'].values()}
    assert len(seen)==4266
    rows={}
    new=[]
    for path in sorted((V/'cold').glob('slot*/RESULT.json')):
        for ep,case in load(path)['cases'].items():
            n=case['name']; fam=n[:-3]
            spec=ref['table'][str(case['cell'])]
            assert n in spec['starts'] and case['rows'][0]['act']==spec['a'] and case['rows'][0]['h']==ref['hist'][n]
            assert int(hashlib.sha256(('T1091-R1-layout-split-v1|'+fam).encode()).hexdigest(),16)%100<60
            for rec in case['rows']:
                k=rec['k']; w=rec['win']; a=rec['act']
                key=(rec['h'],*a)
                assert key not in seen
                seen.add(key)
                if w['n']==300:new.append([fam,k,*a])
                event=w['cause'] if w['y']==1 else 'none' if w['y']==0 else 'censored'
                rows[ep+':'+str(k)]=[rec['h'],a,w['n'],event,rec['mm'],rec['G'],case['terminal'],case['end_step']]
    cloud=sorted(tr['old']+tr['new']+new)
    pts=sorted(set((x,y) for _,_,x,y in cloud))
    assert len(pts)<=3000
    nn=sorted(min(math.dist(p,q) for q in pts if p!=q) for p in pts)
    r=nn[math.ceil(len(pts)*.95)-1]
    mirror=[set() for m in range(2)]
    for name,k,x,y in cloud:
        if k==5:mirror[owners.index(name)%2].add((F(x),F(y)))
    centers=load(R/'t1166_train_cover/INDEPENDENT.json')['findings']['table']
    for d in centers.values():assert all(tuple(map(F,d['a'])) in group for group in mirror)
    cert={}
    eps=F(1,2**24)
    h,w=F(17,200),F(24,275)
    for i,j in product(range(9),range(23)):
        if j==0:health()
        x=F(2,25)+i*h; y=F(-24,25)+j*w
        l=max(F(2,25),x-h/8)-eps; u=min(F(19,25),x+h/8)+eps
        b=max(F(-24,25),y-w/8)-eps; t=min(F(24,25),y+w/8)+eps
        cert[str(i*23+j)]=[math.sqrt(min(max((X-l)**2,(X-u)**2)+max((Y-b)**2,(Y-t)**2) for X,Y in group)) for group in mirror]
    finish(out,'INDEPENDENT','COLD_TRAIN_ONLY',read_main=False,findings=dict(rows=rows,cloud=cloud,cert=cert,
           count=len(pts),q95=r,core=max(ref['core'].values()),k5=sum(k==5 for _,k,x,y in new)))
def witness(a,b,pts,r):
    from fractions import Fraction as F
    from decimal import Decimal as D,localcontext
    x,y=map(F,a)
    u,v=F(b[0])-x,F(b[1])-y
    A=u*u+v*v
    assert A>0
    lines={}
    for c,d in pts:
        X,Y=x-F(c),y-F(d)
        slope=2*(X*u+Y*v)
        base=X*X+Y*Y
        if slope not in lines or lines[slope]>base:lines[slope]=base
    stack=[]
    for s,k in sorted(lines.items(),reverse=True):
        while stack:
            left,t,h=stack[-1]
            start=(k-h)/(t-s)
            if left is None or start>left:break
            stack.pop()
        stack.append((start if stack else None,s,k))
    def nearest(t):return A*t*t+min(s*t+k for s,k in lines.items())
    ts=[F(0),F(1)]+[l for l,_,_ in stack[1:] if 0<l<1]
    peak,t=max((nearest(t),t) for t in ts)
    rr=F(r)**2
    def dec(z):return D(z.numerator)/D(z.denominator)
    intervals=[]
    with localcontext() as ctx:
        ctx.prec=70
        for s,k in lines.items():
            disc=s*s-4*A*(k-rr)
            if disc<0:continue
            h=dec(disc).sqrt()
            intervals.append(((-dec(s)-h)/dec(2*A),(-dec(s)+h)/dec(2*A)))
        gaps=[]; end=D(0)
        for lo,hi in sorted(intervals):
            if hi<0 or lo>1:continue
            if lo>end:gaps.append([float(end),float(lo),float((lo-end)*dec(A).sqrt())])
            end=max(end,hi)
        if end<1:gaps.append([float(end),1.,float((1-end)*dec(A).sqrt())])
    assert bool(gaps)==(peak>rr)
    return dict(peak=math.sqrt(peak),start=math.sqrt(nearest(0)),end=math.sqrt(nearest(1)),radius=r,
                uncovered=gaps,passed=peak<=rr),dict(t=str(t),peak_squared=str(peak),excess_squared=str(peak-rr),breaks=len(ts)-2)
def geo(out):
    from t1148_audit import disks
    for n,expect in [(2.,True),(2.00000001,False)]:
        test=[[0.,0.],[n,0.]]
        assert disks(*test,test,1.)[1]==expect and witness(*test,test,1.)[0]['passed']==expect
    for u in (0,2):assert disks([u,0],[u,0],[[0,0]],1)[1]==(u==0)
    lock=load(out/'FREEZE.json')
    assert lock['status']=='TRAIN_SEALED_BEFORE_DEV'
    c=load(out/'INDEPENDENT.json')['findings']['cloud']
    r=lock['radius']
    orig=load(U/'GEOM.json')['findings']['strict']['rows']
    bad,=[k for k,z in orig.items() if len(z)==7 and not z[6]]
    before=load(U/'INDEPENDENT.json')['findings']
    dev=list(read('DEVELOPMENT'))
    starts={z['start_id']:z['action_normalized'] for z in dev if z['decision_index']==5 and not z['branch']}
    assert len(dev)==837 and len(starts)==27
    allpts=set((x,y) for _,_,x,y in c)
    same=set((x,y) for _,k,x,y in c if k==5)
    previous=set((x,y) for _,k,x,y in before['old']+before['new'] if k==5)
    rows={}; diag={}; proof={}
    for i,v in enumerate(dev):
        if i%200==0:health()
        key=v['row_hash']; a=v['action_normalized']
        d=min(math.dist(z,a) for z in allpts)
        q=min(math.dist(z,v['query']) for z in allpts)
        info=[d,d<=r,q,q<=r]
        if v['decision_index']==5:
            src=starts[v['start_id']]
            assert v['query']==src
            near,ok=disks(src,a,same,r)
            info+=[near,near<=r,ok]
            if key==bad:
                for tag,pts,rad in [('prior',previous,lock['prior']),('current',same,r)]:
                    diag[tag],proof[tag]=witness(src,a,pts,rad)
        rows[key]=info
    wide=before['wide']; lines={}
    for fam in sorted({s[:-1] for s in wide}):
        subset=set((x,y) for n,k,x,y in c if k==5 and n!=fam)
        for i,j in combinations('1234',2):
            tests=[]
            a,b=wide[fam+i],wide[fam+j]
            for pts in [same,subset]:
                d,ok=disks(a,b,pts,r)
                tests.append([min(math.dist(a,z) for z in pts)<=r,d<=r,ok])
            lines[fam+':'+i+j]=tests
    finish(out,'GEOM','GEOMETRY_EXACT_WITNESS',read_main=False,rational=proof,
           findings=dict(rows=rows,lines=lines,prior_failure=bad,diagnostic=diag))
if __name__=='__main__':
    role=os.environ['STAGE_ROLE']
    (train if role=='INDEPENDENT' else geo)(start(role))
