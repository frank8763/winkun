"""T1290. Post-seal signed segment ledger. Row i ends before continuation beat i+2."""
import numpy as np, cmath, math
from t1288_rays import AZ

def packet(a,q,cmds,cold):
    assert len(a)==len(q)==len(cmds)>0
    if cold:
        za=zq=0j;ra=rq=1+0j
        rows=[];es=[];cs=[];rs=[]
        for i,(u,v) in enumerate(zip(a,q,strict=True)):
            p=complex(*u[:2]);s=complex(*v[:2])
            da=((p-za)/ra).real;dq=((s-zq)/rq).real
            if i:
                d,_,f=cmds[i-1][:3]
                c=.12*(((1+f)/2)**2-((1+d)/2)**2)
            else:c=0.
            e=dq-da;es.append(e);cs.append(c);rs.append(e-c)
            rows.append([da,dq,e,c,e-c,math.fsum(es),math.fsum(cs),math.fsum(rs)])
            za,zq=p,s;ra=cmath.exp(1j*u[2]);rq=cmath.exp(1j*v[2])
        return np.asarray(rows)
    def along(z):
        ph=np.r_[0.,z[:-1,2]]
        dx,dy=np.diff(z[:,:2],axis=0,prepend=np.zeros((1,2))).T
        return dx*np.cos(ph)+dy*np.sin(ph)
    r=along(a);t=along(q)
    act,pre=np.asarray(cmds)[:-1,[0,2]].T
    c=np.r_[0.,.03*(pre-act)*(2+act+pre)]
    v=np.column_stack([t-r,c,t-r-c])
    return np.column_stack((r,t,v,np.cumsum(v,axis=0)))

def scalar(a,q,i,j,role,seq):
    ray=cmath.exp(-1j*float(AZ[j]));k=3+role*2
    def end(z):
        m=cmath.exp(-1j*z[i,2])
        y=((complex(*z[i,k:k+2])-complex(*z[i,:2]))*m-.48)*ray
        return m,y,complex(y.real-max(0.,min(6.,y.real)),y.imag)
    ma,z,az=end(a);mq,w,aw=end(q)
    if w.real!=z.real:sl=(aw.real-az.real)/(w.real-z.real)
    else:sl=.5 if z.real in (0.,6.) else float(z.real<0 or z.real>6)
    den=abs(az)+abs(aw)
    weight=complex(sl*(aw.real+az.real),w.imag+z.imag)/den if den else 0j
    m=-ray*.5*(ma+mq);rows=[];rot=1+0j
    for t in range(i+1):
        rows.append([(weight.conjugate()*(m*(rot*d))).real for d in seq[t,2:5]])
        rot=.5*(cmath.exp(1j*a[t,2])+cmath.exp(1j*q[t,2]))
    return np.asarray(rows)

def matrix(a,q,i,j,role,seq):
    def rot(theta):
        c=np.cos(theta);s=np.sin(theta)
        return np.array([[c,-s],[s,c]])
    def end(z):
        op=rot(-z[i,2]);r=3+2*role
        return op,rot(-AZ[j])@(op@(z[i,r:r+2]-z[i,:2])-[.48,0])
    U,l=end(a);V,h=end(q)
    lo,hi=sorted((l[0],h[0]))
    if hi>lo:sl=(max(0.,min(hi,0.)-lo)+max(0.,hi-max(lo,6.)))/(hi-lo)
    else:sl=.5 if lo in (0.,6.) else float(lo<0 or lo>6)
    g=np.stack([l,h]);g[:,0]-=np.clip(g[:,0],0,6)
    den=np.linalg.norm(g,axis=1).sum()
    wt=g.sum(0)*[sl,1.]/(den or 1.)
    axis=-wt@rot(-AZ[j])@((U+V)/2)
    ph=np.stack([np.r_[0.,v[:i,2]] for v in (a,q)])
    before=np.column_stack([np.cos(ph).mean(0),np.sin(ph).mean(0)])
    return (before@axis)[:,None]*seq[:i+1,2:5]

EPS=1e-10
def sign(x):return int(x>EPS)-int(x< -EPS)
def record(n,idx,kind,seq,rays):
    L=len(seq);e=seq[:,2];mag=abs(e);s=float(mag.sum())
    v,c,r=map(float,seq[-1,5:])
    assert abs(v-c-r)<1e-10
    peak=np.flatnonzero(mag>=mag.max()-EPS)
    unique=len(peak)==1 and mag.max()>EPS
    lead=bool(sign(r)==sign(v)!=0 and abs(r)>abs(c)+EPS)
    sustained=bool(L>=2 and abs(v)>.5*s+EPS and mag.max()<.5*s-EPS)
    return dict(name=n,label=idx,beat=L+1,kind=kind,rays=rays,segments=seq.tolist(),sum_e=v,sum_c=c,sum_rest=r,
        gross=s,cancelled=s-abs(v),part=[float(e[0]),float(e[1:-1].sum()),float(e[-1]) if L>1 else 0.],
        directions=[sign(x) for x in e],peak=int(peak[0])+1 if unique else 0,
        peak_sign=sign(e[peak[0]]) if unique else 0,net_sign=sign(v),
        rest_leads=lead,distributed=sustained,both=lead and sustained)

def summarize(items):
    def hist(nums):return {str(k):nums.count(k) for k in sorted(set(nums))}
    return dict(frames=len(items),rays=sum(r['rays'] for r in items),
        rest=sum(r['rest_leads'] for r in items),distributed=sum(r['distributed'] for r in items),
        both=sum(r['both'] for r in items),sign=hist([r['net_sign'] for r in items]),
        peak=hist([r['peak'] for r in items]),peak_sign=hist([r['peak_sign'] for r in items]),
        mean_abs=[float(np.mean([abs(r[k]) for r in items])) for k in ('sum_e','sum_c','sum_rest','gross','cancelled')],
        mean_signed_part=np.mean([r['part'] for r in items],axis=0).tolist())
