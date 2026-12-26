"""T1283: Independent complex and batched Cartesian ray decompositions."""
from t1178_control import *
from t1240_response import resource
from t1246_cross import save
from t1243_geometry import forward
from concurrent.futures import ThreadPoolExecutor
import itertools,math,queue,numpy as np
PRE=R/'t1282_shared_boundary'
PEOPLE=R/'t1245_history_slip'
AZ=np.linspace(-.75*math.pi,.75*math.pi,48,dtype=np.float32).astype(float)
COL='d0 beam0 d1 beam1 role beam reward depth0 depth1'
def price(d):return -.25*np.maximum(0.,1.-d/.28)**2
def roots(z,a):
    v=z*np.exp(-1j*a);h=.22**2-v.imag**2;w=np.sqrt(np.maximum(h,0.))
    lo=v.real-w;hi=v.real+w
    return np.where(h<0.,6.,np.where(lo>=0,lo,np.where(hi>=0,hi,6.))).clip(max=6.)
def scan_cold(q):
    v=(q[:,3::2]+1j*q[:,4::2]-(q[:,0]+1j*q[:,1])[:,None])*np.exp(-1j*q[:,2:3])-.48
    d=roots(v[:,:,None],AZ);u=d.min(2);b=np.where(u<6.,d.argmin(2),-1)
    role=np.where(u.min(1)<6.,u.argmin(1),-1)
    return np.column_stack((u[:,0],b[:,0],u[:,1],b[:,1],role,b[np.arange(len(b)),role],price(u.min(1)),abs(v)-.22))
def torch_roots(x,y,angle):
    import torch as t
    dot=x*t.cos(angle)+y*t.sin(angle)
    h=dot.square()-(x.square()+y.square()-.0484)
    w=h.clamp_min(0.).sqrt()
    return t.where(h>=0,t.where(dot>=w,dot-w,t.where(dot+w>=0,dot+w,6.)),6.).clamp_max(6.)
def cart(px,py,x,y,theta):
    a=px-x;b=py-y;c=theta.cos();s=theta.sin()
    return a*c+b*s-.48,b*c-a*s
def scan_main(q,device='cuda'):
    import torch as t
    z=t.as_tensor(q,device=device,dtype=t.float64)
    x,y=cart(z[:,3::2],z[:,4::2],z[:,0:1],z[:,1:2],z[:,2:3])
    a=t.tensor(AZ,device=device,dtype=t.float64)
    d=torch_roots(x[:,:,None],y[:,:,None],a)
    u,b=d.min(2);b=t.where(u<6.,b,-1);v,p=u.min(1)
    k=b.gather(1,p[:,None]).flatten()
    r=-.25*((.28-v)/.28).clamp_min(0.).square()
    return t.cat((t.stack((u[:,0],b[:,0],u[:,1],b[:,1],t.where(v<6.,p,-1),k,r),1),
                  (x*x+y*y).sqrt()-.22),1).cpu().numpy()
def fixed_cold(A,P,a,p):
    n=len(A);ix=np.arange(n)
    # Anchor at each of the two winners, substitute the other on a miss.
    result=[];switch=[]
    for base,other in ((a,p),(p,a)):
        present=base[:,4]>=0
        i=np.where(present,base[:,4],other[:,4]).astype(int)
        b=np.where(present,base[:,5],other[:,5]).astype(int)
        ray=AZ[b];j=3+2*i.clip(min=0)
        anc=A[ix,j]+1j*A[ix,j+1];pred=P[ix,j]+1j*P[ix,j+1]
        table=[]
        for k in range(16):
            center=pred if k&8 else anc
            x=P[:,0] if k&1 else A[:,0];y=P[:,1] if k&2 else A[:,1]
            yaw=P[:,2] if k&4 else A[:,2]
            d=roots((center-(x+1j*y))*np.exp(-1j*yaw)-.48,ray)
            table.append(np.where(i>=0,price(d),0.))
        parts=np.zeros((n,4))
        for perm in itertools.permutations(range(4)):
            m=0
            for j0 in perm:
                z=m|(1<<j0);parts[:,j0]+=table[z]-table[m];m=z
        parts/=24.
        result.append(np.column_stack([parts[:,:3],parts[:,3]*(i==0),parts[:,3]*(i==1)]))
        cost=price(other[ix,2*i.clip(min=0)])
        direct=table[15] if base is a else table[0]
        assert np.max(abs((table[0] if base is a else table[15])-base[:,6]))<1e-9
        switch.append(np.column_stack([cost-direct,other[:,6]-cost]))
    return np.column_stack([.5*(result[0]+result[1]),.5*(switch[0]-switch[1]),*switch])
def fixed_main(A,P,a,p,device='cuda'):
    import torch as t
    def to(v):return t.as_tensor(v,device=device,dtype=t.float64)
    x,y=to(A),to(P);s=t.stack([to(a),to(p)],1)
    refs=t.where(s[:,:,4:5]<0,s.flip(1)[:,:,4:6],s[:,:,4:6]).long()
    who=refs[:,:,0];angle=to(AZ)[refs[:,:,1]].unsqueeze(-1)
    ix=(3+2*who.clamp_min(0)).long()
    mask=t.arange(16,device=device)[:,None].bitwise_and(t.tensor([1,2,4,8],device=device))>0
    def mix(i):
        return t.where(mask[:,i],y[:,None,i:i+1],x[:,None,i:i+1])
    def person(k):
        return t.where(mask[:,3],y.gather(1,ix+k).unsqueeze(-1),x.gather(1,ix+k).unsqueeze(-1))
    cx,cy=cart(person(0),person(1),mix(0),mix(1),mix(2))
    d=torch_roots(cx,cy,angle)
    values=t.where(who.unsqueeze(-1)>=0,-.25*((.28-d)/.28).clamp_min(0.).square(),0.)
    w=np.zeros((16,4))
    for j in range(4):
        for m in range(16):
            if not (m>>j)&1:
                fac=1./(4*math.comb(3,m.bit_count()))
                w[m,j]-=fac;w[m+(1<<j),j]+=fac
    v=values@to(w);people=v[:,:,3]
    geom=t.cat((v[:,:,:3].mean(1),t.stack([(people*(who==j)).mean(1) for j in (0,1)],1)),1)
    assert (t.stack([values[:,0,0],values[:,1,15]],1)-s[:,:,6]).abs().max().item()<1e-9
    other=s.flip(1);r=other.gather(2,(2*who.clamp_min(0)).unsqueeze(-1)).squeeze(-1)
    cost=-.25*(1-r/.28).clamp_min(0.).square()
    ray=cost-t.stack((values[:,0,15],values[:,1,0]),1)
    ident=other[:,:,6]-cost
    sw=t.stack((ray,ident),2)
    return t.cat((geom,(sw[:,0]-sw[:,1])*.5,sw.flatten(1)),1).cpu().numpy()
def fixture():
    A=np.array([[0,0,0,-2.,0.,-3.,0.],[0,0,0,.53,.01,1.3,1.],
                [0,0,.22,.78,.21,2.,3.],[0,0,0,.81,.09,1.5,-.07]],float)
    P=A.copy();P[0,3:5]=[.8,.03];P[1,0]=-.25;P[2,2]*=-1;P[2,4]*=-1
    P[3,3:]=A[3,[5,6,3,4]]
    a,p=scan_cold(A),scan_cold(P);v=fixed_cold(A,P,a,p)
    u,w=scan_main(A,'cpu'),scan_main(P,'cpu');z=fixed_main(A,P,u,w,'cpu')
    assert max(abs(v-z).max(),abs(a-u).max(),abs(p-w).max(),abs(v[:,:7].sum(1)-p[:,6]+a[:,6]).max())<=1e-9
    assert a[0,4]<0 and p[0,4]==0 and a[1,7]<0 and a[1,0]<.22 and a[2,5]+p[2,5]==47 and a[3,4]!=p[3,4]
    return [dict(actual=r.tolist(),pred=s.tolist(),parts=v0.tolist()) for r,s,v0 in zip(a,p,v)]
def frozen(tag):
    g=PRE/(tag+'.json');b=PEOPLE/(tag+'.json');f=PRE/(tag+'_DELTA.npy')
    o=load(g);h=load(b)
    assert not o['labels_read'] and not h['labels_read']
    files={rel(g):sha(g),rel(b):sha(b),rel(f):o['arrays'][rel(f)]};verify(files)
    return files,o['data']['arms'],h.get('data',h)['predictions'],np.load(f,mmap_mode='r')
def scene(n,cold,arms,people,raw):
    z=arms[n];j=z['start'];L=z['length'];src=people[n]
    assert z['ids']==src['ids'] and L==100*(18-z['k'])
    return np.column_stack((raw[j:j+L,3:6],forward(src['people'],L,cold).reshape(L,4)))
def pre(src,out,tag):
    cold=tag=='FORECAST'
    files,arms,people,raw=frozen(tag)
    names=sorted(arms);buf=np.empty((738400,9));assert len(names)==610
    cores=queue.SimpleQueue()
    for core in [8,9,10,11,12,13,15,24,25,26,27,28,29,31]:cores.put(core)
    def bind():os.sched_setaffinity(0,{cores.get()})
    def solve(n):
        z=scene(n,cold,arms,people,raw)
        return scan_cold(z) if cold else z
    pos=0;starts={}
    with ThreadPoolExecutor(14,initializer=bind) as pool:
        for i in range(0,len(names),14):
            resource(out);keys=names[i:i+14]
            parts=list(pool.map(solve,keys))
            values=np.concatenate(parts) if cold else scan_main(np.concatenate(parts))
            buf[pos:pos+len(values)]=values
            for k in keys:
                f=arms[k];assert f['start']==pos and f['k']==src['tasks'][k][0]
                starts[k]=[pos,f['length']];pos+=f['length']
    assert pos==len(buf) and abs(buf[:,6]-raw[:,8]).max()<=1e-9 and abs(buf[:,6]*raw[:,6]-raw[:,10]).max()<=1e-9
    return dict(inputs=files,arrays=save(out,tag+'_RAYS',buf),data=dict(arms=starts,columns=COL),
                labels_read=False,forecast_steps=pos,internal_steps=0)
