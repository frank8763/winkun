"""T1253 frozen geometry. Inputs are sealed forecasts only. No access to native logs."""
from t1178_control import *
from t1240_response import resource
from t1243_geometry import local,forward,hit,first
from t1246_cross import save
import math,numpy as np,itertools
X=R/'t1252_scan_clock'
B=R/'t1245_history_slip'
def mmap(p):return np.load(p,mmap_mode='r',allow_pickle=False)
def sources(tag):
    return (mmap(B/(tag+'.npy')),mmap(X/(tag+'_TRAJECTORY.npy')),mmap(X/(tag+'_BOUNDARY.npy')))
def path(src,i,k,length,cold):
    bank=src[0] if k is None else src[1]
    return local(bank[i if k is None else k,:length],None,cold)[0]
def body_cpu(q,p):
    # Vertex chords include all edges of the projected convex hull. The point is
    # outside iff it fails a support strip defined by a generator direction.
    w=q[:,3:4];z=q[:,4:7]
    verts=[]
    for signs in itertools.product((-1.,1.),repeat=3):
        v=np.array([.43,.27,.10])*signs
        u=v+2*np.cross(z,np.cross(z,v)+w*v)
        verts.append(u[:,0]+1j*u[:,1])
    v=np.asarray(verts);a=p-q[:,None,:2];r=a[:,:,0]+1j*a[:,:,1]
    within=np.ones(r.shape,bool)
    for j in (1,2,4):
        e=(v[j]-v[0]).conj()
        g=(v*e).imag;dot=(r*e[:,None]).imag
        within&=(dot>=g.min(0)[:,None])&(dot<=g.max(0)[:,None])
    best=np.full(r.shape,np.inf)
    for left,right in itertools.combinations(verts,2):
        d=(right-left)[:,None];a=r-left[:,None]
        ratio=(d.conj()*a).real/np.maximum(abs(d)**2,1.e-32)
        best=np.minimum(best,abs(a-ratio.clip(0,1)*d))
    return 1000*(np.where(within,0.,best)-.22)
def body_gpu(q,p,device='cuda'):
    import torch as t
    x=t.as_tensor(q,device=device,dtype=t.float64)
    delta=t.as_tensor(p,device=device,dtype=t.float64)-x[:,None,:2]
    w,i,j,k=x[:,3:7].T
    ax=.43*t.stack([1-2*(j*j+k*k),2*(w*k+i*j)],1)
    ay=.27*t.stack([2*(i*j-w*k),1-2*(i*i+k*k)],1)
    az=.10*t.stack([2*(w*j+i*k),2*(k*j-w*i)],1)
    def perp(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
    inside=t.ones_like(delta[...,0],dtype=t.bool)
    best=t.full_like(delta[...,0],t.inf)
    for d,s,r in [(ax,ay,az),(ay,az,ax),(az,ax,ay)]:
        radius=perp(d,s).abs()+perp(d,r).abs()
        inside&=perp(d[:,None],delta).abs()<=radius[:,None]
        for c in [s+r,s-r,r-s,-r-s]:
            v=delta-c[:,None]
            f=((v*d[:,None]).sum(2)/d.square().sum(1).clamp_min(1.e-32)[:,None]).clamp(-1.,1.)
            best=t.minimum(best,t.linalg.vector_norm(v-f[:,:,None]*d[:,None],dim=2))
    out=1000*(t.where(inside,0.,best)-.22)
    assert (device=='cpu' or out.is_cuda) and t.isfinite(out).all()
    return out.cpu().numpy()
def onset(series,cold):
    last=float(series[-1])
    if abs(last)<=1.e-10:return [None,None]
    sign=1 if last>0 else -1
    if cold:
        same=half=len(series)
        while same>1 and series[same-2]*sign>1.e-10:same-=1
        while half>1 and series[half-2]*sign>1.e-10 and series[half-2]*sign>=abs(last)*.5:half-=1
        return [same,half]
    v=series*sign;test=(v>1.e-10)
    return [int(np.flatnonzero(~mask).max(initial=-1))+2 for mask in (test,test&(v>=abs(last)*.5))]
def fixture(cold):
    q=np.zeros((3,13));q[:,3]=1.
    p=np.array([[[.75,0.],[0.,.54]],[[.43+.18,0.],[0.,.27+.32]],[[0.,0.],[.73,.67]]])
    b=body_cpu(q,p) if cold else body_gpu(q,p,'cpu')
    assert abs(b-np.asarray([[100.,50.],[-40.,100.],[-220.,280.]])).max()<1e-9
    ans=[onset(np.asarray(z),cold) for z in ([2.,-1.,.1,.7,1.],[0.,-1.,-2.],[1.,-1.,0.])]
    assert ans==[[3,4],[2,2],[None,None]] and hit(b,cold)==['front',2]
    return [b.tolist(),ans,hit(b,cold)]
def worker(jobs,cold,out):
    tag='FORECAST' if cold else 'MAIN_FORECAST'
    src=sources(tag);result={}
    for j,(n,i,k,L,track) in enumerate(jobs):
        if j%12==0:resource(out)
        q=path(src,i,k,L,cold);p=forward(track,L,cold)
        result[n]=(p,body_cpu(q,p)) if cold else (p,q)
    return result
def forecast(src,out,role,parallel):
    cold=role=='FORECAST'
    fc=load(X/(role+'.json'));base=load(B/(role+'.json'))
    assert not fc['labels_read'] and not base['labels_read']
    verify(fc['arrays']);verify(base['arrays'])
    bd=sources(role)[2];index={};jobs=[];start=0
    for n,(k,f) in sorted(src['tasks'].items()):
        u=fc['records'][n];prev=base['predictions'][n]
        assert prev['ids']==u['ids'] and k==u['k']
        a=index[n]=dict(valid=u['valid'],k=k,ids=u['ids'])
        if not u['valid']:continue
        i=u['i'];L=u['case']['stop'];key=u['index']
        assert base['order'][i]==n and i==len(jobs)
        g=bd[i,:L,:,0];ev=hit(g,cold);warn=first(g<50.,cold)
        assert ev[0]==u['case']['event'] and warn==u['case']['first50']
        a.update(i=i,index=key,start=start,T=L,event=ev,first50=warn,command=u['first_command'])
        jobs.append((n,i,key,L,prev['people']));start+=L
    assert len(jobs)==610 and start==547807
    pairs={n:value for chunk in parallel(out,role,cold,jobs) for n,value in chunk.items()}
    arr=np.empty((start,2,3))
    for j in range(0,len(jobs),24):
        resource(out);group=jobs[j:j+24]
        if not cold:
            y=body_gpu(np.concatenate([pairs[g[0]][1] for g in group]),np.concatenate([pairs[g[0]][0] for g in group]))
        off=0
        for n,i,key,L,_ in group:
            p,v=pairs.pop(n);body=v if cold else y[off:off+L];off+=L
            g=bd[i,:L];mask=g[:,:,1]==0
            assert np.min(body-g[:,:,0])>=-1.e-9 and np.max(abs(body-g[:,:,0])[mask],initial=0.)<=1.e-9
            pos=index[n]['start'];arr[pos:pos+L,:,:2]=p;arr[pos:pos+L,:,2]=body
    return dict(index=index,steps=start,labels_read=False,columns=['person_x_m','person_y_m','body_mm'],
        arrays=save(out,role+'_PACKET',arr))
