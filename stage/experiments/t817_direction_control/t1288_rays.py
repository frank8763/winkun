"""Projected moving-person returns. Separate complex CPU and Cartesian GPU kernels."""
from t1178_control import *
from t1240_response import resource
from t1246_cross import save
from t1243_geometry import yaw
import numpy as np, math, itertools
from concurrent.futures import ThreadPoolExecutor
from queue import SimpleQueue
Q=R/'t1286_drive_increments'
V=R/'t1287_drive_attribution'
B=R/'t1245_history_slip'
I=R/'t1259_inertia_projection'
AZ=np.linspace(-.75*math.pi,.75*math.pi,48,dtype='f4').astype(float)
def returns_cpu(along,cross):
    h=.22**2-cross**2
    half=np.sqrt(h.clip(0))
    lo=along-half;hi=along+half
    d=np.where(h<0,6.,np.where(lo>=0,lo,np.where(hi>=0,hi,6.))).clip(max=6.)
    return d,np.where(d>=6,0,np.where(lo<0,2,1))
def returns_gpu(t,a,c):
    ok=c.abs()<=.22
    s=((.22-c.abs())*(.22+c.abs())).clamp_min(0).sqrt()
    enter=(a>=s)&ok;leave=(~enter)&ok&(a>=-s)
    v=t.where(enter,a-s,t.where(leave,a+s,6.)).clamp_max(6.)
    return v,t.where(v==6.,0,t.where(enter,1,2))
def fixture():
    import torch as t
    u=np.array([[1.,0.,.78,1],[0.,0.,.22,2],[1.,.22,1.,1],[1.,.23,6.,0],[-1.,0.,6.,0],[7.,0.,6.,0]])
    x,y=returns_cpu(*u[:,:2].T);a,b=returns_gpu(t,*t.tensor(u[:,:2]).unbind(1))
    assert max(abs(x-u[:,2]).max(),abs(a.numpy()-u[:,2]).max())<1e-12
    assert np.array_equal(y,u[:,3]) and np.array_equal(b.numpy(),y)
    return u.tolist()
def engine(x,cold):
    if cold:
        z=(x[:,3::2]+1j*x[:,4::2]-(x[:,0]+1j*x[:,1])[:,None])*np.exp(-1j*x[:,2:3])-.48
        polar=z[:,:,None]*np.exp(-1j*AZ)
        d,c=returns_cpu(polar.real,polar.imag)
        return np.concatenate((d,c),axis=1).reshape(len(x),-1)
    import torch as t
    X=t.as_tensor(x,device='cuda',dtype=t.float64)
    dx=X[:,3::2]-X[:,0:1];dy=X[:,4::2]-X[:,1:2]
    s=X[:,2:3].sin();co=X[:,2:3].cos()
    f=(dx*co+dy*s-.48).unsqueeze(2);l=(dy*co-dx*s).unsqueeze(2)
    ang=t.as_tensor(AZ,device='cuda',dtype=t.float64);u=ang.cos();w=ang.sin()
    d,c=returns_gpu(t,f*u+l*w,l*u-f*w)
    return t.cat([d,c],1).reshape(len(x),-1).cpu().numpy()
def forecast(out,tag,src):
    cold=tag=='FORECAST';refs=[];files={}
    for folder in [Q,V,I,B]:
        p=folder/(tag+'.json');x=load(p);assert not x['labels_read']
        files[rel(p)]=sha(p);files.update(x['arrays']);refs.append(x)
    verify(files);q,v,i,b=refs;q=q['data'];v=v['data']
    def read(home,suffix):
        return np.load(home/(tag+suffix+'.npy'),mmap_mode='r',allow_pickle=False)
    ref=read(I,'_TRACE');delta=read(Q,'_DRIVE');new=read(V,'_DRIVE')
    names=sorted(v['arms']);assert len(names)==610 and v['arms'].keys()==q['arms'].keys()
    def one(n):
        k,folder=src['tasks'][n];w=q['arms'][n];old=i['records'][n];pred=b['predictions'][n]
        assert old['valid'] and old['ids']==w['ids']==pred['ids']==v['arms'][n]['ids']
        s=w['start'];L=w['length'];assert s==old['start']==v['arms'][n]['start'] and L==100*(18-k)
        idx=np.arange(100,L,100);a=ref[s+idx,:7];d=delta[s+idx-1];h=new[s+idx-1]
        if cold:
            u,j,t,r=a[:,3:7].T
            pose=np.column_stack([a[:,0]+d[:,14],a[:,1]+d[:,15],np.angle(1-2*(t*t+r*r)+2j*(u*r+j*t))+d[:,16]])
            p=np.stack([np.r_[x,y]+idx[:,None]*.002*np.r_[dx,dy] for x,y,dx,dy in pred['people']],1).reshape(-1,4)
            z=complex(*w['goal'])-h[:,0]-1j*h[:,1]
            cand=np.column_stack((z.real,z.imag,h[:,2]))
        else:
            pose=np.column_stack([a[:,:2],yaw(a)])+d[:,14:17]
            u=np.array(pred['people']);p=(u[None,:,:2]+idx[:,None,None]/500*u[None,:,2:]).reshape(-1,4)
            cand=np.column_stack((np.asarray(w['goal'])-h[:,:2],h[:,2]))
        return np.column_stack((pose,p)),np.column_stack((cand,p))
    cores=SimpleQueue()
    for c in [8,9,10,11,12,13,15,24,25,26,27,28,29,31]:cores.put(c)
    def bind():os.sched_setaffinity(0,{cores.get()})
    with ThreadPoolExecutor(14,initializer=bind) as pool:
        units=[]
        for j in range(0,len(names),84):
            resource(out);units.extend(pool.map(one,names[j:j+84]))
    z=[np.concatenate(x) for x in zip(*units)]
    arms={};pos=0
    for n,(a,c) in zip(names,units,strict=True):
        arms[n]=[pos,len(a)];pos+=len(a)
    assert pos==6774
    resource(out)
    buf=np.column_stack([np.column_stack([x,engine(x,cold)]) for x in z])
    assert buf.shape==(6774,398)
    focus={code:[x['name'],x['beat'],x['trace'][-1]['packet'][:48]] for code,x in v['traces'].items()}
    return dict(data=dict(arms=arms,focus=focus,columns='two blocks Q then V of [car x y yaw, p0 x y, p1 x y, 48 distances per person, 48 codes per person 0 none 1 entry 2 exit]'),
      arrays=save(out,tag+'_RAYS',buf),inputs=files,labels_read=False,frames=pos)
def split(x):
    z=x[:,7:].reshape(-1,4,48);d=z[:,:2].min(1)
    idx=z[:,:2].argmin(1);r=np.where(d<6.,idx,-1)
    k=np.take_along_axis(z[:,2:],idx[:,None],axis=1)[:,0]
    return d,r,k
def margins(a,b,person,j,cold):
    if cold:
        rows=[]
        for code in range(16):
            x,y,t,p=[(b if code&(1<<n) else a)[ix] for n,ix in enumerate([0,1,2,slice(3+2*person,5+2*person)])]
            z=(complex(*p)-complex(x,y))*np.exp(-1j*t)-.48
            u=z*np.exp(-1j*AZ[j]);d=abs(u-min(6.,max(u.real,0.)))-.22
            rows.append([d,abs(z)-.22,u.real,abs(u.imag)-.22,z.real,z.imag])
        g=np.array(rows);shares=np.zeros(4)
        for perm in itertools.permutations(range(4)):
            i=0
            for k in perm:
                h=i|(1<<k);shares[k]+=g[h,0]-g[i,0];i=h
        shares/=24
    else:
        w=np.array([[((m>>k)&1) for k in (0,1,2,3,3)] for m in range(16)])
        pos=[0,1,2,3+2*person,4+2*person];p=np.where(w,b[pos],a[pos])
        co=np.cos(p[:,2]);s=np.sin(p[:,2]);d=p[:,3:5]-p[:,:2]
        x=d[:,0]*co+d[:,1]*s-.48;y=d[:,1]*co-d[:,0]*s
        u=x*math.cos(AZ[j])+y*math.sin(AZ[j]);v=y*math.cos(AZ[j])-x*math.sin(AZ[j])
        g=np.column_stack([np.hypot(u-u.clip(0,6),v)-.22,np.hypot(x,y)-.22,u,abs(v)-.22,x,y])
        shares=[math.fsum((g[m|(1<<k),0]-g[m,0])/(4*math.comb(3,m.bit_count())) for m in range(16) if not m&(1<<k)) for k in range(4)]
    assert abs(sum(shares)-(g[-1,0]-g[0,0]))<=1e-9
    return g[0],g[-1],list(map(float,shares))
