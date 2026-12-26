"""T1279. Only sealed predictions. Planar ray costs and survival accounting."""
from t1178_control import *
from t1240_response import resource
from t1243_geometry import forward
from t1251_rays import cold_rays,tensor_rays
from t1246_cross import save
from concurrent.futures import ThreadPoolExecutor
import numpy as np,math,itertools,queue
D0=R/'t1260_chord_residual'
B=R/'t1245_history_slip'
E0=R/'t1262_survival_clock'
F=R/'t1264_motion_return'
H=R/'t1265_carry_near'
A=R/'t1275_axial_travel'
U=R/'t1277_front_constraint'
C0=R/'t1278_same_pose_near'
def split(off,cold):
    v=np.r_[0.,off]
    a=v[100*(np.arange(len(off))//100)] if cold else np.repeat(v[:-1:100],100)
    return a,off-a
def shares(z,s,X,cold):
    if cold:
        gap=np.zeros(len(z))
        for order in itertools.permutations(range(3)):
            mask=sum(1<<(i-1) for i in order[:order.index(0)])
            gap+=z[:,2*mask]-z[:,2*mask+1]
        gap*=s/6.
    else:
        import torch as T
        v=T.tensor(z,dtype=T.float64,device='cuda')
        gap=s*((v[:,::2]-v[:,1::2])@v.new_tensor([2.,1.,1.,2.])/6.).cpu().numpy()
    return (X+gap)/2,(X-gap)/2
def fixture():
    for cold in (True,False):
        a,l=split(np.arange(1.,201.),cold)
        assert (a[99],l[99],a[100],l[100])==(0,100,100,1)
        a,l=split(np.full(200,.5),cold)
        assert np.all(a[:100]==0) and np.all(l[100:]==0)
    # unanimity game a*l*y. Both singleton rays vanish, outer X=1/2.
    x=np.array([.5]);s=np.ones(1)
    u,v=shares(np.zeros((1,8)),s,x,True)
    assert u.item()==v.item()==.25
    z=np.arange(8.)[None,:];i,j=shares(z,s,x,True)
    m,n=shares(z[:,np.arange(8)^1],s,x,True)
    assert i.item()==n.item() and j.item()==m.item()
    return [[100,101],[.5,0.],[u.item(),v.item()],[i.item(),j.item(),m.item(),n.item()]]
def compute(raw,cold):
    path,u,people,c0=raw
    L=len(u);q=path[1:];p=forward(people,L,cold);s=c0[:,0]
    off=u[:,2]*.001;a,l=split(off,cold)
    w,x,y,z=q[:,3:7].T
    if cold:
        heading=np.angle(1-2*(y*y+z*z)+2j*(w*z+x*y))+.001*u[:,4]
        masks=[]
        for j in range(8):
            t=q.copy()
            t[:,0]+=l if j&1 else a
            if j&2:t[:,1]+=u[:,3]/1000
            if j&4:
                t[:,3]=np.cos(heading/2);t[:,4:6]=0.;t[:,6]=np.sin(heading/2)
            masks.append(cold_rays(t,p)[:,1])
        rays=np.stack(masks,1)
    else:
        flags=np.arange(8)[None,:]
        t=np.repeat(q[:,None,:],8,axis=1)
        t[:,:,0]+=np.where(flags&1,l[:,None],a[:,None])
        t[:,:,1]+=u[:,3,None]*.001*((flags>>1)&1)
        b=u[:,4]/2000.;cc=np.cos(b);ll=np.sin(b)
        t[:,4:,3:7]=np.column_stack([cc*w-ll*z,cc*x-ll*y,cc*y+ll*x,cc*z+ll*w])[:,None,:]
        heading=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))+2*b
        rays=tensor_rays(t.reshape(-1,13),np.repeat(p,8,axis=0))[:,1].reshape(L,8)
    ac,al=shares(rays,s,c0[:,6],cold)
    ux=q[:,0]+off;uy=q[:,1]+.001*u[:,3]
    assert np.max(abs(q[:,0]+a+l-ux))<1e-12
    assert np.max(abs(np.cumsum(np.diff(path[:,0])+np.diff(np.r_[0.,off]))+path[0,0]-ux))<1e-9
    assert np.max(abs(ac+al-c0[:,6]))<1e-9
    assert np.max(abs(ac+al+c0[:,5]+c0[:,7]+c0[:,8]-c0[:,4]+c0[:,3]))<1e-9
    r=rays[:,7]
    return np.column_stack([ux,uy,heading,a*1000,l*1000,ac,al,r,s*r,s*r-c0[:,4]])
def pre(src,out,tag):
    cold=tag=='FORECAST';meta=[];files={}
    for base in (D0,B,U,C0):
        p=base/(tag+'.json');z=load(p)
        assert not z['labels_read'];files[rel(p)]=sha(p);files.update(z.get('arrays',{}));meta.append(z.get('data',z))
    verify(files);d,b,un,c=meta
    def arr(folder,suffix):
        path=folder/(tag+suffix+'.npy');assert rel(path) in files
        return np.load(path,mmap_mode='r',allow_pickle=False)
    dt,ut,ct=arr(D0,'_TRACE'),arr(U,'_DELTA'),arr(C0,'_DELTA')
    assert len(dt)==len(ut)==len(ct)==738400
    names=sorted(un['arms']);arms={};pos=0;buf=np.empty((len(dt),10))
    for n in names:
        dr=d['records'][n];v=un['arms'][n]
        assert dr['ids']==b['predictions'][n]['ids']
        assert dr['start']==pos==v['start']==c['arms'][n]['start']
        assert dr['length']==v['length']==100*(18-src['tasks'][n][0])
        arms[n]=dict(start=pos,length=v['length']);pos+=v['length']
    assert pos==738400 and len(names)==610
    def span(n):
        r=arms[n];return slice(r['start'],r['start']+r['length'])
    def raw(n):
        sl=span(n)
        path=np.vstack([dt[sl,:13],d['records'][n]['last'][:13]])
        return path,ut[sl],b['predictions'][n]['people'],ct[sl]
    slots=queue.SimpleQueue()
    for j in [8,9,10,11,12,13,15,24,25,26,27,28,29,31]:slots.put(j)
    def bind():os.sched_setaffinity(0,{slots.get()})
    with ThreadPoolExecutor(14,initializer=bind) as pool:
        for j in range(0,len(names),28):
            resource(out);ns=names[j:j+28]
            vals=pool.map(lambda n:compute(raw(n),True),ns) if cold else (compute(raw(n),False) for n in ns)
            for n,z in zip(ns,vals,strict=True):
                buf[span(n)]=z;orig=c['arms'][n];ten=list(orig['ten'])
                assert abs(np.sum(ct[span(n),4])-ten[6])<1e-9
                ten[6]=math.fsum(z[:,8]) if cold else float(z[:,8].sum())
                arms[n].update(ten=ten,G=math.fsum(ten),C=orig['G'])
    groups={}
    for field,prior in c['groups'].items():
        g=groups[field]={}
        for k,v in prior.items():
            ns=v['names'];w=g[k]=dict(names=ns,valid=v['valid'])
            if not v['valid']:continue
            rows=[arms[n]['ten'] for n in ns]
            if cold:
                co=[-1,1] if len(ns)==2 else [1,-1,-1,1]
                ten=[math.fsum(u*z for u,z in zip(col,co)) for col in zip(*rows)]
            else:
                q=np.array(rows);ten=(q[1]-q[0] if len(q)==2 else (q[3]-q[2])-(q[1]-q[0])).tolist()
            assert abs(math.fsum(ten)-v['C']-ten[6]+v['ten'][6])<1e-9
            w.update(ten=ten,R=math.fsum(ten),C=v['C'])
    return dict(inputs=files,arrays=save(out,tag+'_DELTA',buf),data=dict(arms=arms,groups=groups),
        columns='Ux_m Uy_m yaw_rad carry_mm local_mm attr_carry attr_local R_raw R_weighted R_minus_C',forecast_steps=pos,labels_read=False,internal_steps=0)
