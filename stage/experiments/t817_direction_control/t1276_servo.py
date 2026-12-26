"""T1276. Only predictions. No trajectory replay or scoring logs."""
from t1178_control import *
from t1240_response import resource
from t1246_cross import save
import math,queue,numpy as np
from concurrent.futures import ThreadPoolExecutor
P=R/'t1252_scan_clock'
I=R/'t1259_inertia_projection'
D0=R/'t1260_chord_residual'
K=R/'t1268_relative_progress'
W=R/'t1271_drive_impulse'
Y=R/'t1273_clipped_impulse'
A=R/'t1275_axial_travel'
def commands(actions,lim,cold):
    import t1091_r1_exporter as x
    out=[]
    for a in np.asarray(actions,dtype='f4').tolist():
        assert len(a)==2 and max(map(abs,a))<=1.
        speed=1.25*(a[0]+1)**2
        bias=.9*math.tan(math.radians(25.)*a[1])
        ours=np.clip([speed*(1-bias),speed*(1+bias)],-20.,20.)
        raw=x.transform(x.physical(a,lim),lim)[1][2:]
        assert max(abs(ours-raw))<1e-9
        out.append(ours if cold else raw)
    return np.repeat(out,100,axis=0)
def convolution(init,g,r,J,b):
    n=len(g);z=np.zeros((n,2,2,3))
    for j in range(2):
        f=(J[j]-.07)/(J[j]+.002*b[j])
        k=.002/(J[j]+.002*b[j])
        assert abs(f)<1.
        p=f**np.arange(n)
        for i in range(2):
            z[:,i,j,0]=p*f*init[i,j]
            for l,v in enumerate((g,r),1):z[:,i,j,l]=np.convolve(v[:,i,j],p)[:n]*k
    return z
def scan(init,g,r,J,b):
    import torch as t
    k=1./(500*J+b);f=1.-(35+b)*k
    assert t.all(f.abs()<1.)
    z=t.stack((t.zeros_like(g),g,r),-1)*k[:,None,None,:,None]
    z[:,0,:,:,0]=init*f[:,None,:]
    shift=1
    while shift<z.shape[1]:
        z[:,shift:]=z[:,shift:]+z[:,:-shift]*f[:,None,None,:,None]
        f=f*f;shift*=2
    return z
def fixture():
    import torch as t
    ans=[]
    for i in range(4):
        init=np.zeros((2,2));g=np.zeros((140,2,2));r=g.copy()
        if i==1:init[0,0]=.5
        if i==2:g[1,1,1]=1.25
        if i==3:r[99,0,1]=-.75
        J=np.array([.05,.06]);b=np.array([.01,.01])
        a=convolution(init,g,r,J,b)
        z=scan(*[t.from_numpy(x[None]) for x in (init,g,r,J,b)])[0].numpy()
        d=a.sum(3);before=np.concatenate((init[None],d[:-1]))
        assert np.max(abs(a-z))<=1e-9 and np.max(abs(500*J*(d-before)+b*d+35*before-g-r))<=1e-9
        assert not np.any(np.delete(a,max(0,i-1),axis=-1))
        ans.append((a.sum((0,1,2))*.24).tolist())
    return ans
def cpu(job):
    q,w,y,ctrl,J,b,base,offset,angle,s,goal=job
    # Relative rotations in mm are added to I before differencing.
    v=np.stack([np.diff(120*q+np.vstack([np.zeros(2),z]),axis=0)/.24 for z in (np.zeros_like(y),w,y)],axis=1)
    prev=v[99:-1];post=v[100:]
    raw=35*(ctrl[100:,None]-prev);drive=raw.clip(-120.,120.)
    def diff(a):return a[:,2:]-a[:,:2]
    u=diff(prev);d=diff(post)
    g=diff(drive-raw);r=500*J*(d-u)+b*d-diff(drive)
    z=convolution(u[0],g,r,J,b)
    assert np.max(abs(z.sum(-1)-d))<=1e-9
    parts=np.zeros((len(w),12));parts[100:]=(.24*z.cumsum(0)).reshape(len(z),12)
    a,h,c,l=base[:-1,3:7].T
    axis=(1-2*(c*c+l*l))+2j*(a*l+h*c);axis=axis/abs(axis)
    axis*=np.exp(.001j*np.r_[0.,angle[:-1]])
    delta=np.zeros(len(w),dtype=complex)
    delta[100:]=np.cumsum(-.24*z[:,0,:,1].mean(1)*axis[100:])
    change=offset[:,0]+1j*offset[:,1]+delta
    pos=base[:,0]+1j*base[:,1]+np.r_[0.,change*.001]
    reward=80*np.clip(-np.diff(abs(complex(*goal)-pos)),-.02,.02)*s
    return np.column_stack([parts,change.real,change.imag,reward]),(abs(raw)>=120).sum(0).tolist(),v[0,1:].tolist()
def gpu(batch):
    import torch as t
    def cast(col):return t.as_tensor(np.stack(col),dtype=t.float64,device='cuda')
    q,w,y,ctrl,J,b,base,offset,angle,s,goal=map(cast,zip(*batch))
    wh=t.stack((t.zeros_like(w),w,y),2)
    v=q.diff(dim=1)[:,:,None]*500.+t.diff(wh,dim=1,prepend=t.zeros_like(wh[:,:1]))/.24
    d=v[:,:,2:]-v[:,:,:2];before=d[:,99:-1];after=d[:,100:]
    raw=35*ctrl[:,100:,None]-35*v[:,99:-1]
    force=raw.clamp(-120,120)
    gap=force[:,:,2:]-force[:,:,:2]
    g=gap+35*before
    r=(500*J+b)[:,None,None]*after-500*J[:,None,None]*before-gap
    z=scan(before[:,0],g,r,J,b)
    assert (z.sum(-1)-after).abs().max().item()<=1e-9
    parts=t.zeros((*s.shape,12),device='cuda',dtype=t.float64)
    parts[:,100:]=(z.cumsum(1)*.24).flatten(2)
    a,h,c,l=base[:,:-1,3:7].unbind(-1)
    yaw=t.atan2(2*(a*l+h*c),1-2*(c*c+l*l))
    yaw[:,1:]+=angle[:,:-1]*.001
    u=t.stack([yaw.cos(),yaw.sin()],-1)
    gap=parts[:,:,[1,4]].mean(2,keepdim=True)
    change=offset-(gap.diff(dim=1,prepend=gap[:,:1])*u).cumsum(1)
    pos=base[:,:,:2].clone();pos[:,1:]+=change/1000
    dist=(pos-goal[:,None]).norm(dim=2)
    reward=(dist[:,:-1]-dist[:,1:]).clamp(-.02,.02)*(80*s)
    return list(zip(t.cat((parts,change,reward[:,:,None]),2).cpu().numpy(),(raw.abs()>=120).sum(1).tolist(),v[:,0,1:].tolist()))
def pre(src,out,tag):
    import mujoco as mj
    from t1178_engine import vehicle
    from t1184_wheel import wheel_contract
    m,lim=vehicle();wheel_contract(m)
    assert not (m.opt.disableflags & int(mj.mjtDisableBit.mjDSBL_EULERDAMP))
    assert np.all(m.actuator_gainprm[2:4,0]==35.) and np.all(m.actuator_gear[2:4,0]==1.)
    assert np.all(m.actuator_ctrlrange[2:4]==[-20.,20.])
    cold=tag=='FORECAST';files={};meta=[]
    for folder in (P,I,D0,K,W,Y,A):
        path=folder/(tag+'.json');u=load(path);assert not u['labels_read']
        files[rel(path)]=sha(path);files.update(u.get('arrays',{}));meta.append(u)
    verify(files)
    p,i,d,k,w,y,a=[u.get('data',u) for u in meta]
    def arr(folder,suffix):
        path=folder/(tag+suffix+'.npy');assert rel(path) in files
        return np.load(path,mmap_mode='r',allow_pickle=False)
    it,dt,wt,yt,at=[arr(f,s) for f,s in [(I,'_TRACE'),(D0,'_TRACE'),(W,'_DELTA'),(Y,'_DELTA'),(A,'_DELTA')]]
    assert len(it)==len(dt)==len(wt)==len(yt)==len(at)==738400
    names=sorted(a['arms']);assert len(names)==610 and set(names)==set(y['arms'])==set(w['arms'])
    pos=0;arms={};buf=np.empty((len(it),15))
    for n in names:
        h=i['records'][n];j=p['records'][n]
        assert h['ids']==j['ids']==d['records'][n]['ids']
        assert pos==h['start']==d['records'][n]['start']==w['arms'][n]['start']==y['arms'][n]['start']==a['arms'][n]['start']
        assert h['length']==100*len(j['actions'])==100*(18-src['tasks'][n][0])
        J=np.asarray(y['arms'][n]['history'][-1]['rotor'])
        for z in y['arms'][n]['history']+w['arms'][n]['history']:
            assert np.max(abs(J-z['rotor']))<1e-9 and np.max(abs(m.dof_damping[10:12]-z['damping']))<1e-9
        arms[n]=dict(length=h['length'],start=pos,J=J.tolist());pos+=h['length']
    assert pos==738400
    def span(n):
        h=arms[n];return slice(h['start'],h['start']+h['length'])
    def raw(n):
        sl=span(n)
        q=np.vstack((it[sl,11:13],i['records'][n]['last'][11:13]))
        path=np.vstack((dt[sl,:7],d['records'][n]['last'][:7]))
        c=commands(p['records'][n]['actions'],lim,cold)
        return q,wt[sl,:2],yt[sl,:2],c,np.asarray(arms[n]['J']),m.dof_damping[10:12],path,at[sl,5:7],yt[sl,4],at[sl,0],np.asarray(k['arms'][n]['goal'])/1000
    cores=queue.SimpleQueue()
    for j in [8,9,10,11,12,13,15,24,25,26,27,28,29,31]:cores.put(j)
    def bind():os.sched_setaffinity(0,{cores.get()})
    with ThreadPoolExecutor(14,initializer=bind) as pool:
        for length in (1200,1300):
            keys=[n for n in names if arms[n]['length']==length]
            for j in range(0,len(keys),48):
                resource(out);ns=keys[j:j+48]
                result=pool.map(lambda n:cpu(raw(n)),ns) if cold else gpu([raw(n) for n in ns])
                for n,(z,sat,post) in zip(ns,result,strict=True):
                    sl=span(n);buf[sl]=z
                    u=yt[sl,:2];v=wt[sl,:2]
                    check=np.stack((u-u[99],(u-v)-(u-v)[99]),1)
                    sums=z[:,:12].reshape(length,2,2,3).sum(-1)
                    err=float(np.max(abs(sums[100:]-check[100:])))
                    assert err<=1e-9 and not z[:100,:12].any()
                    assert np.max(abs(z[:100,12:]-at[sl,:][:100,[5,6,7]]))<=1e-9
                    pre=[base['arms'][n]['state'][10:12] for base in (w,y)]
                    q1=it[sl,11:13];first=500*(q1[1]-q1[0])
                    assert np.max(abs(.24*(np.asarray(post)-first)-[v[0],u[0]]))<1e-9
                    end=yt[sl][99::100,:7].copy()
                    end[:,:2]-=z[99::100][:,[1,4]];end[:,2:4]=z[99::100,12:14]
                    ten=a['arms'][n]['ten'].copy();ten[0]=math.fsum(z[:,14]) if cold else float(z[:,14].sum())
                    arms[n].update(ten=ten,G=math.fsum(ten),endpoints=end.tolist(),sat=sat,closure=err,
                      parts=z[99::100,:12].tolist(),pre_WY=pre,post_WY=post)
    groups={}
    for field,rows in a['groups'].items():
        g=groups[field]={}
        for key,orig in rows.items():
            ns=orig['names'];r=g[key]=dict(names=ns,valid=orig['valid'])
            if not orig['valid']:continue
            if cold:
                co=[-1,1] if len(ns)==2 else [1,-1,-1,1]
                def contrast(v):return [math.fsum(i*j for i,j in zip(co,col)) for col in zip(*v,strict=True)]
                ten=contrast([arms[n]['ten'] for n in ns])
                parts=[contrast(row) for row in zip(*(arms[n]['parts'] for n in ns),strict=True)]
            else:
                def contrast(v):
                    m=np.array(v);return (m[1]-m[0] if len(m)==2 else (m[3]-m[2])-(m[1]-m[0])).tolist()
                parts=contrast([arms[n]['parts'] for n in ns]);ten=contrast([arms[n]['ten'] for n in ns])
            assert np.max(abs(np.subtract(ten[1:],orig['ten'][1:])))<1e-9
            assert abs(math.fsum(ten)-orig['A']+orig['ten'][0]-ten[0])<1e-9
            r.update(A=orig['A'],N=math.fsum(ten),ten=ten,parts=parts)
    return dict(data=dict(arms=arms,groups=groups),inputs=files,arrays=save(out,tag+'_DELTA',buf),
      columns='I_left I_right W_left W_right each [init,limit,remainder] cumulative Y-reference mm since step 100, N_minus_D_xy_mm, N_weighted_progress',
      sat_order='I W Y, left right, steps 101 through end',labels_read=False,forecast_steps=pos,internal_steps=0)
