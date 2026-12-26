"""T1282. Continuous history-driven position correction. Whitelisted predictions only."""
from t1178_control import *
from t1240_response import extract,resource
from t1243_geometry import forward
from t1251_rays import cold_rays,tensor_rays
from t1246_cross import save
from concurrent.futures import ThreadPoolExecutor
import math,queue,numpy as np
D0=R/'t1260_chord_residual'
B=R/'t1245_history_slip'
P=R/'t1252_scan_clock'
U=R/'t1277_front_constraint'
C0=R/'t1278_same_pose_near'
R0=R/'t1279_carry_contrast'
COL='U_mm O_mm add_mm x_m y_m yaw_rad survival P_raw near_raw P near U_P C_near R_near dx_mm dy_mm'
RAD='D L V W rho g gamma radial_change axial_change'
def solve_cold(s,f):
    eye=np.eye(len(s));h=eye+np.eye(len(s),k=-1)
    matrix=np.vstack([np.eye(2*len(s)),np.hstack([h,eye])])
    rhs=np.r_[s,f,np.zeros_like(s)]
    q,r=np.linalg.qr(matrix,mode='reduced')
    z,y=np.split(np.linalg.solve(r,q.T@rhs),2)
    v=np.r_[0.,z[:-1]]
    assert np.max(abs(matrix.T@(matrix@np.r_[z,y]-rhs)))<1e-10
    j=np.arange(1.,101.);w=j*(100-j);w/=math.fsum(w)
    inc=.02*(v[:,None]+(z-v)[:,None]*(j/100.))+(y-.01*(z-v))[:,None]*w
    return np.column_stack([s,f,z,y,v+z+y]),inc.ravel()
def solve_main(s,f):
    import torch as t
    m=s.size(1);eye=t.eye(m,dtype=s.dtype,device=s.device)
    h=eye+t.diag(s.new_ones(m-1),diagonal=-1)
    # One SPD matrix per horizon, all arms as simultaneous RHS.
    A=2*eye+h.T@h
    rhs=2*s-f@h
    diag=[A[0,0]];b=[rhs[:,0]]
    for i in range(1,m):
        mult=A[i,i-1]/diag[-1]
        diag.append(A[i,i]-mult*A[i-1,i]);b.append(rhs[:,i]-mult*b[-1])
    back=[b[-1]/diag[-1]]
    for i in range(m-2,-1,-1):back.append((b[i]-A[i,i+1]*back[-1])/diag[i])
    z=t.stack(back[::-1],1)
    assert (z@A-rhs).abs().max().item()<1e-10
    v=t.cat((z.new_zeros(len(z),1),z[:,:-1]),1)
    y=(f-z-v)*.5
    j=t.arange(1,101,device=s.device,dtype=s.dtype);w=j*(100-j);w=w/w.sum()
    base=(v[...,None]*(100-j)+z[...,None]*j)*.0002
    add=base+(y-.01*(z-v))[...,None]*w
    return t.stack([s,f,z,y,z+v+y],-1),add.flatten(start_dim=1)
def fixture():
    import torch as t
    z=np.array([.8,-.4,.7]);f=np.array([-.8,-.4,-.3])
    s=np.vstack([z*0,z,[1.,0.,0.],[-1.,0.,0.]])
    a=np.vstack([z*0,f,z*0,z*0])
    data=[solve_cold(*row) for row in zip(s,a,strict=True)]
    pred,inc=[np.stack(x) for x in zip(*data)]
    p1,i1=solve_main(t.tensor(s),t.tensor(a))
    assert np.max(abs(pred-p1.numpy()))<1e-10 and np.max(abs(inc-i1.numpy()))<1e-10
    assert np.max(abs(inc[0]))==0 and np.max(abs(pred[1,:,4]))<1e-10
    assert abs(pred[2,1,2])>0 and np.max(abs(inc[2]+inc[3]))<1e-10
    assert np.max(abs(inc.reshape(4,3,100).sum(-1)-pred[:,:,4]))<1e-10 and np.max(abs(inc[:,99::100]-.02*pred[:,:,2]))<1e-10
    return pred.tolist()
def cpu(job):
    past,path,people,goal,s,f=job
    x,y,theta=path.T
    z=np.r_[0j,x+1j*y];h=np.exp(1j*np.r_[0.,theta]);dz=np.diff(z)
    axial=(dz*h[:-1].conj()).real*1000
    pred,inc=solve_cold(s,f)
    change=np.cumsum(inc*h[:-1]);new=z.copy();new[1:]+=.001*change
    actual=np.diff(new)*h[:-1].conj()*1000
    assert np.max(abs(actual.real-axial-inc))<1e-9
    q=np.zeros((len(theta),13));q[:,0]=new[1:].real;q[:,1]=new[1:].imag
    q[:,3]=np.cos(.5*theta);q[:,6]=np.sin(.5*theta)
    p=-80*np.diff(abs(complex(*goal)-new)).clip(-.02,.02)
    n=cold_rays(q,forward(people,len(theta),True))[:,1]
    return np.stack([axial,actual.real,inc,q[:,0],q[:,1],theta,p,n,change.real,change.imag],1),pred
def gpu(jobs):
    import torch as t
    def cast(a):return t.as_tensor(np.stack(a),device='cuda',dtype=t.float64)
    past,path,people,goal,s,f=map(cast,zip(*jobs))
    b,L,_=path.shape
    base=t.cat((path.new_zeros((b,1,3)),path),1);theta=base[:,:,2]
    fwd=t.stack([theta.cos(),theta.sin()],-1)
    dz=base[:,:,:2].diff(dim=1)
    axial=1000.*(dz*fwd[:,:-1]).sum(-1)
    pred,inc=solve_main(s,f)
    newstep=dz+.001*inc.unsqueeze(-1)*fwd[:,:-1]
    xy=newstep.cumsum(1)
    disp=(xy-path[:,:,:2])*1000.
    corrected=1000.*(newstep*fwd[:,:-1]).sum(-1)
    assert (corrected-axial-inc).abs().max().item()<1e-9
    dist=(goal[:,None,:]-t.cat((base[:,:1,:2],xy),1)).norm(dim=-1)
    pay=(dist[:,:-1]-dist[:,1:]).clamp(-.02,.02)*80
    q=path.new_zeros((b,L,13));q[:,:,:2]=xy;q[:,:,3]=(.5*path[:,:,2]).cos();q[:,:,6]=(.5*path[:,:,2]).sin()
    centers=people[:,None,:,:2]+people[:,None,:,2:]*t.arange(1,L+1,device='cuda',dtype=t.float64)[None,:,None,None]*.002
    # Bound the intermediate beam tensor by sharing one allocation per sub-batch.
    nr=tensor_rays(q.reshape(-1,13),centers.reshape(-1,2,2))[:,1].reshape(b,L)
    val=t.stack((axial,corrected,inc,xy[:,:,0],xy[:,:,1],path[:,:,2],pay,t.as_tensor(nr,device='cuda'),disp[:,:,0],disp[:,:,1]),-1)
    return list(zip(val.cpu().numpy(),pred.cpu().numpy(),strict=True))
def pre(src,out,tag):
    cold=tag=='FORECAST';files={};meta=[]
    for base in (D0,B,P,U,C0,R0):
        f=base/(tag+'.json');obj=load(f);assert not obj['labels_read']
        files[rel(f)]=sha(f);files.update(obj.get('arrays',{}));meta.append(obj.get('data',obj))
    for base in (R/('t1280_history_flow' if cold else 't1280a_ray_continuation'),R/'t1281_radial_increment'):
        f=base/(tag+'.json');obj=load(f);assert obj['labels_read'] is False
        files[rel(f)]=sha(f);meta.append(obj['data'])
    verify(files);d,b,p,u,c,r,s0,t0=meta
    def arr(base,suffix='_DELTA'):
        f=base/(tag+suffix+'.npy');assert rel(f) in files
        return np.load(f,mmap_mode='r',allow_pickle=False)
    dt,ut,ct,rt=arr(D0,'_TRACE'),arr(U),arr(C0),arr(R0)
    arms={};names=sorted(r['arms']);buf=np.empty((738400,16));pos=0
    for n in names:
        k,folder=src['tasks'][n];o=d['records'][n]
        assert o['ids']==p['records'][n]['ids']==b['predictions'][n]['ids']
        assert o['start']==pos and all(m['arms'][n]['start']==pos for m in (u,c,r))
        assert o['length']==100*(18-k)
        arms[n]=dict(start=pos,length=o['length'],ids=o['ids'],k=k)
        pos+=o['length'];f=ROOT/folder/'decisions.jsonl';files[rel(f)]=sha(f)
    assert len(arms)==610 and pos==738400
    def span(n):
        w=arms[n];return slice(w['start'],w['start']+w['length'])
    def read(n):
        k,folder=src['tasks'][n];sl=span(n)
        with (ROOT/folder/'decisions.jsonl').open('rb') as fd:seq,act,ids=extract(fd,k,cold)
        actions=p['records'][n]['actions']
        assert arms[n]['ids']==ids and len(actions)==18-k and actions[0]==act.astype('f4').tolist()
        assert np.max(abs(seq[:,112]-1+np.arange(k-5,k+1)/18))<3e-7
        past=seq[:,[48,50,49,53,54]]*[10.,1.,1.,1.,1.]
        assert np.all(past[:,0]<20) and np.max(abs(past[:,3:]))<2
        sv=s0['arms'][n];tv=t0['arms'][n]
        assert ids==sv['ids']==tv['ids'] and sv['k']==tv['k']==k
        assert np.array_equal(tv['goal'],10*seq[-1,51:53]) and np.array_equal(tv['velocity'],past[-1,3:])
        speed=100*np.asarray(sv['innovation']);internal=1000*np.asarray(tv['radial'])[:,8]
        assert speed.shape==internal.shape==(18-k,)
        return past,rt[sl,:3],np.asarray(b['predictions'][n]['people']),10*seq[-1,51:53],speed,internal
    cores=queue.SimpleQueue()
    for j in [8,9,10,11,12,13,15,24,25,26,27,28,29,31]:cores.put(j)
    def bind():os.sched_setaffinity(0,{cores.get()})
    with ThreadPoolExecutor(14,initializer=bind) as pool:
        for length in (1200,1300):
            keys=[n for n in names if arms[n]['length']==length]
            step=28 if cold else 12
            for j in range(0,len(keys),step):
                resource(out);ns=keys[j:j+step]
                jobs=list(pool.map(read,ns))
                vals=pool.map(cpu,jobs) if cold else gpu(jobs)
                for n,job,(v,pred) in zip(ns,jobs,vals,strict=True):
                    sl=span(n);s=ct[sl,0]
                    assert np.max(abs(v[:,2].reshape(-1,100).sum(1)-pred[:,4]))<1e-9
                    assert np.max(abs(v[99::100,2]-.02*pred[:,2]))<1e-9
                    z=buf[sl];z[:,:6]=v[:,:6];z[:,6]=s;z[:,7:9]=v[:,6:8]
                    z[:,9:11]=s[:,None]*v[:,6:8];z[:,11]=s*ct[sl,1];z[:,12]=ct[sl,4];z[:,13]=rt[sl,8];z[:,14:]=v[:,8:]
                    assert np.max(abs(z[:,11]-ut[sl,7]))<1e-9
                    t=r['arms'][n]['ten'].copy()
                    assert max(abs(sum(z[:,11])-t[0]),abs(sum(z[:,13])-t[6]))<1e-9
                    t[0],t[6]=[math.fsum(z[:,i]) if cold else float(z[:,i].sum()) for i in (9,10)]
                    arms[n].update(ten=t,G=math.fsum(t),joint_mm=pred.tolist(),radial=t0['arms'][n]['radial'],goal=job[3].tolist(),velocity=job[0][-1,3:].tolist())
    groups={}
    for field,prior in r['groups'].items():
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
            assert max(abs(ten[i]-v['ten'][i]) for i in range(10) if i not in (0,6))<1e-9
            w.update(ten=ten,O=math.fsum(ten),R=v['R'])
    return dict(inputs=files,arrays=save(out,tag+'_DELTA',buf),data=dict(arms=arms,groups=groups),
        columns=COL,radial_SI=RAD,joint_columns="zS fT z f net",forecast_steps=pos,labels_read=False,internal_steps=0)
