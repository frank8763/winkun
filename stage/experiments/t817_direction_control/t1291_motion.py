"""T1291. Only sealed forecast artifacts are visible to the kinematic forecast."""
from t1178_control import *
from t1290_motion import poolmap,resource,save
from t1243_geometry import yaw
import math,cmath,numpy as np
P=R/'t1282_shared_boundary'
I=R/'t1259_inertia_projection'
Q=R/'t1286_drive_increments'
Z=R/'t1288_ray_boundary'
COL='end_x end_y end_yaw X S A_early A_late X_first X_second'
def cold_packet(x,v):
    # Fixed projection for the entire beat. The previous displacement is always backward.
    z=x[:,0]+1j*x[:,1];rows=[]
    for k in range(0,len(x)-1,100):
        rot=cmath.exp(-1j*x[k,2])
        d0=((z[k]-z[k-1])*rot).real if k else v/500
        h=((z[k+50]-z[k])*rot).real
        t=((z[k+100]-z[k+50])*rot).real
        mid=((z[k+50]-z[k+49])*rot).real
        early=h+50*mid-100*d0;late=t-50*mid
        rows.append([*x[k+100],h+t,100*d0,early,late,h,t])
    return np.array(rows).reshape(-1,9)
def batch(inputs,device):
    import torch as t
    def pack(item):
        x,v=item
        diff=np.diff(x[:,:2],axis=0)
        starts=np.vstack(([v*.002,0.],diff[99:-1:100]))
        return np.column_stack([x[100::100],x[:-1:100,2],starts,diff.reshape(-1,200)])
    b=t.as_tensor(np.vstack([pack(item) for item in inputs]),dtype=t.float64,device=device)
    u=t.stack((b[:,3].cos(),b[:,3].sin()),1)
    dx=(b[:,4:].reshape(-1,101,2)*u[:,None,:]).sum(2)
    w=(dx[:,1:]-dx[:,:-1])*t.arange(100,0,-1,device=device,dtype=t.float64)
    return t.column_stack([b[:,:3],dx[:,1:].sum(1),100*dx[:,0],w[:,:50].sum(1),w[:,50:].sum(1),
                           dx[:,1:51].sum(1),dx[:,51:].sum(1)]).cpu().numpy()
def combine(inputs,cold):
    if cold:z=np.vstack([cold_packet(x,v) for x,v in inputs])
    else:z=batch(inputs,'cuda')
    assert np.isfinite(z).all() and np.max(abs(z[:,3]-z[:,4:7].sum(1)))<1e-9 and np.max(abs(z[:,3]-z[:,7:9].sum(1)))<1e-9
    return z
def fixture():
    ans=[]
    for v,step,amp,ph in [(0,1,.001,0),(.2,50,-.001,0),(-.4,51,.001,0),(0,100,.001,0),(.3,101,.002,math.pi/2),(0,150,-.002,math.pi)]:
        z=np.zeros((201,3));z[100:,2]=ph
        z[1:,0]=np.cumsum(v/500+amp*(np.arange(1,201)>=step))
        a=cold_packet(z,v);b=batch([(z,v)],'cpu')
        j=(step-1)//100;ir=step-j*100;d=amp*(101-ir)*math.cos(z[100*j,2])
        assert abs(a-b).max()<1e-12 and abs(a[j,5+int(ir>50)]-d)<1e-12
        ans.append([step,d])
    return ans
def forecast(out,tag,src):
    cold=tag=='FORECAST';files={}
    def get(folder):
        p=folder/(tag+'.json');o=load(p);assert not o['labels_read']
        files[rel(p)]=sha(p);files.update(o['arrays']);return o
    ref=get(I)['records'];q=get(Q)['data']['arms'];anchor=get(P)['data']['arms'];m=get(Z)['data']
    verify(files)
    tr=np.load(I/(tag+'_TRACE.npy'),mmap_mode='r')
    delta=np.load(Q/(tag+'_DRIVE.npy'),mmap_mode='r')
    snap=np.load(Z/(tag+'_RAYS.npy'),mmap_mode='r')
    arms=m['arms'];names=sorted(arms,key=lambda n:arms[n][0])
    assert len(arms)==610 and set(arms)==set(q)==set(anchor)
    def one(n):
        st,l=arms[n];u=q[n];s=u['start'];k=src['tasks'][n][0]
        assert u['ids']==ref[n]['ids']==anchor[n]['ids'] and ref[n]['start']==s and l==17-k
        assert u['length']==100*(l+1)
        pos=tr[s+1:s+1+100*l,:7];corr=delta[s:s+100*l,14:17]
        if cold:
            w,i,j,r=pos[:,3:7].T
            th=np.angle(1.-2*(j*j+r*r)+2j*(w*r+i*j))
            y=np.column_stack([pos[:,0]+corr[:,0],pos[:,1]+corr[:,1],th+corr[:,2]])
        else:y=np.column_stack([pos[:,:2],yaw(pos)])+corr
        assert np.max(abs(y[99::100]-snap[st:st+l,:3]))<=1e-9
        return np.vstack(([0.,0.,0.],y)),float(anchor[n]['velocity'][0])
    inputs=poolmap(names,one,out);resource(out)
    buf=combine(inputs,cold);assert buf.shape==(6774,9)
    assert np.max(abs(buf[:,:3]-snap[:,:3]))<1e-9
    return dict(data=dict(arms=arms,columns=COL,focus={k:v[:2] for k,v in m['focus'].items()}),
        arrays=save(out,tag+'_MOTION',buf),inputs=files,labels_read=False,frames=len(buf))
