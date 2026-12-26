"""Offline U command/rotation/translation decomposition, no dynamics integration."""
import math,io
import numpy as np
from t990_confirm import _unpack,_read,_sha
from t1071_reader import control

def check_model(p):
    import mujoco
    m=mujoco.MjModel.from_binary_path(str(p))
    assert [m.joint(i).name for i in (1,3,5,6)]==['left_front_steer_joint','right_front_steer_joint','left_rear_wheel_joint','right_rear_wheel_joint']
    assert [int(m.jnt_qposadr[j]) for j in (1,3,5,6)]==[7,9,11,12]
    for i in (29,31):
        g=m.geom(i)
        assert g.contype[0] and g.type[0]==int(mujoco.mjtGeom.mjGEOM_CYLINDER)
        assert g.size[0]==.12 and m.body(int(g.bodyid[0])).name in ('left_rear_wheel','right_rear_wheel')
    return dict(radius_mm=120,interval_s=.2,steps=0)

def extract(path,i,y,cold):
    d=_read(path/'DONE.json')
    assert d['steps']>=3000 and d['arm']=='unbraked'
    for k in ('trace.npz','control.npy'):assert _sha(path/k)==d['hashes'][k]
    with np.load(path/'trace.npz',allow_pickle=False) as f:
        a=f['actions'][12:30].astype(float)
        q=f['poses'][12:31]
    u=np.load(path/'control.npy',allow_pickle=False)[12:30]
    assert u.shape==(18,4) and q.shape==(19,3)
    g=np.load(io.BytesIO(_unpack(path,d,'geometry.npy',240)),allow_pickle=False)[1200:3001]
    if cold:
        calc=np.stack([control(v) for v in a])
        np.testing.assert_allclose(calc,u,atol=2.e-10,rtol=0)
        cmd=120*.2*1.25*(1+a[:,0])**2
        steps=np.frombuffer(_unpack(path,d,'physics.f64',136),'<f8').reshape(-1,17)[1199:3000,:3]
        assert np.array_equal(q,steps[::100])
        t=steps[600,2]
        r=[]
        for j in range(18):
            sl=slice(j*100,j*100+101)
            dx,dy=np.diff(steps[sl,:2],axis=0).T
            x=1000*math.fsum(dx*math.cos(t)+dy*math.sin(t))
            w=60*math.fsum(np.diff(g[sl,11:13],axis=0).ravel())
            turn=.5*math.fsum(abs(np.diff(g[sl][:,[7,9]],axis=0)).ravel())
            r.append([float(cmd[j]),w,x,turn])
        r=np.array(r)
    else:
        cmd=120*.2*u[:,2:].mean(1)
        w=120*np.diff(g[::100,11:13],axis=0).mean(1)
        turn=np.abs(np.diff(g[:,[7,9]],axis=0)).reshape(18,100,2).sum(1).mean(1)
        x=1000*np.diff(q[:,:2],axis=0)@np.array([np.cos(q[6,2]),np.sin(q[6,2])])
        r=np.stack([cmd,w,x,turn],axis=1)
    np.testing.assert_allclose(r[6:,2].cumsum(),np.array(y)*1000,atol=1.e-8,rtol=0)
    return dict(i=i,values=r.tolist())

def summary(rows,cold):
    a=np.asarray([w['values'] for w in rows])
    assert a.shape==(len(rows),18,4)
    i=np.flatnonzero(np.arange(len(rows))%4<2)
    if cold:
        delta=np.stack([a[k+2]-a[k] for k in i])
        z=np.array([[[math.fsum(pair[j:j+6,l]) for l in range(4)] for j in (0,6,12)] for pair in delta])
    else:
        delta=a[i+2]-a[i]
        b=a.reshape(len(rows),3,6,4).sum(2)
        z=b[i+2]-b[i]
    def stats(x,y,eps):
        sign=lambda v,t:np.where(abs(v)<=t,0,np.sign(v))
        val=sign(x,eps)*sign(y,1.e-6)
        if cold:
            s=lambda a:math.fsum(a.ravel())
            u=x-s(x)/x.size;v=y-s(y)/y.size
            cor=s(u*v)/math.sqrt(s(u*u)*s(v*v))
        else:cor=float(np.corrcoef(x.ravel(),y.ravel())[0,1])
        return dict(same=int((val==1).sum()),opposite=int((val==-1).sum()),ties=int((val==0).sum()),
                    corr=cor,rms=float(np.sqrt(np.mean(x*x))),median_abs=float(np.median(abs(x))))
    def period(ix):
        cmd,w,x,t=z[:,ix,:].T
        assert np.allclose(cmd+(w-cmd)+(x-w),x,atol=1e-10,rtol=0)
        out={}
        for key,u in [('C',cmd),('W',w),('X',x),('turn',t),('WminusC',w-cmd),('XminusW',x-w),
                      ('pastC',z[:,0,0]),('pastX',z[:,0,2]),('pastTurn',z[:,0,3])]:
            out[key]=stats(u,x,1.e-6 if key in ('X','pastX') else 1.e-9)
        seg=delta[:,6*ix:6*ix+6,:]
        for key,j in [('stepC',0),('stepW',1),('stepTurn',3)]:
            out[key]=stats(seg[:,:,j],seg[:,:,2],1.e-9)
        return out
    return dict(n=len(i),early=period(1),late=period(2),pairs=[dict(low=int(k),windows=u.tolist()) for k,u in zip(i,z,strict=True)])
