"""Affine ray geometry. No actual trajectory or scoring object is opened here."""
from t1178_control import *
from t1240_response import resource
from t1246_cross import save
from t1290_motion import poolmap
from t1288_rays import AZ,returns_cpu,returns_gpu
import math, numpy as np
SOURCES=[(R/'t1294_response_limit','LIMIT'),(R/'t1295_drive_memory','MEMORY'),(R/'t1296_half_window','HALF')]
def fixture():
    import torch as t
    p=np.array([[1.,.22,1.,1],[0.,0.,.22,2],[6.,.22,6.,0],[-.22,0.,0.,2],[1.,-.23,6.,0],[.22,0.,0.,1]])
    # At the far end use the exact representable 6 m tangent.
    a,b=returns_cpu(*p[:,:2].T);c,d=returns_gpu(t,*t.tensor(p[:,:2].T))
    assert max(abs(a-p[:,2]).max(),abs(c.numpy()-p[:,2]).max())<1e-12
    assert np.array_equal(b,p[:,3]) and np.array_equal(d.numpy(),p[:,3])
    return p.tolist()
def endpoints(tag):
    files={};refs=[];arr=[]
    for folder,k in SOURCES:
        p=folder/(tag+'.json');v=load(p);assert v['labels_read'] is False
        files[rel(p)]=sha(p);files.update(v['arrays']);refs.append(v['data']['arms'])
        q=folder/(tag+'_'+k+'.npy');assert rel(q) in v['arrays']
        arr.append(np.load(q,mmap_mode='r')[:,:199])
    assert refs[0]==refs[1]==refs[2] and len(refs[0])==610
    assert all(v.shape==(6774,199) and np.array_equal(v[:,2:7],arr[0][:,2:7]) for v in arr)
    return files,refs[0],arr

def cpu(p):
    # p = frames by endpoints by seven fields
    origin=p[:,:,0]+1j*p[:,:,1]
    discs=p[:,:,3::2]+1j*p[:,:,4::2]
    z=(discs-origin[:,:,None])*np.exp(-1j*p[:,:,2,None])-.48
    z=z[:,:,:,None]*np.exp(-1j*AZ)
    proj=z.real.clip(0.,6.)
    gap=abs(z-proj)-.22
    shift=np.max(abs(z[:,1:]-z[:,:1]),axis=1)
    result=np.stack([*gap.transpose(1,0,2,3),gap[:,0]-shift,gap.max(1)],axis=-1)
    return result,np.stack([z.real,z.imag],-1)

def gpu(p):
    import torch as t
    v=t.as_tensor(p,dtype=t.float64,device='cuda')
    dx=v[:,:,3::2]-v[:,:,0,None];dy=v[:,:,4::2]-v[:,:,1,None]
    yaw=v[:,:,2,None];a=t.tensor(AZ,device='cuda',dtype=t.float64)
    th=yaw[...,None]+a
    x=dx[...,None]*th.cos()+dy[...,None]*th.sin()-.48*a.cos()
    y=dy[...,None]*th.cos()-dx[...,None]*th.sin()+.48*a.sin()
    g=t.hypot(x.relu().sub(6).relu()+(-x).relu(),y)-.22
    shift=(v[:,1:,:2]-v[:,:1,:2]).norm(dim=-1).amax(1)[:,None,None]
    data=t.stack([*g.unbind(1),g[:,0]-shift,g.amax(1)],-1)
    return data.cpu().numpy(),t.stack([x,y],-1).cpu().numpy()

def support(points,cold):
    x,y=points[0]
    if cold:
        c=complex(x-min(max(0.,x),6.),y)
        if abs(c)<1e-12:raise ValueError('zero support direction')
        n=c/abs(c);z=points[:,0]+1j*points[:,1]
        form=[abs(c)-.22,*[(n.conjugate()*(s-z[0])).real for s in z[1:]]]
        normal=[n.real,n.imag]
    else:
        t=points[0]-[np.clip(x,0.,6.),0.]
        normal=t/np.linalg.norm(t)
        a=points@normal-(.22+6*max(0.,normal[0]))
        form=[a[0],a[1]-a[0],a[2]-a[0]]
    assert abs(math.hypot(*normal)-1.)<1.e-12
    return dict(form=list(map(float,form)),normal=list(map(float,normal)),centres=points.tolist())
def forecast(out,tag,src):
    cold=tag=='FORECAST'
    files,arms,z=endpoints(tag);verify(files);resource(out)
    pose=np.stack([q[:,:7] for q in z],1)
    assert all(m==17-src['tasks'][n][0] for n,(o,m) in arms.items())
    if cold:
        sub=poolmap(list(np.array_split(pose,56)),cpu,out)
        table,centres=[np.concatenate(q) for q in zip(*sub)]
    else:table,centres=gpu(pose)
    assert table.shape==(6774,2,48,5) and centres.shape==(6774,3,2,48,2)
    assert (table[:,:,:,3]<=table[:,:,:,4]+1e-12).all()
    forms={}
    for key,suffix,beat,beam in [('A','F0011-W0-V0-B1',5,44),('B','F0006-W1-V0-B4',7,22)]:
        n,=[u for u in arms if u.startswith('6|') and u.endswith('T1109-'+suffix)]
        i=arms[n][0]+beat-2
        f=support(centres[i,:,0,beam],cold)
        assert abs(f['form'][0]-table[i,0,beam,0])<1e-9
        forms[key]=dict(name=n,index=i,beat=beat,beam=beam,**f)
    resource(out)
    return dict(data=dict(arms=arms,support=forms,columns='frame, person, beam, [gU,gY,gM,lower,upper] metres'),
      arrays=save(out,tag+'_CONE',table),inputs=files,labels_read=False,frames=len(table))
