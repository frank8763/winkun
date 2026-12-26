"""Real matrix projection and vectorized scan. No file access in predict."""
from t1181_state import *
from t1176_gpu import observe,beams
import torch

def matrix(q):
    w,a,b,c=q[3:7]
    z=np.arctan2(2*(a*b+w*c),1-2*(b*b+c*c))
    co,si=np.cos(z),np.sin(z)
    return np.array([[co,si],[-si,co]])

def static(h,poses):
    i,j=np.nonzero((h[:,:48]>=.25)&(h[:,:48]<1))
    centers=np.stack([p[:2] for p in poses])
    rots=np.stack([matrix(p) for p in poses])
    points=centers[i]+np.einsum('ni,nij->nj',beams[j]*(6*h[i,j,None])+[.48,0.],rots[i])
    match=set();persist=np.full(48,6.)
    lengths=np.linalg.norm(points[:,None]-points[None,:],axis=2)
    for t,row in enumerate(lengths):
        ok=np.flatnonzero((row>1e-5)&(row<=.42001))
        if len(ok):
            far=int(ok[::-1][np.argmax(row[ok[::-1]])])
            match.add((min(far,t),max(far,t)))
        elif i[t]==5:persist[j[t]]=6*h[5,j[t]]
    if not match:return np.empty((0,2)),persist
    a,b=np.array(sorted(match)).T
    mid=.5*(points[a]+points[b]);delta=points[b]-points[a]
    length=lengths[a,b]
    normal=delta[:,::-1]*[-1.,1.]/length[:,None]
    sign=np.where((normal*mid).sum(1)>=0,1.,-1.)
    return mid+normal*(sign*np.sqrt(np.maximum(.21**2-.25*length**2,0)))[:,None],persist

def update(d,r):
    prior=hidden(d);phi=angle(d.qpos)
    A=matrix(d.qpos)
    def state():
        return np.r_[d.qvel[:2]@A.T,d.qvel[5],d.qpos[[7,9]],d.qvel[[6,8]]]
    before=state()
    u=r[CHANNELS]
    target=u*SCALE
    lo=np.where(u==-LIMIT,-np.inf,target)
    hi=np.where(u==LIMIT,np.inf,target)
    corrected=before.clip(lo,hi)
    write_world(d,phi,*corrected[:2])
    d.qpos[[7,9]]=corrected[3:5]
    d.qvel[[5,6,8]]=corrected[[2,5,6]]
    assert np.max(abs(d.qvel[:2]-corrected[:2]@A))<1e-10
    assert prior==hidden(d)
    return note(before,state(),r)

def predict(seq,act,state,model,lim):
    k=decision(seq);d=fresh(model);past=[d.qpos.copy()]
    corrections=[]
    for i,row in enumerate(seq):
        if k==6 or i:
            apply(d,row[117:119],lim,False)
            mj.mj_step(model,d,nstep=100)
            past.append(d.qpos.copy())
        corrections.append(update(d,row))
        past[-1]=d.qpos.copy()
    assert abs(d.time-k/5)<1e-10
    home=d.qpos[:2].copy();turn=matrix(d.qpos)
    goal=home+(10*seq[5,51:53])@turn
    people=observe(seq);track=np.asarray(people)
    pillars,retained=static(seq,past[-6:])
    def virtual(q,v,prev,t):
        h=matrix(q).T
        local=(goal-q[:2])@h
        vel=v[:2]@h
        r=np.linalg.norm(local)
        x=np.zeros(120,dtype='f4')
        if people:
            xy=home+(track[:,:2]+t*track[:,2:])@turn
            centers=(np.vstack((xy,pillars))-q[:2])@h-[.48,0.]
            radii=np.r_[.22,.22,np.full(len(pillars),.21)]
            dp=centers@beams.T
            cross=centers[:,0,None]*beams[:,1]-centers[:,1,None]*beams[:,0]
            disc=radii[:,None]**2-cross**2
            dist=dp-np.sqrt(disc.clip(0))
            x[:48]=np.minimum(np.where((disc>=0)&(dist>0),dist,6.).min(0),retained)/6
        else:x[:48]=seq[-1,:48]
        x[48:57]=np.clip(np.r_[r/10,local[1]/r,local[0]/r,local/10,vel,v[5]/2,np.linalg.norm(vel)],-2.,2.)
        x[117:119]=prev
        return x.astype(float)
    actor=net.Policy(torch,state,None,9);actor.net.requires_grad_(False)
    if k==6:actor.step(virtual(past[0],np.zeros(6),[0,0],-1.2))
    for x in seq:actor.step(x)
    paths=np.empty((901-k*100,13));paths[0]=d.qpos[:13]
    actions=[np.asarray(act,dtype='f4').tolist()]
    for i in range(9-k):
        if i:
            a=actor.step(virtual(d.qpos,d.qvel,actions[-1],i/5))
            actions.append(a.tolist())
        apply(d,actions[-1],lim,False)
        for j in range(1,101):
            mj.mj_step(model,d)
            paths[100*i+j]=d.qpos[:13]
    assert abs(d.time-1.8)<1e-10 and not np.any(d.warning.number)
    return paths,dict(actions=actions,calls=len(actor.draws),steps=round(d.time/.002),people=people,corrections=corrections,static_chords=len(pillars))
if __name__=='__main__':batch('MAIN',predict)
