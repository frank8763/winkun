"""T1252: dual-root virtual scan after the fork, preserve projected slip at all six observation corrections. No access to logged state."""
from t1184_main import *

def packet_index(seq):
    k=round(18*(1-seq[-1,112]))
    assert k in (5,6) and np.max(abs(seq[:,112]-1+np.arange(k-5,k+1)/18))<3e-7
    return k

def predict(seq,act,state,model,lim):
    k=packet_index(seq);d=fresh(model);past=[d.qpos.copy()]
    corrections=[];spins=[]
    for i,row in enumerate(seq):
        if k==6 or i:
            apply(d,row[117:119],lim,False)
            mj.mj_step(model,d,nstep=100)
            past.append(d.qpos.copy())
        q0=d.qpos.copy();v0=d.qvel.copy()
        corrections.append(update(d,row))
        spins.append(wheel(d,q0,v0))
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
            ranges=np.where((disc>=0)&(dist>0),dist,6.)
            if t>0:
                far=dp[:2]+np.sqrt(disc[:2].clip(0.))
                nearest=np.where(dist[:2]>=0.,dist[:2],far)
                ranges[:2]=np.where((disc[:2]>=0.)&(nearest>=0.),nearest,6.)
            x[:48]=np.minimum(ranges.min(0),retained)/6
        else:x[:48]=seq[-1,:48]
        x[48:57]=np.clip(np.r_[r/10,local[1]/r,local[0]/r,local/10,vel,v[5]/2,np.linalg.norm(vel)],-2.,2.)
        x[117:119]=prev
        return x.astype(float)
    actor=net.Policy(torch,state,None,18);actor.net.requires_grad_(False)
    if k==6:actor.step(virtual(past[0],np.zeros(6),[0,0],-1.2))
    for x in seq:actor.step(x)
    paths=np.empty(((18-k)*100+1,13));paths[0]=d.qpos[:13]
    actions=[np.asarray(act,dtype='f4').tolist()]
    for i in range(18-k):
        if i:
            a=actor.step(virtual(d.qpos,d.qvel,actions[-1],i/5))
            actions.append(a.tolist())
        apply(d,actions[-1],lim,False)
        for j in range(1,101):
            mj.mj_step(model,d)
            paths[100*i+j]=d.qpos[:13]
    assert abs(d.time-3.6)<1e-10 and not np.any(d.warning.number)
    return paths,dict(spins=spins,actions=actions,calls=len(actor.draws),steps=round(d.time/.002),people=people,corrections=corrections,static_chords=len(pillars))
