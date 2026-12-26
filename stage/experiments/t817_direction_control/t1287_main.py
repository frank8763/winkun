"""T1287. Fixed-command prefix feature extraction. Cartesian scan and torch GRU. Neutral mechanics only."""
from t1252_main import *
from t1259_inertia import metric,solve,H
def capture(seq,act,model,lim,aux,actions0,b):
    assert b in (5,11)
    cold=False;limits=lim;k=packet_index(seq);d=fresh(model);initial=d.qpos.copy()
    history=[];notes=[]
    for j,row in enumerate(seq):
        if j or k==6:
            apply(d,row[117:119],limits,cold)
            if cold:
                for _ in range(100):mj.mj_step(model,d)
            else:mj.mj_step(model,d,nstep=100)
        q=d.qpos.copy();v=d.qvel.copy()
        update(d,row);wheel(d,q,v)
        A,z=metric(model,aux,d.qpos,cold)
        delta,stats=solve(A,z,d.qvel-v,cold)
        def unchanged():
            return d.qpos.tobytes(),np.delete(d.qvel,H).tobytes(),d.qacc_warmstart.tobytes(),d.ctrl.tobytes(),d.time
        pre=unchanged();d.qvel[H]+=delta
        assert pre==unchanged()
        notes.append(stats)
        history.append(d.qpos.copy())
    assert len(history)==6 and abs(d.time-k/5)<1e-10 and np.array_equal(act.astype('f4'),actions0[0])
    home=d.qpos[:2].copy();turn=matrix(d.qpos)
    goal=home+(10*seq[5,51:53])@turn
    past=[initial]+history
    for q,row in zip(history,seq,strict=True):
        q[:2]=goal-(10*row[51:53])@matrix(q)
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
    assert k==6
    packets=[virtual(past[0],np.zeros(6),[0,0],-1.2),*seq]
    for idx in range(1,b):
        u=actions0[idx-1]
        apply(d,u,lim,cold)
        mj.mj_step(model,d,nstep=100)
        row=virtual(d.qpos,d.qvel,u,idx/5)
        packets.append(row)
    assert len(packets)==k+b and abs(d.time-.2*(k+b-1))<1e-9 and not np.any(d.warning.number)
    return packets
