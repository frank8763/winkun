"""T1286. Complex beams and explicit GRU. Neutral mechanics only."""
from t1252_cold import *
from t1259_inertia import metric,solve,H
def roll(seq,act,state,model,lim,aux,actions0):
    cold=True;limits=lim;k=packet_index(seq);d=fresh(model);initial=d.qpos.copy()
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
    n=k*100
    org,rot=pose(d.qpos);g=org+rot*10*complex(*seq[-1,51:53])
    hist=[]
    for row,q in zip(seq,history,strict=True):
        axis=pose(q)[1];hist.append((g-10*complex(*row[51:53])*axis,axis))
    motion=measure(seq)
    posts,keep=background(seq,hist[-6:])
    def imagined(t,xy,axis,v,yawrate,prev):
        p=(g-xy)/axis;vel=v/axis
        dots=[(org+rot*(complex(x,y)+t*complex(dx,dy)),.22) for x,y,dx,dy in motion]
        ds=keep.copy()
        for center,radius in dots+[(z,.21) for z in posts]:
            z=(center-xy)/axis-.48
            for j,b in enumerate(rays):
                hit=z*b.conjugate()
                if abs(hit.imag)>radius:continue
                root=math.sqrt(radius*radius-hit.imag**2)
                dist=hit.real-root
                if t>0 and radius==.22:
                    if dist<0:dist=hit.real+root
                    if 0<=dist<ds[j]:ds[j]=dist
                elif 0<dist<ds[j]:ds[j]=dist
        row=np.zeros(120)
        row[:48]=[v/6 for v in ds] if motion else seq[-1,:48]
        row[48:57]=np.clip([abs(p)/10,p.imag/abs(p),p.real/abs(p),p.real/10,p.imag/10,
                            vel.real,vel.imag,yawrate/2,abs(v)],-2,2)
        row[117:119]=prev
        return row.astype('f4').astype(float)
    h=np.zeros(24);calls=0
    if k==6:
        h,_=step(state,h,imagined(-1.2,0j,1+0j,0j,0.,[0.,0.]));calls+=1
    for row in seq:
        h,_=step(state,h,row);calls+=1
    tr=[d.qpos[:13].copy()];us=[];u=act.astype('f4').tolist()
    while n<1800:
        us.append(u);apply(d,u,lim,True)
        for _ in range(100):
            mj.mj_step(model,d);n+=1
            tr.append(d.qpos[:13].copy())
        if n<1800:
            row=imagined((n-k*100)/500,*pose(d.qpos),complex(*d.qvel[:2]),d.qvel[5],u)
            h,w=step(state,h,row);calls+=1;previous=float(u[0])
            increment=float(np.float32(w[0]))-previous
            u=[float(np.float32(previous+increment)),actions0[len(us)][1]]
    assert calls==18 and n==1800 and not np.any(d.warning.number)
    return np.asarray(tr),us,motion,len(posts)
