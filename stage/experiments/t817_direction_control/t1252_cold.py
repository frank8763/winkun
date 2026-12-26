"""T1252: dual-root virtual scan after the fork, preserve projected slip at all six observation corrections. No access to logged state."""
from t1184_cold import *

def packet_index(seq):
    k=round(18*(1-seq[-1,112]))
    assert k in (5,6) and np.max(abs(seq[:,112]-1+np.arange(k-5,k+1)/18))<3e-7
    return k

def predict(seq,act,state,model,lim):
    k=packet_index(seq);d=fresh(model)
    hist=[pose(d.qpos)];n=0
    corrections=[];spins=[]
    if k==5:
        q0=d.qpos.copy();v0=d.qvel.copy()
        corrections.append(update(d,seq[0]))
        spins.append(wheel(d,q0,v0))
    for idx in range(6-k,6):
        u=seq[idx,117:119]
        apply(d,u,lim,True)
        for _ in range(100):
            mj.mj_step(model,d);n+=1
        q0=d.qpos.copy();v0=d.qvel.copy()
        corrections.append(update(d,seq[idx]))
        spins.append(wheel(d,q0,v0))
        hist.append(pose(d.qpos))
    assert len(hist)==k+1 and n==100*k
    org,rot=hist[-1];g=org+rot*10*complex(*seq[-1,51:53])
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
            h,w=step(state,h,row);calls+=1;u=w.astype('f4').tolist()
    assert abs(d.time-3.6)<1.e-10 and not np.any(d.warning.number)
    return np.array(tr),dict(spins=spins,actions=us,calls=calls,steps=n,people=motion,corrections=corrections,static_chords=len(posts))
