"""Independent scalar wheel/slip correction. All notation refers to internal model states."""
from t1181_cold import *
from t1184_wheel import store_rate

def rolling(q,v):
    origin,axis=pose(q)
    u=complex(*v[:2])/axis
    offsets=[.3+.27j,.3-.27j,-.3+.27j,-.3-.27j]
    return [( (u+1j*v[5]*point)*cmath.exp(-1j*delta)).real for point,delta in zip(offsets,[q[7],q[9],0.,0.])]

def wheel(d,q0,v0):
    a,b=rolling(q0,v0),rolling(d.qpos,d.qvel)
    prop=[((.12*v0[i]-m)+n)/.12 for i,m,n in zip([7,9,10,11],a,b)]
    return store_rate(d,q0,v0,np.array(a),np.array(b),np.array(prop))

def predict(seq,act,state,model,lim):
    k=decision(seq);d=fresh(model)
    hist=[pose(d.qpos)];n=0
    corrections=[]
    if k==5:corrections.append(update(d,seq[0]))
    for idx in range(6-k,6):
        u=seq[idx,117:119]
        apply(d,u,lim,True)
        for _ in range(100):
            mj.mj_step(model,d);n+=1
        if idx==5:q0=d.qpos.copy();v0=d.qvel.copy()
        corrections.append(update(d,seq[idx]))
        if idx==5:spin=wheel(d,q0,v0)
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
                if hit.real<=0 or abs(hit.imag)>radius:continue
                dist=hit.real-math.sqrt(radius*radius-hit.imag**2)
                if 0<dist<ds[j]:ds[j]=dist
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
    while n<900:
        us.append(u);apply(d,u,lim,True)
        for _ in range(100):
            mj.mj_step(model,d);n+=1
            tr.append(d.qpos[:13].copy())
        if n<900:
            row=imagined((n-k*100)/500,*pose(d.qpos),complex(*d.qvel[:2]),d.qvel[5],u)
            h,w=step(state,h,row);calls+=1;u=w.astype('f4').tolist()
    assert abs(d.time-1.8)<1.e-10 and not np.any(d.warning.number)
    return np.array(tr),dict(wheel=spin,actions=us,calls=calls,steps=n,people=motion,corrections=corrections,static_chords=len(posts))
if __name__=='__main__':batch('COLD',predict)
