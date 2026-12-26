"""Independent route. Scalar complex coordinates, explicit rays and GRU gates."""
from t1181_state import *
from t1176_cold_continued import measure
from t1093_gru import step
import cmath
rays=[cmath.rect(1.,float(t)) for t in np.linspace(-.75*math.pi,.75*math.pi,48,dtype='f4')]

def pose(q):
    w,x,y,z=q[3:7]
    return complex(*q[:2]),cmath.rect(1.,math.atan2(2*(w*z+x*y),1-2*(y*y+z*z)))

def background(rows,history):
    cloud=[];keep=[6.]*48
    for i,(r,(center,axis)) in enumerate(zip(rows,history,strict=True)):
        for j,b in enumerate(rays):
            d=6*r[j]
            if 1.5<=d<6:cloud.append((center+axis*(.48+d*b),i,j))
    pairs=set()
    for t,(p,i,j) in enumerate(cloud):
        lengths=[(abs(q-p),a) for a,(q,_,_) in enumerate(cloud) if 1.e-5<abs(q-p)<=.42001]
        if lengths:pairs.add(tuple(sorted((t,max(lengths)[1]))))
        elif i==5:keep[j]=6*rows[i][j]
    posts=[]
    for a,b in sorted(pairs):
        p,q=cloud[a][0],cloud[b][0]
        l=abs(q-p);v=1j*(q-p)/l*math.sqrt(max(0.,.21**2-l*l/4))
        posts.append(max((p+q)/2+v,(p+q)/2-v,key=abs))
    return posts,keep

def update(d,r):
    prior=hidden(d);phi=angle(d.qpos);axis=cmath.rect(1.,phi)
    def get():
        v=complex(*d.qvel[:2])/axis
        return [v.real,v.imag,d.qvel[5],d.qpos[7],d.qpos[9],d.qvel[6],d.qvel[8]]
    before=get()
    def project(v,x,limit,scale):
        if x==limit:return max(v,limit*scale)
        if x==-limit:return min(v,-limit*scale)
        return float(x)*scale
    target=[project(v,r[i],bound,units) for v,i,bound,units in
            zip(before,(53,54,55,113,114,115,116),(2,2,2,3,3,3,3),(1.,1.,2.,.5,.5,3.,3.),strict=True)]
    write_world(d,phi,*target[:2])
    d.qvel[5],d.qpos[7],d.qpos[9],d.qvel[6],d.qvel[8]=target[2:]
    assert prior==hidden(d)
    return note(before,get(),r)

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
        corrections.append(update(d,seq[idx]))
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
    return np.array(tr),dict(actions=us,calls=calls,steps=n,people=motion,corrections=corrections,static_chords=len(posts))
if __name__=='__main__':batch('COLD',predict)
