"""T1290. Use Q86 fork-frame positions and V87 ray orientations; no decisions or labels."""
from t1178_control import *
from t1288_rays import engine,save,resource
import numpy as np,math,queue
from concurrent.futures import ThreadPoolExecutor
PRE=R/'t1288_ray_boundary'
def splice(q,v,cold):
    if cold:
        out=q[:,:7].copy();out[:,2]=v[:,2]
    else:out=np.column_stack((q[:,:2],v[:,2:7]))
    assert np.array_equal(out[:,:2],q[:,:2]) and np.array_equal(out[:,2:7],v[:,2:7])
    return out
def fixture():
    from t1290_segments import packet
    cases=[]
    for x,y,t,d in [(0,0,0,1),(1,1,0,-1),(1,0,math.pi/2,1),(0,.5,-math.pi/2,1),(.1,-.2,math.pi,.01),(.1,-.2,math.pi/3,-.01)]:
        a=np.array([[x,y,t,1.,1.,0.,2.],[x,y,t,1.,1.,0.,2.]])
        q=a.copy();q[1,:2]+=d*np.array([math.cos(t),math.sin(t)])
        v=a.copy();v[:,2]+=1.
        for cold in (True,False):
            p=splice(q,v,cold);assert abs(p[1,2]-t-1.)<1e-12
            seq=packet(a,q,[[0.,0.,0.,0.,0.,0.],[0.,0.,0.,0.,0.,0.]],cold)
            assert np.max(abs(seq[:,2]-[0.,d]))<1e-12 and np.max(abs(seq[:,3]))<1e-12
        cases.append(d)
    return cases
def poolmap(jobs,f,out):
    cores=queue.SimpleQueue()
    for c in [8,9,10,11,12,13,15,24,25,26,27,28,29,31]:cores.put(c)
    def bind():os.sched_setaffinity(0,{cores.get()})
    buf=[]
    with ThreadPoolExecutor(14,initializer=bind) as pool:
        for j in range(0,len(jobs),126):
            resource(out);buf.extend(pool.map(f,jobs[j:j+126]))
    return buf
def forecast(out,tag,src):
    cold=tag=='FORECAST';file=PRE/(tag+'.json');raw=load(file)
    assert not raw['labels_read']
    pins={rel(file):sha(file),**raw['arrays']};verify(pins)
    m=raw['data'];tab=np.load(PRE/(tag+'_RAYS.npy'),mmap_mode='r')
    assert tab.shape==(6774,398) and len(m['arms'])==610
    def predict(n):
        st,L=m['arms'][n];assert L==17-src['tasks'][n][0]
        q,v=np.split(tab[st:st+L],2,axis=1)
        assert np.array_equal(q[:,3:7],v[:,3:7])
        return splice(q,v,cold)
    names=sorted(m['arms'],key=lambda n:m['arms'][n][0])
    z=np.vstack(poolmap(names,predict,out));resource(out)
    buf=np.column_stack([z,engine(z,cold)])
    assert np.array_equal(z[:,2:],tab[:,201:206]) and buf.shape==(6774,199)
    return dict(data=dict(arms=m['arms'],focus=m['focus'],columns='J90 car x y yaw, p0 x y, p1 x y, 2x48 distances, 2x48 root codes'),
      arrays=save(out,tag+'_RAYS',buf),inputs=pins,labels_read=False,frames=len(buf))
