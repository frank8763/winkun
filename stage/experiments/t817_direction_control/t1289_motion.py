"""T1289. Transport only a frozen local displacement sequence; no decisions or labels."""
from t1178_control import *
from t1288_rays import engine,save,resource
import numpy as np,math,queue
from concurrent.futures import ThreadPoolExecutor
PRE=R/'t1288_ray_boundary'
def transport(q,v,cold):
    if cold:
        z=q[:,0]+1j*q[:,1];inc=np.diff(z,prepend=0j)
        h=np.exp(1j*np.r_[0.,q[:-1,2]])
        w=np.exp(1j*np.r_[0.,v[:-1,2]])
        y=np.cumsum((inc/h)*w)
        assert abs(abs(np.diff(y,prepend=0j))-abs(inc)).max()<1.e-12
        return np.column_stack([y.real,y.imag,v[:,2:7]])
    d=np.diff(q[:,:2],axis=0,prepend=np.zeros((1,2)))
    a=np.r_[0.,v[:-1,2]-q[:-1,2]]
    u=np.column_stack((d[:,0]*np.cos(a)-d[:,1]*np.sin(a),d[:,0]*np.sin(a)+d[:,1]*np.cos(a)))
    assert np.max(abs((u*u-d*d).sum(1)))<1.e-12
    return np.column_stack([np.cumsum(u,axis=0),v[:,2:7]])
def fixture():
    cases=[]
    for p,h,u,ex in [(0,0,[1,0],[1,0]),(0,math.pi/2,[1,0],[0,1]),(math.pi/2,0,[0,1],[1,0]),
        (0,math.pi,[1,0],[-1,0]),(0,math.pi/2,[0,1],[-1,0]),(math.pi/3,math.pi/3,[-2,3],[-2,3])]:
        a=np.zeros((2,7));b=a.copy();a[0,2]=p;b[0,2]=h;a[1,:2]=u
        for route in (True,False):
            z=transport(a,b,route);assert max(abs(z[1,:2]-ex))<=1.e-12
        cases.append(ex)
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
        return transport(q,v,cold)
    names=sorted(m['arms'],key=lambda n:m['arms'][n][0])
    z=np.vstack(poolmap(names,predict,out));resource(out)
    buf=np.column_stack([z,engine(z,cold)])
    assert np.array_equal(z[:,2:],tab[:,201:206]) and buf.shape==(6774,199)
    return dict(data=dict(arms=m['arms'],focus=m['focus'],columns='H89 car x y yaw, p0 x y, p1 x y, 2x48 distances, 2x48 root codes'),
      arrays=save(out,tag+'_RAYS',buf),inputs=pins,labels_read=False,frames=len(buf))
