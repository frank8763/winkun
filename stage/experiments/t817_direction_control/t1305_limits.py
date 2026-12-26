"""T1305. Seal local secant enclosures at A04. No new trajectories or labels."""
from t1178_control import *
from t1290_motion import poolmap,resource,save
from t1288_rays import I
import numpy as np,math
PRE=R/'t1304_front_chord'
G=R/'t1301a_rear_geometry'
Z=R/'t1288_ray_boundary'
d=.30
h=.01
def limits(p,w,cold):
    assert abs(p).max()+h<math.pi/2 and np.min(np.cos(w))>0
    if cold:
        left,right=np.tan(w).T
        A=d+.135*(left-right);B=-.15*(left+right)
        lo,hi=p-h,p+h
        fun=lambda t:A*np.cos(t)-B*np.sin(t)
        m=np.minimum(fun(lo),fun(hi));M=np.hypot(A,B)
        l=d*np.cos(lo)/fun(lo);r=d*np.cos(hi)/fun(hi)
        mn=1+np.minimum(l,r);mx=1+np.maximum(l,r)
        cost=np.minimum(abs(A*(np.sin(lo)-np.sin(p))+B*(np.cos(lo)-np.cos(p))),
                        abs(A*(np.sin(hi)-np.sin(p))+B*(np.cos(hi)-np.cos(p))))
    else:
        t=np.sin(w)/np.cos(w)
        A=(d+t*np.array([.27,-.27])).mean(1);B=-d*t.mean(1)
        D=A*np.cos(p)-B*np.sin(p);F=A*np.sin(p)+B*np.cos(p)
        m=D*math.cos(h)-abs(F)*math.sin(h);M=np.sqrt(A*A+B*B)
        s=B*np.tan(p-h);v=B*np.tan(p+h)
        mn=1+d/(A-np.minimum(s,v));mx=1+d/(A-np.maximum(s,v))
        cost=D*math.sin(h)-abs(F)*(1-math.cos(h))
    assert m.min()>0 and cost.min()>0 and (mx>=mn).all() and mn.min()>1
    assert (M+1e-13>=m).all() and (cost+1e-13>=m*h).all()
    return np.column_stack([m,M,mn,mx,cost])
def fixture():
    rows=[]
    for p,l,r,z in [(0.,0.,0.,.01),(.001,.15,.17,-.01),(-.002,-.22,-.18,.006),(.005,.01,-.01,-.005),(.003,.13,.13,0.),(-.003,-.11,.14,.0002)]:
        a=.3+.135*(math.tan(l)-math.tan(r));b=-.15*(math.tan(l)+math.tan(r))
        v=-(a*(math.sin(p+z)-math.sin(p))+b*(math.cos(p+z)-math.cos(p)))
        rr=v-d*(math.sin(p+z)-math.sin(p))
        ans=[]
        for cold in (True,False):
            t=limits(np.array([p]),np.array([[l,r]]),cold)[0];ans.append(t)
            m,M,mn,mx,c=t
            assert m*abs(z)-1e-13<=abs(v)<=M*abs(z)+1.e-13
            assert mn*abs(v)-1e-13<=abs(rr)<=mx*abs(v)+1e-13 and z*v<=0 and v*rr>=0
            if abs(z)==h:assert abs(v)+1e-13>=c
        assert np.max(abs(ans[0]-ans[1]))<1e-12
        rows.append([p,l,r,z,v,rr])
    return rows
def forecast(out,tag,src):
    cold=tag=='FORECAST';files={}
    f=PRE/'SEAL.json';seal=load(f);assert not seal['labels_read']
    files[rel(f)]=sha(f)
    def get(folder,key):
        p=folder/(tag+'.json');v=load(p);assert not v['labels_read']
        assert seal['files'][rel(p)]==sha(p)
        files[rel(p)]=sha(p);files.update(v['arrays'])
        a=folder/(tag+'_'+key+'.npy');assert rel(a) in v['arrays']
        assert v['arrays'][rel(a)]==seal['files'][rel(a)]
        return v,np.load(a,mmap_mode='r')
    f0,y=get(PRE,'YAW');i0,tr=get(I,'TRACE');verify(files)
    arms=f0['data']['arms'];assert len(arms)==610
    def one(n):
        o,l=arms[n];info=i0['records'][n];s=info['start']
        assert l==17-src['tasks'][n][0] and info['length']==100*(l+1)
        w=tr[s:s+100*l][:,[7,9]]
        p=y[100*o:100*(o+l)];angle=p[:,1]+p[:,10]
        assert abs(p[:,2]-d*(np.sin(angle)-np.sin(p[:,1]))-p[:,9]).max()<1e-9
        return limits(angle,w,cold)
    v=np.vstack(poolmap(sorted(arms,key=lambda n:arms[n][0]),one,out))
    assert v.shape==(677400,5)
    return dict(data=dict(arms=arms,columns='m M r_min r_max first_exit_m',radius=h,reference=sha(f)),
       arrays=save(out,tag+'_LIMITS',v),inputs=files,frames=len(arms),labels_read=False)
