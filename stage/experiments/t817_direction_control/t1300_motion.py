"""T1300. Estimate yaw response from two sealed lateral chords. No labels."""
from t1178_control import *
from t1290_motion import poolmap,resource,save
from t1243_geometry import yaw
from t1288_rays import engine,I,Q,V
import numpy as np, math
U=R/'t1294_response_limit'
OLD=R/'t1298_micro_turn'
C=R/'t1299_curvature'
from t1299_motion import arc
def chord(xy,h,cold):
    if cold:
        a=np.exp(1j*h)
        c=np.diff(xy[:,0]+1j*xy[:,1])*a[:-1].conjugate()
        return c.real,c.imag,np.angle(a[1:]*a[:-1].conjugate())
    u,v=np.diff(xy,axis=0).T
    co,si=np.cos(h[:-1]),np.sin(h[:-1])
    return u*co+v*si,v*co-u*si,arc(np.diff(h),False)
def estimate(b,dl,cold):
    z=np.sin(b)+dl/.30
    assert abs(b).max()<math.pi/2 and abs(z).max()<1.
    return (np.arcsin(z) if cold else np.arctan2(z,np.sqrt((1-z)*(1+z))))-b
def fixture():
    ans=[]
    for p,d in [(0.,0.),(.001,.0001),(-.0006,.00015),(.00004,-.00015),(-.0005,-.0005),(.001,-.001)]:
        lat=.3*(math.sin(p+d)-math.sin(p))
        for cold in (True,False):
            t=np.array([math.pi,-math.pi+p])
            s,l,b=chord(np.array([[0.,0.],[-.0005,-lat]]),t,cold)
            v=estimate(b,l,cold)
            assert max(abs(v[0]-d),abs(s[0]-.0005),abs(l[0]-lat),abs(b[0]-p))<1e-12
        ans.append([p,d,lat])
    return ans
def forecast(out,tag,src):
    cold=tag=='FORECAST';files={}
    def data(d,key):
        p=d/(tag+'.json');v=load(p);assert not v['labels_read']
        files[rel(p)]=sha(p);files.update(v['arrays'])
        f=d/(tag+'_'+key+'.npy');assert rel(f) in v['arrays']
        return v,np.load(f,mmap_mode='r',allow_pickle=False)
    i,tr=data(I,'TRACE');q0,q=data(Q,'DRIVE');v0,v=data(V,'DRIVE');u0,u=data(U,'LIMIT');verify(files)
    arms=u0['data']['arms'];assert len(arms)==610
    def one(n):
        o,l=arms[n];a=q0['data']['arms'][n];b=v0['data']['arms'][n];h=i['records'][n]
        s=a['start'];assert b['start']==h['start']==s and a['ids']==b['ids']==h['ids']
        assert l==17-src['tasks'][n][0] and h['length']==(l+1)*100
        j=slice(s,s+l*100);x=tr[s:s+1+l*100,:13]
        if cold:
            w,f,g,t=x[:,3:7].T
            ho=np.angle(1.-2*(g*g+t*t)+2j*(w*t+f*g))
        else:ho=yaw(x)
        so,lo,po=chord(x[:,:2],ho,cold)
        assert abs(ho[0])<1e-9
        initial=v[j,2];base=arc(np.diff(initial,prepend=0.),cold)
        assert abs(initial[99::100]-u[o:o+l,2]).max()<1.e-9
        dx=q[j,14:17]
        assert abs(dx[:100]).max()<1e-9
        newxy=np.vstack((x[0,:2],x[1:,:2]+dx[:,:2]))
        newh=ho+np.r_[0.,dx[:,2]]
        sq,lq,pq=chord(newxy,newh,cold)
        assert abs(pq).max()<math.pi/2
        dl=lq-lo
        change=estimate(po,dl,cold)
        if cold:
            dr=(lq-.3*np.sin(pq))-(lo-.3*np.sin(po))
            theta=initial[99::100]+np.cumsum(change)[99::100]
        else:
            dr=dl-.6*np.cos((pq+po)/2)*np.sin((pq-po)/2)
            theta=initial[99::100]+change.reshape(-1,100).sum(1).cumsum()
        assert np.max(abs(np.cumsum(pq-po)-dx[:,2]))<1e-9
        return theta,np.column_stack([base,po,so,lo,dl,dr,pq-po,change])
    units=poolmap(sorted(arms,key=lambda n:arms[n][0]),one,out)
    pose=u[:,:7].copy();pose[:,2]=np.concatenate([x[0] for x in units])
    log=np.vstack([x[1] for x in units]);assert log.shape==(677400,8)
    resource(out);arr=np.column_stack([pose,engine(pose,cold)])
    assert arr.shape==(6774,199) and np.isfinite(arr).all()
    filesOut=save(out,tag+'_YAW',log);filesOut.update(save(out,tag+'_RAYS',arr))
    return dict(data=dict(arms=arms,columns='dI dO sO lO dl_QO dr_QO dp_QO dp_pred, SI units',
            rays='A00 xy yaw p0 p1, 96 ranges, 96 root codes',no_new_steering=True),frames=len(arr),
            inputs=files,arrays=filesOut,labels_read=False)
