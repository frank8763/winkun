"""T1299. Front wheel curvature from old steering only. No labels."""
from t1178_control import *
from t1290_motion import poolmap,resource,save
from t1243_geometry import yaw
from t1288_rays import engine,I,Q,V
import numpy as np, math
U=R/'t1294_response_limit'
OLD=R/'t1298_micro_turn'
def arc(x,cold):
    if cold:return np.angle(np.exp(1j*x))
    return np.arctan2(np.sin(x),np.cos(x))
def curvature(x,cold):
    if cold:
        y=np.tan(x);d=.60+y*[.27,-.27]
        assert np.min(d)>1e-9
        return y/d
    t=np.sin(x);c=np.cos(x);den=.6*c+t*np.array([.27,-.27])
    assert np.min(c)>0 and np.min(den/c)>1e-9
    return t/den
def increments(xy,h,cold):
    if cold:
        a=np.exp(1j*h)
        return (np.diff(xy[:,0]+1j*xy[:,1])*a[:-1].conjugate()).real,np.angle(a[1:]*a[:-1].conjugate())
    th=h[:-1]
    return np.einsum('ni,ni->n',np.diff(xy,axis=0),np.c_[np.cos(th),np.sin(th)]),arc(np.diff(h),False)
def fixture():
    ans=[]
    for k,d in [(0.,.0009),(.3,.001),(-.3,.00025),(.6,-.0007),(-.6,-.0008),(.12,0.)]:
        ang=np.arctan2(.6*k,1.-np.array([.27,-.27])*k)
        for cold in (True,False):
            val=curvature(ang,cold)
            assert abs(val-k).max()<1e-12 and abs(d*val.mean()-k*d)<1e-12
            s,t=increments(np.array([[0.,0.],[-d,0.]]),np.array([math.pi,-math.pi+d*k]),cold)
            assert abs(s[0]-d)<1e-12 and abs(t[0]-d*k)<1e-12
        ans.append([k,d,*ang.tolist()])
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
        j=slice(s,s+l*100);x=tr[s:s+1+l*100,:13];steer=x[:-1,[7,9]]
        if cold:
            w,f,g,t=x[:,3:7].T
            ho=np.angle(1.-2*(g*g+t*t)+2j*(w*t+f*g))
        else:ho=yaw(x)
        step,old=increments(x[:,:2],ho,cold)
        assert abs(ho[0])<1e-9
        initial=v[j,2];base=arc(np.diff(initial,prepend=0.),cold)
        assert abs(initial[99::100]-u[o:o+l,2]).max()<1.e-9
        extra=arc(np.diff(q[j,16],prepend=0.),cold)
        z=v[j,23];k=curvature(steer,cold)
        assert max(abs(z[:100]).max(),abs(extra[:100]).max())<1e-9
        delta=.5*k*z[:,None]
        if cold:theta=initial[99::100]+np.cumsum(delta.sum(1))[99::100]
        else:theta=initial[99::100]+delta.reshape(-1,100,2).sum((1,2)).cumsum()
        return theta,np.column_stack([base,old,step,k,z,delta,extra])
    units=poolmap(sorted(arms,key=lambda n:arms[n][0]),one,out)
    pose=u[:,:7].copy();pose[:,2]=np.concatenate([x[0] for x in units])
    log=np.vstack([x[1] for x in units]);assert log.shape==(677400,9)
    resource(out);arr=np.column_stack([pose,engine(pose,cold)])
    assert arr.shape==(6774,199) and np.isfinite(arr).all()
    filesOut=save(out,tag+'_YAW',log);filesOut.update(save(out,tag+'_RAYS',arr))
    return dict(data=dict(arms=arms,columns='dI dO sO kL kR z kL_z_half kR_z_half dQresponse, SI units',
            rays='C99 xy yaw p0 p1, 96 ranges, 96 root codes',old_only_steering=True),frames=len(arr),
            inputs=files,arrays=filesOut,labels_read=False)
