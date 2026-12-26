"""T1301. Drive projection and rear chord response. No score records."""
from t1178_control import *
from t1290_motion import poolmap,resource,save
from t1243_geometry import yaw
from t1288_rays import engine,I,Q,V
import numpy as np, math
U=R/'t1294_response_limit'
OLD=R/'t1298_micro_turn'
C=R/'t1299_curvature'
from t1299_motion import arc
from t1300_motion import estimate,chord
A=R/'t1300_axle_yaw'
def transfer(r,z,cold):
    r=r.reshape(-1,100);z=z.reshape(-1,100)
    if cold:
        g=np.array([math.fsum(a*b)/math.fsum(a*a) if np.any(a) else 0. for a,b in zip(r,z)])
    else:
        den=np.einsum('ij,ij->i',r,r)
        g=np.divide(np.einsum('ij,ij->i',z,r),den,out=np.zeros(len(r)),where=den!=0)
    assert np.min(g)>=-1e-12 and np.max(g)<=1+1e-12
    return np.repeat(g,100)
def fixture():
    ans=[]
    for r,z,c in [(0,0,0),(1,1,1),(-1,-1,1),(1,0,0),(2,1,.5),(-4,-1,.25)]:
        for cold in (True,False):
            g=transfer(np.full(100,float(r)),np.full(100,float(z)),cold)
            assert abs(g-c).max()<1e-12
            p=np.array([.001]);dl=.00001;dr=.00003
            a=estimate(p,dl-g*dr,cold)
            assert abs(dl-.3*(np.sin(a+p)-np.sin(p))-g*dr).max()<1e-12
        ans.append([r,z,c])
    return ans
def forecast(out,tag,src):
    cold=tag=='FORECAST';files={}
    def data(d,key):
        p=d/(tag+'.json');v=load(p);assert not v['labels_read']
        files[rel(p)]=sha(p);files.update(v['arrays'])
        f=d/(tag+'_'+key+'.npy');assert rel(f) in v['arrays']
        return v,np.load(f,mmap_mode='r',allow_pickle=False)
    a0,a=data(A,'YAW');v0,v=data(V,'DRIVE');u0,u=data(U,'LIMIT');verify(files)
    arms=u0['data']['arms'];assert len(arms)==610 and arms==a0['data']['arms']
    def one(n):
        o,l=arms[n];b=v0['data']['arms'][n];s=b['start']
        assert l==17-src['tasks'][n][0] and b['length']==(l+1)*100
        j=slice(s,s+l*100);v1=v[j];p=a[o*100:(o+l)*100]
        base,po,so,lo,dl,dr,dq,old=p.T
        r,z=v1[:,22:24].T
        gain=transfer(r,z,cold)
        change=estimate(po,dl-gain*dr,cold)
        assert np.max(abs(dl-.30*(np.sin(po+change)-np.sin(po))-gain*dr))<1e-9
        assert np.max(abs(change[:100]))<1e-9
        initial=v1[99::100,2]
        assert abs(initial-u[o:o+l,2]).max()<1.e-9
        if cold:theta=initial+np.cumsum(change)[99::100]
        else:theta=initial+change.reshape(-1,100).sum(1).cumsum()
        return theta,np.column_stack([base,po,lo,dl,dr,dq,gain,change])
    units=poolmap(sorted(arms,key=lambda n:arms[n][0]),one,out)
    pose=u[:,:7].copy();pose[:,2]=np.concatenate([x[0] for x in units])
    log=np.vstack([x[1] for x in units]);assert log.shape==(677400,8)
    resource(out);arr=np.column_stack([pose,engine(pose,cold)])
    assert arr.shape==(6774,199) and np.isfinite(arr).all()
    filesOut=save(out,tag+'_YAW',log);filesOut.update(save(out,tag+'_RAYS',arr))
    return dict(data=dict(arms=arms,columns='dI dO lO dl_QO dr_QO dp_QO gain dp_pred, SI units',
            rays='A01 xy yaw p0 p1, 96 ranges, 96 root codes',Q_tilt_available=False),frames=len(arr),
            inputs=files,arrays=filesOut,labels_read=False)
