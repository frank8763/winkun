"""T1302. Constrain the total rear chord with two wheel-implied yaw signs."""
from t1300_motion import *
from t1299_motion import curvature
A=R/'t1300_axle_yaw'
G=R/'t1301a_rear_geometry'
def project(dr,bk,cold):
    # Metric projection in R^100; only the sum is constrained.
    r=dr.reshape(-1,100);f=bk.reshape(-1,100,2)
    if cold:
        z=[]
        for x,y in zip(r,f):
            h=math.fsum(x)
            for k in y.T:
                a=math.fsum(k)
                if a==0. or a*h>0.:h=0.
            z.append(x+(h-math.fsum(x))/100.)
        return np.concatenate(z)
    mass=r.sum(1);imp=f.sum(1)
    s=np.sign(imp)
    pos=np.all(s>0.,axis=1);neg=np.all(s<0.,axis=1)
    target=pos*np.minimum(mass,0.)+neg*np.maximum(mass,0.)
    return (r-r.mean(1,keepdims=True)+target[:,None]*.01).ravel()
def fixture():
    ans=[]
    for j,l,r,t in [(0.,1,1,0.),(1.,-1,-1,1.),(-1.,1,1,-1.),(1.,1,1,0.),(1.,1,-1,0.),(-1.,0,1,0.)]:
        x=np.tile([j-.5,j+.5],50);k=np.tile([l,r],(100,1))
        for cold in (True,False):
            p=project(x,k,cold)
            assert abs(p.mean()-t)<1e-12 and abs(np.diff(p-x)).max()<1e-12
            assert np.max(abs(project(p,k,cold)-p))<1e-12
            assert np.max(abs(project(-x,-k,cold)+p))<1e-12
        ans.append([j,l,r,t])
    return ans
def forecast(out,tag,src):
    cold=tag=='FORECAST';files={}
    def data(d,key):
        p=d/(tag+'.json');v=load(p);assert not v['labels_read']
        files[rel(p)]=sha(p);files.update(v['arrays'])
        f=d/(tag+'_'+key+'.npy');assert rel(f) in v['arrays']
        return v,np.load(f,mmap_mode='r',allow_pickle=False)
    a0,a=data(A,'YAW');v0,v=data(V,'DRIVE');u0,u=data(U,'LIMIT');i0,tr=data(I,'TRACE');verify(files)
    arms=u0['data']['arms'];assert len(arms)==610 and arms==a0['data']['arms']
    def one(n):
        o,l=arms[n];h=i0['records'][n];w=v0['data']['arms'][n];s=h['start']
        assert s==w['start'] and h['ids']==w['ids']
        assert l==17-src['tasks'][n][0] and w['length']==h['length']==(l+1)*100
        j=slice(s,s+l*100);p=a[o*100:(o+l)*100]
        base,po,so,lo,dl,dr,dq,old=p.T
        u1,u0_=v[j,12:14].T
        b=(.0012*(((1+u1)/2)**2-((1+u0_)/2)**2) if cold else .0003*(u1-u0_)*(u1+u0_+2))
        bk=curvature(tr[j][:,[7,9]],cold)*b[:,None]
        dh=project(dr,bk,cold)
        change=estimate(po,dl-dh,cold)
        assert np.max(abs(dl-.30*(np.sin(po+change)-np.sin(po))-dh))<1e-9
        assert np.max(abs(change[:100]))<1e-9 and np.max(abs(old-estimate(po,dl,cold)))<1e-9
        initial=v[j,2][99::100]
        assert abs(initial-u[o:o+l,2]).max()<1.e-9
        if cold:theta=initial+np.cumsum(change)[99::100]
        else:theta=initial+change.reshape(-1,100).sum(1).cumsum()
        return theta,np.column_stack([base,po,dl,dr,dq,old,b,bk,dh,change])
    units=poolmap(sorted(arms,key=lambda n:arms[n][0]),one,out)
    pose=u[:,:7].copy();pose[:,2]=np.concatenate([x[0] for x in units])
    log=np.vstack([x[1] for x in units]);assert log.shape==(677400,11)
    resource(out);arr=np.column_stack([pose,engine(pose,cold)])
    assert arr.shape==(6774,199) and np.isfinite(arr).all()
    filesOut=save(out,tag+'_YAW',log);filesOut.update(save(out,tag+'_RAYS',arr))
    return dict(data=dict(arms=arms,columns='dI dO dl_QO dr_QO dp_QO A00 b bK_left bK_right projected_dr A02, SI',
            rays='A02 xy yaw p0 p1, 96 ranges, 96 root codes',Q_tilt_available=False),frames=len(arr),
            inputs=files,arrays=filesOut,labels_read=False)
