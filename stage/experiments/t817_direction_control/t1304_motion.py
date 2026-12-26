"""T1304. Mean front chord residual closure. No scoring inputs."""
from t1300_motion import *
A=R/'t1300_axle_yaw'
G=R/'t1301a_rear_geometry'
P02=R/'t1302_signed_rear'
P03=R/'t1303_rear_lag'
def roots(po,ds,dl,steer,cold):
    y=np.array([.27,-.27])
    t=np.tan(steer) if cold else np.sin(steer)/np.cos(steer)
    assert np.min(np.cos(steer))>0
    a=.30+y*t;b=y-.30*t;c=t*ds[:,None]-dl[:,None]
    if cold:
        a,b,c=[np.column_stack([v,v.mean(1)]) for v in (a,b,c)]
        phase=np.arctan2(b,a)
        z=(a*np.sin(po[:,None])+b*np.cos(po[:,None])+c)/np.hypot(a,b)
        assert abs(z).max()<1.
        delta=np.arcsin(z)-phase-po[:,None]
    else:
        a,b,c=[np.c_[v,(v[:,0]+v[:,1])*.5] for v in (a,b,c)]
        u=a*np.cos(po[:,None])-b*np.sin(po[:,None])
        v=a*np.sin(po[:,None])+b*np.cos(po[:,None])
        disc=u*u-c*(2*v+c)
        assert u.min()>0 and disc.min()>0
        delta=2*np.arctan2(c,u+np.sqrt(disc))
    rear=estimate(po,dl,cold)
    extrema=np.c_[delta[:,:2],rear,np.zeros(len(rear))]
    lo=po+extrema.min(1);hi=po+extrema.max(1)
    assert np.max(abs(np.c_[lo,hi]))<math.pi/2 and a.min()>0
    for edge in (lo,hi):
        assert np.min(a*np.cos(edge[:,None])-b*np.sin(edge[:,None]))>0
    assert ((delta[:,2]>=delta[:,:2].min(1)-1e-12)&(delta[:,2]<=delta[:,:2].max(1)+1e-12)).all()
    return delta,rear
def err(po,dp,ds,dl,steer,cold):
    y=np.array([.27,-.27])
    if cold:
        rot=np.exp(1j*(po+dp))-np.exp(1j*po)
        move=(ds+1j*dl)[:,None]+rot[:,None]*(.3+1j*y)
        return (move*np.exp(-1j*steer)).imag/np.cos(steer)
    si=(2*np.cos(po+dp/2)*np.sin(dp/2))[:,None]
    co=(-2*np.sin(po+dp/2)*np.sin(dp/2))[:,None]
    return dl[:,None]+.3*si+y*co-np.tan(steer)*(ds[:,None]+.3*co-y*si)
def hull(po,dl,roots,cold):
    lower=roots.min(1);upper=roots.max(1)
    def r(x):
        if cold:return dl/.30-(np.sin(po+x)-np.sin(po))
        return dl/.30-2*np.cos(po+.5*x)*np.sin(.5*x)
    def beat(x):
        z=x.reshape(-1,100)
        return np.array([math.fsum(row) for row in z]) if cold else z.sum(1)
    rmin=beat(r(upper));rmax=beat(r(lower))
    return np.c_[rmin,rmax,rmin.cumsum(),rmax.cumsum(),beat(lower).cumsum(),beat(upper).cumsum()]
def fixture():
    checks=[]
    for p,left,right,s,h in [(0.,0.,0.,0.,0.),(.001,.08,.10,.0001,-.0002),(-.001,-.08,-.10,-.0001,.0002),(.004,.04,-.04,.0002,.0003),(-.003,.25,.19,0.,-.0001),(.003,-.23,-.28,-.0002,0.)]:
        # Manufacture a front-mean-preserving root h independently from complex wheel displacements.
        steer=np.tile([left,right],(100,1));po=np.full(100,p);ds=np.full(100,s)
        dl=-err(po,np.full(100,h),ds,np.zeros(100),steer,True).mean(1)
        for cold in (True,False):
            d,r=roots(po,ds,dl,steer,cold)
            assert np.max(abs(d[:,2]-h))<1e-12
            for j in (0,1):assert np.max(abs(err(po,d[:,j],ds,dl,steer,cold)[:,j]))<1e-12
            box=hull(po,dl,np.c_[d[:,:2],r],cold)[0]
            assert box[4]-1e-12<=100*h<=box[5]+1e-12
        checks.append([p,left,right,s,h])
    return checks
def forecast(out,tag,src):
    cold=tag=='FORECAST';files={}
    def data(d,key):
        p=d/(tag+'.json');v=load(p);assert not v['labels_read']
        files[rel(p)]=sha(p);files.update(v['arrays'])
        f=d/(tag+'_'+key+'.npy');assert rel(f) in v['arrays']
        return v,np.load(f,mmap_mode='r',allow_pickle=False)
    a0,y0=data(A,'YAW');i,tr=data(I,'TRACE');q0,q=data(Q,'DRIVE');v0,v=data(V,'DRIVE');u0,u=data(U,'LIMIT');verify(files)
    arms=u0['data']['arms'];assert len(arms)==610 and arms==a0['data']['arms']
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
        ds=sq-so;steer=x[:-1,[7,9]];dq=pq-po
        delta,old=roots(po,ds,dl,steer,cold);change=delta[:,2]
        eq=err(po,dq,ds,dl,steer,cold);e=err(po,change,ds,dl,steer,cold)
        assert np.max(abs(e.mean(1)))<1e-12 and np.max(abs(change[:100]))<1e-9
        for j0 in (0,1):assert np.max(abs(err(po,delta[:,j0],ds,dl,steer,cold)[:,j0]))<1e-12
        dr=dl-.30*(np.sin(pq)-np.sin(po))
        dh=dl-.30*(np.sin(po+change)-np.sin(po))
        assert np.max(abs(y0[100*o:100*(o+l)]-np.c_[base,po,so,lo,dl,dr,dq,old]))<1e-9
        small=hull(po,dl,delta[:,:2],cold)
        broad=hull(po,dl,np.c_[delta[:,:2],old],cold)
        if cold:adj=change.cumsum()[99::100];qsum=dq.cumsum()[99::100]
        else:adj=change.reshape(-1,100).sum(1).cumsum();qsum=dx[99::100,2]
        assert np.max(abs(dq.cumsum()-dx[:,2]))<1e-9
        # Change of mean E due to nonzero steering, evaluated at the computed root.
        term=dl+.30*(np.sin(po+change)-np.sin(po))
        bounds=np.c_[small,broad,adj-qsum,term.cumsum()[99::100]]
        return initial[99::100]+adj,np.c_[base,po,dl,dr,dq,old,ds,eq,dh,change],bounds
    units=poolmap(sorted(arms,key=lambda n:arms[n][0]),one,out)
    pose=u[:,:7].copy();pose[:,2]=np.concatenate([x[0] for x in units])
    log=np.vstack([x[1] for x in units]);assert log.shape==(677400,11)
    bounds=np.vstack([x[2] for x in units]);assert bounds.shape==(6774,14) and np.isfinite(bounds).all()
    contrast=dict(peak_delta=float(abs(bounds[:,12]).max()),peak_Q_mean_E=float(abs(log[:,7:9].mean(1)).max()),
                  peak_steering_term=float(abs(bounds[:,13]).max()))
    assert min(contrast.values())>1e-9,contrast
    resource(out);arr=np.column_stack([pose,engine(pose,cold)])
    assert arr.shape==(6774,199) and np.isfinite(arr).all()
    filesOut=save(out,tag+'_YAW',log);filesOut.update(save(out,tag+'_RAYS',arr))
    filesOut.update(save(out,tag+'_BOUNDS',bounds))
    return dict(data=dict(arms=arms,contrast=contrast,columns='dI dO dl_QO dr_QO dp_QO A00 ds_QO deltaEQ_left deltaEQ_right predicted_dr A04, SI',
            bounds='front, then front+rear: interval R/d, cumulative R/d, cumulative yaw (lo hi each); cumulative A04-Q increment, cumulative negative steering term m',
            rays='A04 xy yaw p0 p1, 96 ranges, 96 root codes',Q_tilt_available=False),frames=len(arr),
            inputs=files,arrays=filesOut,labels_read=False)
