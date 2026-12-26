"""T1306. Explicit signed front residual transport by pilot chord length. No labels."""
from t1304_motion import *
P04=R/'t1304_front_chord'
def project(so,lo,po,ds,dl,pilot,steer,cold):
    y=np.array([.27,-.27])
    assert np.min(np.cos(steer))>0
    if cold:
        def wheel(s,l,p):
            return (s+1j*l)[:,None]+np.expm1(1j*p[:,None])*(.30+1j*y)
        old=wheel(so,lo,po);trial=wheel(so+ds,lo+dl,po+pilot)
        den=np.abs(old)
        assert (den>0.).all(),'Undefined direction on zero chord'
        unit=(old/den*np.exp(-1j*steer)).imag/np.cos(steer)
        target=unit*(np.abs(trial)-den)
        slope=np.tan(steer)
        A=(.30+y*slope).mean(1);B=(y-.30*slope).mean(1)
    else:
        def coords(s,l,p):
            h=-2*np.sin(.5*p[:,None])**2;v=np.sin(p[:,None])
            return s[:,None]+.30*h-y*v,l[:,None]+.30*v+y*h
        x0,y0=coords(so,lo,po);x1,y1=coords(so+ds,lo+dl,po+pilot)
        den=np.hypot(x0,y0)
        assert np.min(den)>0.,'Undefined direction on zero chord'
        slope=np.sin(steer)/np.cos(steer)
        increment=((x1-x0)*(x1+x0)+(y1-y0)*(y1+y0))/(np.hypot(x1,y1)+den)
        target=((y0-x0*slope)/den)*increment
        A=.30+.135*(slope[:,0]-slope[:,1]);B=-.15*(slope[:,0]+slope[:,1])
    wanted=target.mean(1)
    delta,_=roots(po,ds,dl-wanted,steer,cold)
    b=delta[:,2]
    assert np.max(abs(err(po,b,ds,dl,steer,cold).mean(1)-wanted))<1e-12
    assert (A*np.cos(po+b)-B*np.sin(po+b)>0).all()
    return b,target,A,B
def fixture():
    result=[]
    for p,l,r,s,k in [(0.,0.,0.,.0002,1.),(.001,.08,.10,.00035,1.2),(-.001,-.08,-.10,.0004,.9),(.004,.04,-.04,-.0002,1.3),(-.003,.25,.19,.0001,1.),(0.,-.23,-.28,.0002,1.5)]:
        po=np.array([p]);steer=np.array([[l,r]]);so=np.array([s]);lo=so*.15
        ds=so*(k-1);dl=lo*(k-1);pilot=po*(k-1)
        a=project(so,lo,po,ds,dl,pilot,steer,True)
        b=project(so,lo,po,ds,dl,pilot,steer,False)
        assert all(abs(i-j).max()<1e-12 for i,j in zip(a,b))
        if k==1:assert abs(a[0][0])<1e-12
        if p==0:assert np.max(abs(a[1]-(lo-np.tan(steer)*so)*(k-1)))<1e-12
        result.append([p,l,r,s,k,float(a[0][0])])
    return result
def forecast(out,tag,src):
    cold=tag=='FORECAST';files={}
    def data(d,key):
        p=d/(tag+'.json');v=load(p);assert not v['labels_read']
        files[rel(p)]=sha(p);files.update(v['arrays'])
        f=d/(tag+'_'+key+'.npy');assert rel(f) in v['arrays']
        return v,np.load(f,mmap_mode='r',allow_pickle=False)
    a0,y0=data(A,'YAW');p4,w4=data(P04,'YAW');i,tr=data(I,'TRACE');q0,q=data(Q,'DRIVE');v0,v=data(V,'DRIVE');u0,u=data(U,'LIMIT');verify(files)
    arms=u0['data']['arms'];assert len(arms)==610 and arms==a0['data']['arms']==p4['data']['arms']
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
        a4=w4[o*100:(o+l)*100]
        assert np.max(abs(a4[:,[0,1,2,4,6]]-np.c_[base,po,dl,dq,ds]))<1e-9
        assert np.max(abs(y0[100*o:100*(o+l),:4]-np.c_[base,po,so,lo]))<1e-9
        pilot=a4[:,10]
        b,forcing,ca,cb=project(so,lo,po,ds,dl,pilot,steer,cold)
        assert np.max(abs(b[:100]))<1e-9
        if cold:
            dr=dl-.30*(np.sin(po+b)-np.sin(po))
            adj=b.cumsum()[99::100]
            rates=np.angle(np.exp(1j*x[1:,[7,9]])*np.exp(-1j*steer))
        else:
            dr=dl-.6*np.sin(.5*b)*np.cos(po+.5*b)
            adj=b.reshape(-1,100).sum(1).cumsum()
            rates=np.diff(x[:,[7,9]],axis=0)
        assert abs(rates).max()<math.pi/2
        return initial[99::100]+adj,np.c_[dr,b,forcing,rates,ca,cb],np.c_[adj-pilot.cumsum()[99::100],adj-dx[99::100,2]]
    units=poolmap(sorted(arms,key=lambda n:arms[n][0]),one,out)
    pose=u[:,:7].copy();pose[:,2]=np.concatenate([x[0] for x in units])
    log=np.vstack([x[1] for x in units]);assert log.shape==(677400,8) and np.isfinite(log).all()
    diff=np.vstack([x[2] for x in units]);assert diff.shape==(6774,2)
    contrast=dict(peak_A04=float(abs(diff[:,0]).max()),peak_Q86=float(abs(diff[:,1]).max()),
                  peak_E=float(abs(log[:,2:4].mean(1)).max()))
    assert min(contrast.values())>1e-9,contrast
    resource(out);arr=np.column_stack([pose,engine(pose,cold)])
    assert arr.shape==(6774,199) and np.isfinite(arr).all()
    filesOut=save(out,tag+'_YAW',log);filesOut.update(save(out,tag+'_RAYS',arr))
    return dict(data=dict(arms=arms,contrast=contrast,columns='predicted_dr b e_left e_right dsteer_left dsteer_right A B, SI',
            rays='A06 xy yaw p0 p1, 96 ranges, 96 root codes',Q_tilt_available=False),frames=len(arr),
            inputs=files,arrays=filesOut,labels_read=False)
