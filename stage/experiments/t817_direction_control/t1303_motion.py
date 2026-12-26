"""T1303. Single causal rear-chord average. Enclose all 50-tap convex filters before scoring."""
from t1300_motion import *
A=R/'t1300_axle_yaw'
G=R/'t1301a_rear_geometry'
P02=R/'t1302_signed_rear'
def delayed(x,cold):
    assert len(x)%100==0
    # x in metres. No cross-arm state. One output per physical step.
    if cold:
        f=np.convolve(x,np.full(50,.02))[:len(x)]
        residual=np.convolve(x,np.arange(49,0,-1)/50.)[:len(x)]
        windows=np.lib.stride_tricks.sliding_window_view(np.pad(x,(49,0)),50)
        masses=windows.reshape(-1,100,50).sum(1)
        cap=np.max(abs(windows),axis=1)
    else:
        pre=np.r_[np.zeros(50),x.cumsum()]
        f=(pre[50:]-pre[:-50])*.02
        residual=(x-f).cumsum()
        ends=np.arange(100,len(x)+1,100)[:,None]+np.arange(50)
        masses=pre[ends]-pre[ends-100]
        from collections import deque
        q=deque();peak=[]
        for j,v in enumerate(abs(x)):
            while q and q[0][0]<=j-50:q.popleft()
            while q and q[-1][1]<=v:q.pop()
            q.append((j,v));peak.append(q[0][1])
        cap=np.array(peak)
    incoming=np.r_[0.,residual[:-1]]
    assert np.max(abs(x+incoming-residual-f))<1e-12
    assert np.max(abs(masses.mean(1)-f.reshape(-1,100).sum(1)))<1e-12
    return f,incoming,residual,cap,masses
def enclose(po,dl,old,cap,m,cold):
    z=np.abs(np.sin(po)+dl/.30)+cap/.30
    assert z.max()<1.
    if cold:
        b=(1./np.sqrt(1.-z*z)-1.)*cap/.30
        err=np.cumsum(b)[99::100]
        y=np.cumsum(old)[99::100]
    else:
        u=np.sqrt((1.-z)*(1.+z))
        b=z*z*cap/(.30*u*(1.+u))
        err=b.reshape(-1,100).sum(1).cumsum()
        y=old.reshape(-1,100).sum(1).cumsum()
    c=m.cumsum(0)/.30
    return np.c_[m.min(1)/.30,m.max(1)/.30,c.min(1),c.max(1),
                 y-c.max(1)-err,y-c.min(1)+err,err]
def fixture():
    examples=[]
    for j,t in [(0,1.),(48,-1.),(49,1.),(99,-1.),(100,1.),(199,-1.)]:
        x=np.zeros(200);x[j]=1e-5*t
        for cold in (True,False):
            f,i,o,cap,m=delayed(x,cold)
            goal=x[j]*((np.arange(200)>=j)&(np.arange(200)<j+50))/50.
            assert np.max(abs(f-goal))<1e-13 and abs(f.sum()+o[-1]-x[j])<1e-13
            zero=np.zeros(200)
            l=enclose(zero,zero,zero,cap,m,cold)
            y=estimate(zero,-f,cold).cumsum()[99::100]
            assert ((l[:,4]-1e-12<=y)&(y<=l[:,5]+1e-12)).all()
            assert np.max(abs(delayed(zero,cold)[0]))==0.
        examples.append([j,t])
    return examples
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
        dh,ei,eo,cap,masses=delayed(dr,cold)
        bounds=enclose(po,dl,old,cap,masses,cold)
        assert np.max(abs(estimate(po,dl-dr,cold)-dq))<1e-9
        change=estimate(po,dl-dh,cold)
        assert np.max(abs(dl-.30*(np.sin(po+change)-np.sin(po))-dh))<1e-9
        assert np.max(abs(change[:100]))<1e-9 and np.max(abs(old-estimate(po,dl,cold)))<1e-9
        initial=v[j,2][99::100]
        assert abs(initial-u[o:o+l,2]).max()<1.e-9
        if cold:theta=initial+np.cumsum(change)[99::100]
        else:theta=initial+change.reshape(-1,100).sum(1).cumsum()
        correction=theta-initial
        assert ((bounds[:,4]-1e-10<=correction)&(correction<=bounds[:,5]+1e-10)).all()
        return theta,np.column_stack([base,po,dl,dr,dq,old,cap,ei,eo,dh,change]),bounds
    units=poolmap(sorted(arms,key=lambda n:arms[n][0]),one,out)
    pose=u[:,:7].copy();pose[:,2]=np.concatenate([x[0] for x in units])
    log=np.vstack([x[1] for x in units]);assert log.shape==(677400,11)
    resource(out);arr=np.column_stack([pose,engine(pose,cold)])
    assert arr.shape==(6774,199) and np.isfinite(arr).all()
    filesOut=save(out,tag+'_YAW',log);filesOut.update(save(out,tag+'_RAYS',arr))
    bounds=np.vstack([x[2] for x in units]);assert bounds.shape==(6774,7) and np.isfinite(bounds).all()
    filesOut.update(save(out,tag+'_BOUNDS',bounds))
    return dict(data=dict(arms=arms,columns='dI dO dl_QO dr_QO dp_QO A00 max_abs_dr E_in E_out filtered_dr A03, SI',
            bounds='lo hi interval R/d, lo hi cumulative R/d, lo hi cumulative yaw correction, nonlinear allowance',
            rays='A03 xy yaw p0 p1, 96 ranges, 96 root codes',Q_tilt_available=False),frames=len(arr),
            inputs=files,arrays=filesOut,labels_read=False)
