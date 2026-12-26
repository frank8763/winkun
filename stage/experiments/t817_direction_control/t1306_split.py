"""T1306. Scoring-only comparison against the two independent T1301A ledgers."""
from t1306_motion import *
EPS=1e-10
def breakdown(out,role,spans,ref,ix,truth,basepred,candidate,focus):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    assert (out/'SEAL.json').is_file()
    src=np.load(G/(role+'_GEOMETRY.npy'),mmap_mode='r')
    p=np.load(P04/(tag+'_YAW.npy'),mmap_mode='r').reshape(6774,100,11)[ix].reshape(-1,11)
    assert src.shape==(497500,15)
    assert np.max(abs(src[:,8]-p[:,3]/.30))<1e-9 and np.max(abs(src[:,2]-p[:,5]))<1e-9
    assert np.max(abs(src[:,9]-p[:,4]))<1e-9
    # Order in SI. Last three columns reconstruct the corrected yaw error.
    new=np.load(out/(tag+'_YAW.npy'),mmap_mode='r').reshape(6774,100,8)[ix].reshape(-1,8)
    t=src[:,0];e=new[:,1];d=new[:,0]/.30
    po=p[:,1];pilot=p[:,10];pa=po+pilot;A,B=new[:,6:8].T
    # Inverse diagnostic only. No substitution into motion or ray generation.
    want=np.sin(po)+p[:,2]/.30-src[:,1]
    assert abs(want).max()<1 and abs(po+t).max()<math.pi/2
    if cold:
        def need(q):
            z=np.exp(1j*q)-np.exp(1j*pa)
            return (A*z.imag+B*z.real)/.30
        yr=need(po+t);rr=need(np.arcsin(want))
    else:
        h=(t-pilot)*.5
        yr=2*np.sin(h)*(A*np.cos(pa+h)-B*np.sin(pa+h))/.30
        rr=(A*(want-np.sin(pa))+B*(np.sqrt((1+want)*(1-want))-np.cos(pa)))/.30
    force=new[:,2:4].mean(1)/.30
    assert np.max(abs(force-(A*(np.sin(po+e)-np.sin(pa))+B*(np.cos(po+e)-np.cos(pa)))/.30))<1e-9
    data=np.column_stack([t,p[:,5],e,src[:,1],src[:,8],d,src[:,3],src[:,4],p[:,7:9]/.30,
        src[:,10]+src[:,11],d-src[:,1],src[:,14]+p[:,5]-e-d,force,yr,rr,pilot,p[:,9]/.30])
    assert data.shape==(497500,18) and np.max(abs(t-e-data[:,10:13].sum(1)))<1e-9
    ns=sorted((n for n in spans if len(spans[n])),key=lambda n:spans[n][0])
    assert np.array_equal(np.concatenate([spans[n] for n in ns]),np.arange(4975))
    if cold:
        def one(n):
            m=data.reshape(-1,100,18)[spans[n]]
            b=np.array([[math.fsum(u) for u in row.T] for row in m])
            h=np.array([[math.fsum(u) for u in row.T] for row in m.reshape(-1,50,18)]).reshape(-1,2,18)
            return h,b,np.cumsum(b,axis=0)
        halves,beats,cum=[np.vstack(y) for y in zip(*poolmap(ns,one,out))]
    else:
        import torch as th
        resource(out)
        q=th.as_tensor(data,device='cuda',dtype=th.float64)
        h=q.reshape(-1,2,50,18).sum(2);b=h.sum(1)
        c=th.cat([x.cumsum(0) for x in b.split([len(spans[n]) for n in ns])])
        halves,beats,cum=[x.cpu().numpy() for x in (h,b,c)]
    assert abs(arc(truth[:,2]-basepred[:,2],cold)-cum[:,0]).max()<1e-9
    assert abs(arc(truth[:,2]-candidate[:,2],cold)-(cum[:,0]-cum[:,2])).max()<1e-9
    assert np.max(abs(cum[:,0]-cum[:,2]-cum[:,10:13].sum(1)))<1e-9
    def assess(m):
        y,old,new,r,q,d,r3,tilt=m[:,:8].T
        def mae(x):return float(abs(x).mean())
        def direction(x):
            active=(abs(x)>EPS)&(abs(r)>EPS)
            return [int((active&(x*r>0)).sum()),int((active&(x*r<0)).sum()),int((~active).sum())]
        return dict(n=len(m),yaw=[mae(y),mae(y-old),mae(y-new)],
          rear=[mae(r),mae(r-q),mae(r-d)],rear3=[mae(r3),mae(r3-q),mae(r3-d)],
          signs=[direction(q),direction(d)],changed=int((abs(q-d)>EPS).sum()),
          yaw_gain=int((abs(y-new)+EPS<abs(y-old)).sum()),yaw_loss=int((abs(y-old)+EPS<abs(y-new)).sum()),
          rear_gain=int((abs(r-d)+EPS<abs(r-q)).sum()),rear_loss=int((abs(r-q)+EPS<abs(r-d)).sum()))
    assert np.max(abs(halves[:,:,3]-halves[:,:,6]-halves[:,:,7]))<1.e-9
    def signs(u,v):
        active=(abs(u)>EPS)&(abs(v)>EPS)
        return [int((active&(u*v>0)).sum()),int((active&(u*v<0)).sum()),int((~active).sum())]
    def transitions(left,right):
        assert len(left)==len(right)
        a=left[:,3];r=right[:,3];q=right[:,4];f=right[:,5]
        improve=abs(r-f)+EPS<abs(r-q);harm=abs(r-q)+EPS<abs(r-f)
        return dict(n=len(a),plane=signs(a,r),body=signs(left[:,6],right[:,6]),
              tilt_vs_body=signs(right[:,6],right[:,7]),predicted_prev=signs(left[:,4],r),
              gain=int(improve.sum()),loss=int(harm.sum()),
              half_mae=[float(abs(r-x).mean()) for x in (0.,q,f)])
    within=transitions(halves[:,0],halves[:,1])
    jj=np.concatenate([spans[n][1:] for n in ns]);assert len(jj)==4367
    across=transitions(halves[jj-1,1],halves[jj,0])
    def residual(m):
        f=m[:,13]
        def view(q):
            def mean(u):return float(abs(u).mean()) if len(u) else None
            return dict(direction=signs(f,q),zero=mean(q),model=mean(f-q),
                        gain=int((abs(f-q)+EPS<abs(q)).sum()),loss=int((abs(q)+EPS<abs(f-q)).sum()))
        return dict(n=len(m),yaw=view(m[:,14]),rear=view(m[:,15]))
    def strata(x,y):
        valid=(abs(x)>EPS)&(abs(y)>EPS)
        plans=[valid&(x*y>0),valid&(x*y<0),~valid]
        assert sum(int(mask.sum()) for mask in plans)==len(data)
        return {key:residual(data[mask]) for key,mask in zip(['same','opposite','neutral'],plans)}
    transport=dict(step=residual(data),half=residual(halves.reshape(-1,18)),beat=residual(beats),prefix=residual(cum),
        steer_yaw=strata(new[:,4:6].mean(1),po),left_right=strata(new[:,4],new[:,5]))
    def mae(a):return float(np.mean(abs(a)))
    baseline=dict(yaw=mae(cum[:,0]-cum[:,16]),rear=mae(beats[:,3]-beats[:,17]),
                  across=mae(halves[jj,0,3]-halves[jj,0,17]))
    cases={}
    for key,(n,i) in focus.items():
        ids=spans[n];assert i in ids
        ii=ids[ids<=i];z=cum[i];y,b,h=z[:3]
        cases[key]=dict(label=int(i),name=n,beat=len(ii)+1,totals=z.tolist(),
            same_half=bool(y*h>0 and abs(y-h)<=abs(y)/2),after=float(y-h),
            segments=beats[ii].tolist(),halves=halves[ii].tolist(),cumulative=cum[ii].tolist())
    w=cases['B'];assert w['beat']==7 and w['label']==2219 and cases['B2']['beat']==11
    tests=[]
    for beat in (4,5):
        x=w['segments'][beat-2];r,q,d=x[3:6]
        tests.append(bool(r*d>0 and abs(r-d)<=abs(r)/2))
    return dict(within=within,across=across,transport=transport,baseline=baseline,all=assess(cum),increments=assess(beats),cases=cases,B4_segments=tests,
       closure=float(abs(cum[:,0]-cum[:,2]-cum[:,10:13].sum(1)).max()),
       columns='dYaw_TI A00 A06 dR_TO/d dR_QO/d Rhat/d dR3_TO/d -dH_TO/d deltaEQ_left/d deltaEQ_right/d baseline_and_lateral projected_rear_error nonlinear_remainder mean_e/d required_yaw/d required_rear/d A04 A04_rear/d',
       units='rad or m/m. Signs same, opposite, neutral. Yaw U94 A00 A06. Rear zero Q86 A06.',
       labels_clock='100 steps per T1288 label, first segment ends at observation beat 2',
       new_steer_measured=False),save(out,role+'_YAW_PARTS',data)
