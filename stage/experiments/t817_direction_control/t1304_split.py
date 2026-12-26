"""T1304. Scoring-only comparison against the two independent T1301A ledgers."""
from t1304_motion import *
EPS=1e-10
def breakdown(out,role,spans,ref,ix,truth,basepred,candidate,focus):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    assert (out/'SEAL.json').is_file()
    src=np.load(G/(role+'_GEOMETRY.npy'),mmap_mode='r')
    p=np.load(out/(tag+'_YAW.npy'),mmap_mode='r').reshape(6774,100,11)[ix].reshape(-1,11)
    assert src.shape==(497500,15)
    assert np.max(abs(src[:,8]-p[:,3]/.30))<1e-9 and np.max(abs(src[:,2]-p[:,5]))<1e-9
    assert np.max(abs(src[:,9]-p[:,4]))<1e-9
    # Order in SI. Last three columns reconstruct the corrected yaw error.
    t=src[:,0];e=p[:,10];d=p[:,9]/.30
    lim=np.load(out/(tag+'_BOUNDS.npy'),mmap_mode='r')[ix]
    data=np.column_stack([t,p[:,5],e,src[:,1],src[:,8],d,src[:,3],src[:,4],p[:,7:9]/.30,
        src[:,10]+src[:,11],d-src[:,1],src[:,14]+p[:,5]-e-d])
    assert data.shape==(497500,13) and np.max(abs(t-e-data[:,10:].sum(1)))<1e-9
    ns=sorted((n for n in spans if len(spans[n])),key=lambda n:spans[n][0])
    assert np.array_equal(np.concatenate([spans[n] for n in ns]),np.arange(4975))
    if cold:
        def one(n):
            m=data.reshape(-1,100,13)[spans[n]]
            b=np.array([[math.fsum(u) for u in row.T] for row in m])
            h=np.array([[math.fsum(u) for u in row.T] for row in m.reshape(-1,50,13)]).reshape(-1,2,13)
            return h,b,np.cumsum(b,axis=0)
        halves,beats,cum=[np.vstack(y) for y in zip(*poolmap(ns,one,out))]
    else:
        import torch as th
        resource(out)
        q=th.as_tensor(data,device='cuda',dtype=th.float64)
        h=q.reshape(-1,2,50,13).sum(2);b=h.sum(1)
        c=th.cat([x.cumsum(0) for x in b.split([len(spans[n]) for n in ns])])
        halves,beats,cum=[x.cpu().numpy() for x in (h,b,c)]
    assert abs(arc(truth[:,2]-basepred[:,2],cold)-cum[:,0]).max()<1e-9
    assert abs(arc(truth[:,2]-candidate[:,2],cold)-(cum[:,0]-cum[:,2])).max()<1e-9
    assert np.max(abs(cum[:,0]-cum[:,2]-cum[:,10:].sum(1)))<1e-9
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
    def excluded(v,lo,hi):
        # outward padding for arithmetic, never used for candidate scores
        l=v-abs(v)*.5;r=v+abs(v)*.5
        gap=np.maximum(l-hi,lo-r)
        return (abs(v)>EPS)&(gap>1e-9),gap
    def audit_box(box):
        noR,rg=excluded(beats[:,3],box[:,0],box[:,1])
        noY,yg=excluded(cum[:,0],box[:,4],box[:,5])
        for x,j in [(beats[:,5],0),(cum[:,5],2),(cum[:,2],4)]:
            assert np.all((box[:,j]-1e-9<=x)&(x<=box[:,j+1]+1e-9))
        enclosure=dict(rear_excluded=int(noR.sum()),yaw_excluded=int(noY.sum()),
            rear_active=int((abs(beats[:,3])>EPS).sum()),yaw_active=int((abs(cum[:,0])>EPS).sum()),
            joint_excluded=int((noR|noY).sum()),paired_rows=len(cum))
        return enclosure,np.c_[rg,yg],np.c_[noR,noY]
    front,gf,xf=audit_box(lim[:,:6])
    broad,gb,xb=audit_box(lim[:,6:12])
    assert not np.any(xb&~xf)
    assert np.max(lim[:,6:12:2]-lim[:,:6:2])<1e-9 and np.max(lim[:,1:6:2]-lim[:,7:12:2])<1e-9
    enclosure=dict(front=front,front_rear=broad)
    cases={}
    for key,(n,i) in focus.items():
        ids=spans[n];assert i in ids
        ii=ids[ids<=i];z=cum[i];y,b,h=z[:3]
        cases[key]=dict(label=int(i),name=n,beat=len(ii)+1,totals=z.tolist(),
            same_half=bool(y*h>0 and abs(y-h)<=abs(y)/2),after=float(y-h),
            bounds=lim[ii].tolist(),
            gaps=np.c_[gf[ii],gb[ii]].tolist(),impossible=np.c_[xf[ii],xb[ii]].tolist(),
            segments=beats[ii].tolist(),halves=halves[ii].tolist(),cumulative=cum[ii].tolist())
    w=cases['B'];assert w['beat']==7 and w['label']==2219 and cases['B2']['beat']==11
    tests=[]
    for beat in (4,5):
        x=w['segments'][beat-2];r,q,d=x[3:6]
        tests.append(bool(r*d>0 and abs(r-d)<=abs(r)/2))
    return dict(within=within,across=across,enclosure=enclosure,all=assess(cum),increments=assess(beats),cases=cases,B4_segments=tests,
       closure=float(abs(cum[:,0]-cum[:,2]-cum[:,10:].sum(1)).max()),
       columns='dYaw_TI A00 A04 dR_TO/d dR_QO/d Rhat/d dR3_TO/d -dH_TO/d deltaEQ_left/d deltaEQ_right/d baseline_and_lateral projected_rear_error nonlinear_remainder',
       units='rad or m/m. Signs same, opposite, neutral. Yaw U94 A00 A04. Rear zero Q86 A04.',
       labels_clock='100 steps per T1288 label, first segment ends at observation beat 2',
       new_steer_measured=False),save(out,role+'_YAW_PARTS',data)
