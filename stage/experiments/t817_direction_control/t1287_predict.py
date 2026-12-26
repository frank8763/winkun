"""V87. One signed displacement projection on sealed drive and pose forecasts."""
from t1178_control import *
from t1240_response import resource
from t1243_geometry import forward
from t1246_cross import save
from t1283_rays import scan_cold,scan_main
from t1285_predict import values,batch
from t1287_attribution import features,share
from concurrent.futures import ThreadPoolExecutor
import queue,math,numpy as np
B=R/'t1245_history_slip'
Q=R/'t1286_drive_increments'
ORIG=R/'t1285_common_clock'
PRE=R/'t1285a_common_clock_continuation'
COL='goal_dx goal_dy yaw s v cos distance H D_aux S_aux progress near drive prior_drive x_change y_change yaw_change fixed_steer Q_minus_I_near V_minus_I_near switch_Q switch_V axial_raw_m axial_limited_m'
def project(a,q):
    h=np.exp(1j*np.r_[0.,a[:-1,2]])
    delta=np.diff(np.r_[0j,q[:,14]+1j*q[:,15]])
    raw=(delta*np.conj(h)).real
    b=.0012*(((1+q[:,12])/2)**2-((1+q[:,13])/2)**2)
    z=np.clip(raw,np.minimum(0.,b),np.maximum(0.,b))
    return np.cumsum(z*h),raw,z
def project2(t,a,q):
    theta=t.cat([a.new_zeros((len(a),1)),a[:,:-1,2]],1)
    e=t.stack((theta.cos(),theta.sin()),2)
    d=q[:,:,14:16].diff(dim=1,prepend=q.new_zeros((len(q),1,2)))
    raw=(d*e).sum(2)
    u=q[:,:,12];old=q[:,:,13]
    bound=.0003*(u-old)*(u+old+2)
    z=t.sign(bound)*t.minimum((raw*t.sign(bound)).relu(),bound.abs())
    acc=e*z.unsqueeze(-1)
    step=1
    while step<acc.shape[1]:
        acc=t.cat((acc[:,:step],acc[:,step:]+acc[:,:-step]),1)
        step*=2
    return acc,raw,z
def fixture():
    import torch as t
    ans=[]
    for u,dx,target in [(0,.005,0),(1,.005,.0009),(-1,-.007,-.0003),(-1,.003,0)]:
        a=np.zeros((2,10));q=np.zeros((2,18));q[1,12]=u;q[1,14]=dx
        x,r,z=project(a,q);y,b,v=project2(t,t.tensor(a[None]),t.tensor(q[None]))
        assert abs(x[-1]-target)<1e-12 and abs(y[0,-1,0].item()-target)<1e-12
        m=np.asarray([float((k&1)+2*bool(k&2)+6*((k&3)==3)) for k in range(64)])
        assert all(max(abs(np.array(share(m,h))-[4,5,0,0,0,0]))<1e-12 for h in (False,True))
        ans.append(float(z[-1]))
    return ans
def reduce(a,q,w,p,sc,tail,raw,z):
    i,j,v=sc
    assert max(abs(j[:,6]*a[:,3]-q[:,11]))<1e-9
    flags=[np.any(x[:,4:6]!=i[:,4:6],axis=1) for x in (j,v)]
    return np.column_stack([w,p*a[:,3],v[:,6]*a[:,3],tail,(j[:,6]-i[:,6])*a[:,3],(v[:,6]-i[:,6])*a[:,3],*flags,raw,z])
def scalar(job):
    a,q,people,g=job
    change,raw,z=project(a,q)
    d=a[:,0]+1j*a[:,1]-change
    w=values(np.column_stack((d.real,d.imag,a[:,2:4],q[:,12])))
    p=-80*np.diff(np.r_[abs(complex(*g)),abs(d)]).clip(-.02,.02)
    def rays(r):
        return scan_cold(np.column_stack([g-r[:,:2],r[:,2],people]))
    tail=np.column_stack([q[:,12:14],change.real,change.imag,np.zeros(len(a)),q[:,17]])
    return reduce(a,q,w,p,[rays(r) for r in [a,q,w]],tail,raw,z)
def cuda(jobs):
    import torch as t
    def gpu(x):return t.as_tensor(np.stack(x),device='cuda',dtype=t.float64)
    a,q,people,g=map(gpu,zip(*jobs));n,L=a.shape[:2]
    change,raw,z=project2(t,a,q)
    r=t.cat([a[:,:,:2]-change,a[:,:,2:4],q[:,:,12:13]],2)
    w=batch(r.cpu().numpy())
    radius=t.cat([g[:,None],r[:,:,:2]],1).norm(dim=2)
    p=(-radius.diff(dim=1)).clamp(-.02,.02)*80
    def rays(x):
        pose=t.cat([g[:,None]-x[:,:,:2],x[:,:,2:3],people],2)
        return scan_main(pose.reshape(-1,7)).reshape(n,L,-1)
    scans=[rays(x) for x in [a,q,r]]
    tail=t.cat([q[:,:,12:14],change,a.new_zeros((n,L,1)),q[:,:,17:18]],2)
    av,qv,pv,tv,rv,zv=[x.cpu().numpy() for x in [a,q,p,tail,raw,z]]
    return [reduce(av[j],qv[j],w[j],pv[j],[x[j] for x in scans],tv[j],rv[j],zv[j]) for j in range(n)]
def pre(src,out,tag,parallel):
    cold=tag=='FORECAST';home=ORIG if cold else PRE
    files={};refs=[]
    for loc in (home,B,Q):
        f=loc/(tag+'.json');x=load(f);assert not x['labels_read']
        files[rel(f)]=sha(f);files.update(x['arrays']);refs.append(x)
    base,b,old=refs;meta=old['data'];verify(files)
    origin=np.load(home/(tag+'_CLOCK.npy'),mmap_mode='r')
    prev=np.load(Q/(tag+'_DRIVE.npy'),mmap_mode='r')
    arms=meta['arms'];assert len(arms)==610
    resource(out);traces=features(src,meta,cold)
    buf=np.full((738400,24),np.nan);result={};total=np.zeros(2)
    def read(n):
        a=arms[n];s=a['start'];length=a['length'];ref=base['data']['arms'][n]
        w=b['predictions'][n]
        assert a['ids']==w['ids']==ref['ids'] and s==ref['start'] and ref['goal']==a['goal']
        assert length==100*(18-src['tasks'][n][0])
        return origin[s:s+length],prev[s:s+length],forward(w['people'],length,cold).reshape(-1,4),np.array(a['goal'])
    cores=queue.SimpleQueue()
    for c in [8,9,10,11,12,13,15,24,25,26,27,28,29,31]:cores.put(c)
    def bind():os.sched_setaffinity(0,{cores.get()})
    with ThreadPoolExecutor(14,initializer=bind) as pool:
        for L in (1200,1300):
            ns=sorted(n for n in arms if arms[n]['length']==L)
            for i in range(0,len(ns),14):
                resource(out);keys=ns[i:i+14];jobs=list(pool.map(read,keys))
                vals=pool.map(scalar,jobs) if cold else cuda(jobs)
                for n,z in zip(keys,vals,strict=True):
                    a=arms[n];s=a['start'];q=a['ten'].copy()
                    assert abs(z[:100,14:17]).max()<1e-9 and np.array_equal(z[:,12:14],prev[s:s+L,12:14])
                    assert np.max(abs(z[:,23])-abs(z[:,22]))<1e-12
                    for j,h in [(0,10),(6,11),(1,7)]:
                        q[j]=math.fsum(z[:,h]) if cold else float(z[:,h].sum())
                    near0=base['data']['arms'][n]['ten'][6]
                    assert max(abs(z[:,18].sum()-a['ten'][6]+near0),abs(z[:,19].sum()-q[6]+near0))<1e-9
                    total+=abs(z[:,22:24]).sum(0)
                    buf[s:s+L]=z
                    result[n]=dict(start=s,length=L,ten=q,Q=math.fsum(q),ids=a['ids'],goal=a['goal'])
    assert len(result)==610
    groups={}
    for f,rows in meta['groups'].items():
        g=groups[f]={}
        for key,w in rows.items():
            ns=w['names'];h=g[key]=dict(names=ns,valid=w['valid'])
            if not w['valid']:continue
            t=[result[n]['ten'] for n in ns];co=[-1,1] if len(ns)==2 else [1,-1,-1,1]
            if cold:v=[math.fsum(a*b for a,b in zip(co,c)) for c in zip(*t)]
            else:v=(np.array(co)@np.array(t)).tolist()
            assert max(abs(v[j]-w['ten'][j]) for j in range(10) if j not in (0,1,6))<=1e-9
            h.update(ten=v,Q=math.fsum(v),I=w['Q'])
    return dict(inputs=files,arrays=save(out,tag+'_DRIVE',buf),data=dict(arms=result,groups=groups,changed_drives=meta["changed_drives"],traces=traces,absolute_m=total.tolist()),
                columns=COL,forecast_steps=len(buf),labels_read=False,internal_steps=2600,offline_actor_forwards=28)
