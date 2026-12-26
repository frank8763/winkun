"""T1269. Forecast a continuation travel correction from observed packets only."""
from t1178_control import *
from t1240_response import resource,extract
from t1246_cross import save
from t1259_inertia import metric
from t1184_wheel import wheel_contract
import math,numpy as np,mujoco as mj
P=R/'t1252_scan_clock'
D0=R/'t1260_chord_residual'
I=R/'t1259_inertia_projection'
E0=R/'t1262_survival_clock'
K=R/'t1268_relative_progress'
H=[2,3,4]; W=[10,11]; T=H+W
def solve(m,aux,q,diff,cold):
    A,rows=metric(m,aux,q,cold)
    base=aux.xmat[1].reshape(3,3)
    up=np.array([0.,0.,1.]);axis=base[:,1]
    f=np.cross(axis,up);f/=np.linalg.norm(f)
    radius=up-axis*axis[2];radius*=-.12/np.linalg.norm(radius)
    J=np.zeros((2,m.nv));geom=np.zeros_like(J)
    for i,b in enumerate([6,7]):
        r=aux.xpos[b]+radius
        jac=np.zeros((3,m.nv));mj.mj_jac(m,aux,jac,None,r,b)
        J[i]=f@jac
        geom[i,:3]=f
        geom[i,3:6]=np.cross(base.T@(r-aux.xpos[1]),base.T@f)
        geom[i,W[i]]=-.12
    err=float(abs(J-geom).max())
    assert err<=1e-9
    u=diff.copy();u[T]=0.
    M=A[np.ix_(T,T)]
    assert np.linalg.eigvalsh(M).min()>0.
    if cold:
        # Rigid-body point velocity and equality-constrained Lagrangian.
        G=geom[:,T]
        mat=np.block([[M,G.T],[G,np.zeros((2,2))]])
        rhs=np.r_[-np.vstack((rows,A[W]))@u,-geom@u]
        alt=np.linalg.solve(mat,rhs)[:5]
    else:
        # Dual solve with the MuJoCo point Jacobian.
        G=J[:,T]
        free=np.linalg.solve(M,-A[T]@u)
        inv=np.linalg.solve(M,G.T)
        alt=free-inv@np.linalg.solve(G@inv,G@free+J@u)
    # Both write the same last bits, eliminating the two wheel increments.
    B=np.eye(m.nv)[:,H]
    B[W]=np.linalg.solve(J[:,W],-J@B)
    u[W]=np.linalg.solve(J[:,W],-J@u)
    sol=u+B@np.linalg.solve(B.T@A@B,-B.T@A@u)
    audit=[err,float(abs(alt-sol[T]).max()),float(abs(J@sol).max()),float(abs(B.T@A@sol).max())]
    assert max(audit)<=1e-9
    return sol[T],audit
def fixture():
    from t1178_engine import vehicle
    m,_=vehicle();wheel_contract(m);aux=mj.MjData(m)
    cases=[]
    for i,theta in enumerate([0.,0.,.12]):
        q=m.qpos0.copy();q[:7]=[0,0,.24,math.cos(theta/2),0,math.sin(theta/2),0]
        q[7]=.15;q[9]=.13
        diff=np.zeros(m.nv);diff[0]=.04*i
        if i==2:diff[[1,5,6,7,8,9]]=[.02,.15,.14,.05,-.12,.35]
        x,e=solve(m,aux,q,diff,True);y,h=solve(m,aux,q,diff,False)
        assert max(abs(x-y))<=1e-9
        if i==0:assert np.all(x==0.)
        if i==1:assert abs(x[3]-x[4])<1e-9 and abs(x[3])>1e-10
        if i==2:assert abs(x[3]-x[4])>1e-10
        cases.append(dict(delta=x.tolist(),independent=e,main=h))
    return cases
def worker(jobs,cold,out):
    if cold:import t1245_cold as engine
    else:import t1245_main as engine
    m,lim=engine.vehicle();wheel_contract(m);aux=mj.MjData(m)
    result={}
    for z,(n,k,folder,ids,actions) in enumerate(jobs):
        if z%5==0:resource(out)
        with (ROOT/folder/'decisions.jsonl').open('rb') as fd:seq,act,hashes=extract(fd,k,cold)
        assert hashes==ids and engine.packet_index(seq)==k and act.astype('f4').tolist()==actions[0]
        d=engine.fresh(m);checks=[]
        for j,row in enumerate(seq):
            if j or k==6:
                engine.apply(d,row[117:119],lim,cold)
                if cold:
                    for _ in range(100):mj.mj_step(m,d)
                else:mj.mj_step(m,d,nstep=100)
            q=d.qpos.copy();v=d.qvel.copy()
            engine.update(d,row);engine.wheel(d,q,v)
            delta,check=solve(m,aux,d.qpos,d.qvel-v,cold)
            d.qvel[T]=v[T]+delta
            checks.append(check)
        assert len(checks)==6 and len(actions)==18-k and abs(d.time-.2*k)<1e-10
        state=[d.qpos[:13].tolist(),d.qvel[:12].tolist()]
        start=d.qpos[11:13].copy();wheel=np.empty((len(actions)*100,2))
        for i,cmd in enumerate(actions):
            engine.apply(d,cmd,lim,cold)
            for j in range(100):
                mj.mj_step(m,d)
                wheel[100*i+j]=d.qpos[11:13]
        assert abs(d.time-3.6)<1e-10 and not np.any(d.warning.number) and np.isfinite(wheel).all()
        result[n]=(120*(wheel-start),state,np.max(checks,axis=0).tolist())
    return result
def readout(d,wheel,old,before,goal,cold):
    if cold:
        delta=wheel-120*(old[1:]-old[0])
        x=np.zeros(len(d))
        x[101:]=.0005*((delta[100:,0]-delta[99,0])+(delta[100:,1]-delta[99,1]))
        z=complex(*goal)-(d[:,0]+1j*d[:,1])
        p=80*np.clip(-np.diff(np.column_stack([abs(z),abs(z-x)]),axis=0),-.02,.02)*before[:,None]
        base,new=map(math.fsum,p.T)
        return np.column_stack([wheel,delta,x[1:],p[:,1]]),base,new
    import torch as t
    def cast(a):return t.as_tensor(a,device='cuda',dtype=t.float64)
    u=cast(wheel);delta=u-120*cast(old).diff(dim=0).cumsum(0)
    x=t.zeros(len(d),device='cuda',dtype=t.float64)
    x[101:]=(delta[100:]-delta[99]).mean(1)/1000
    vec=cast(goal)-cast(d[:,:2])
    r=t.stack((vec,vec-t.stack([x,t.zeros_like(x)],1)),dim=1).norm(dim=2)
    p=80*(r[:-1]-r[1:]).clamp(-.02,.02)*cast(before)[:,None]
    return t.column_stack([u,delta,x[1:],p[:,1]]).cpu().numpy(),*p.sum(0).tolist()
def pre(src,out,tag,parallel):
    cold=tag=='FORECAST';meta=[];files={}
    for base in [P,D0,I,E0,K]:
        path=base/(tag+'.json');v=load(path);assert not v['labels_read']
        files[rel(path)]=sha(path);files.update(v.get('arrays',{}));meta.append(v)
    verify(files);p,d,i,e,k0=meta;k0=k0['data']
    dt,it=[np.load(base/(tag+'_TRACE.npy'),mmap_mode='r',allow_pickle=False) for base in [D0,I]]
    surv=np.load(E0/(tag+'_SURVIVAL.npy'),mmap_mode='r',allow_pickle=False)
    jobs=[];pos=0
    for n,(k,folder) in sorted(src['tasks'].items()):
        u,a,b=[m['records'][n] for m in (p,d,i)]
        assert a['valid']==b['valid']==u['valid']==e['arms'][n]['valid']==(n in k0['arms'])
        if not u['valid']:continue
        assert a['start']==b['start']==e['arms'][n]['start']==pos and k==k0['arms'][n]['k']
        assert a['ids']==b['ids']==u['ids'] and a['length']==b['length']==100*(18-k)
        jobs.append((n,k,folder,u['ids'],u['actions']));pos+=a['length']
    assert pos==738400 and len(jobs)==610 and surv.shape==(pos,)
    rows={n:z for part in parallel(out,tag,cold,jobs) for n,z in part.items()}
    assert set(rows)==set(k0['arms'])
    buf=np.empty((pos,6));arms={}
    for j,(n,k,*_) in enumerate(jobs):
        if j%40==0:resource(out)
        w,state,diag=rows.pop(n);v=k0['arms'][n]
        a,b=[m['records'][n] for m in (d,i)];s=a['start'];end=s+a['length']
        q=np.vstack([dt[s:end,:13],a['last']])
        iw=np.vstack([it[s:end,11:13],b['last'][11:13]])
        before=np.r_[1.,surv[s:end-1]]
        z,base,new=readout(q,w,iw,before,np.array(v['goal'])/1000,cold)
        assert abs(base-v['ten'][0])<=1e-9 and not np.any(z[:100,4])
        assert abs(np.array(v['track'])[:,5:7]-(z[99::100,:2]-z[99::100,2:4])).max()<=1e-9
        ten=v['ten'].copy();ten[0]=new
        arms[n]=dict(k=k,ten=ten,G=math.fsum(ten),wheel=z[99::100,:2].tolist(),delta=z[99::100,2:4].tolist(),
                     state=state,audit=diag,start=s,length=end-s)
        buf[s:end]=z
    groups={}
    for field,prior in k0['groups'].items():
        g=groups[field]={}
        for key,v in prior.items():
            ns=v['names'];r=g[key]=dict(names=ns,valid=v['valid'])
            if not v['valid']:continue
            if cold:
                co=[-1,1] if len(ns)==2 else [1,-1,-1,1]
                ten=[math.fsum(c*x for c,x in zip(co,a)) for a in zip(*(arms[n]['ten'] for n in ns))]
            else:
                a=np.array([arms[n]['ten'] for n in ns])
                ten=((a[1]-a[0]) if len(ns)==2 else (a[3]-a[2])-(a[1]-a[0])).tolist()
            L=math.fsum(ten)
            assert abs(L-v['K']+v['ten'][0]-ten[0])<=1e-9
            r.update(ten=ten,L=L)
    return dict(data=dict(arms=arms,groups=groups),inputs=files,arrays=save(out,tag+'_DELTA',buf),
        columns='wheel_L_mm wheel_R_mm delta_L_mm delta_R_mm shift_m progress',
        labels_read=False,forecast_steps=pos,internal_steps=610*1800,corrections=610*6)
