"""T1271. Test an interval motor-impulse approximation from observed packets only."""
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
from t1259_inertia import solve as complete
from t1243_geometry import local
from t1181_state import angle
H=[2,3,4]
def impulse(mass,e,J,B,cold):
    # Scalar balance of summed rear-wheel angular impulse and vehicle linear impulse.
    a,b=map(float,J);l,r=map(float,B)
    den=(a+b)+.2*(70.+l+r)
    assert mass>0 and den>0
    if cold:
        # Two motor angular balances plus the sum of the two longitudinal impulses.
        sys=np.array([[a+.2*(35+l),.12,0.],[b+.2*(35+r),0.,.12],[0.,1.,1.]])
        guess=float(np.linalg.solve(sys,[0.,0.,mass*e])[0])
    else:
        guess=float(-.12*mass*e/.2/np.sum(35.+np.asarray(B)+np.asarray(J)/.2))
    change=-.12*mass*e/den
    assert abs(guess-change)<1e-9 and abs(change*den+.12*mass*e)<1e-9
    return change
def fixture():
    vals=[]
    for e in [0.,.1,-.1]:
        x,y=[impulse(120.,e,[.02,.03],[.05,.04],c) for c in (True,False)]
        assert x==y and abs(x+14.4*e/14.068)<1e-12
        vals.append(x)
    assert vals[0]==0 and vals[1]<0 and vals[2]==-vals[1]
    return vals
def worker(jobs,cold,out):
    if cold:import t1245_cold as engine
    else:import t1245_main as engine
    m,lim=engine.vehicle();wheel_contract(m);aux=mj.MjData(m)
    mass=float(m.body_subtreemass[1])
    assert abs(mass-math.fsum(m.body_mass[m.body_rootid==1]))<1e-9
    assert np.all(m.actuator_gainprm[2:4,0]==35.) and np.all(m.actuator_gear[2:4,0]==1.)
    damping=m.dof_damping[10:12];answers={}
    for z,(n,k,folder,ids,actions) in enumerate(jobs):
        if z%6==0:resource(out)
        with (ROOT/folder/'decisions.jsonl').open('rb') as fd:seq,act,hashes=extract(fd,k,cold)
        assert hashes==ids and engine.packet_index(seq)==k and act.astype('f4').tolist()==actions[0]
        d=engine.fresh(m);notes=[]
        for j,row in enumerate(seq):
            if j or k==6:
                engine.apply(d,row[117:119],lim,cold)
                sat=[0,0]
                if cold:
                    for _ in range(100):
                        mj.mj_step(m,d)
                        for a in (0,1):sat[a]+=int(abs(d.actuator_force[a+2])>=120.)
                else:
                    force=np.empty((100,2))
                    for a in range(100):
                        mj.mj_step(m,d);force[a]=d.actuator_force[2:4]
                    sat=(abs(force)>=120.).sum(0).tolist()
            q=d.qpos.copy();v=d.qvel.copy()
            obs=engine.update(d,row);engine.wheel(d,q,v)
            A,sub=metric(m,aux,d.qpos,cold)
            if j:
                yaw=angle(q);dv=d.qvel-v
                e=math.cos(yaw)*float(dv[0])+math.sin(yaw)*float(dv[1])
                assert abs(e-obs[0][0])<1e-9
                J=A.diagonal()[10:12]
                avg=impulse(mass,e,J,damping,cold)
                half=float(dv[11]-dv[10])*.5
                assert abs(half-.27*dv[5]/.12)<1e-9 and abs(.5*(dv[11]+dv[10])-e/.12)<1e-9
                d.qvel[10:12]=v[10:12]+[avg-half,avg+half]
                notes.append(dict(innovation=e,common=avg,half=half,saturated=sat,clipped=obs[1],
                    mass=mass,rotor=J.tolist(),damping=damping.tolist()))
            u=d.qvel-v;assert not u[H].any()
            vv,_=complete(A,sub,u,cold);d.qvel[H]+=vv
        assert len(notes)==5 and len(actions)==18-k and abs(d.time-.2*k)<1e-10
        q=np.empty((1+100*len(actions),13));q[0]=d.qpos[:13]
        state=d.qvel[:12].tolist()
        for a,cmd in enumerate(actions):
            engine.apply(d,cmd,lim,cold)
            for j in range(100):
                mj.mj_step(m,d);q[100*a+j+1]=d.qpos[:13]
        assert abs(d.time-3.6)<1e-10 and not np.any(d.warning.number) and np.isfinite(q).all()
        answers[n]=(local(q,None,cold)[0],state,notes)
    return answers
def readout(q,d,iw,before,goal,cold):
    if cold:
        def rot(x):
            w,a,b,c=x[1:,3:7].T
            return 1-2*(b*b+c*c)+2j*(w*c+a*b)
        wheel=120*((q[1:,11:13]-q[0,11:13])-(iw[1:]-iw[0]))
        z=d[:,0]+1j*d[:,1]
        y=q[:,0]+1j*q[:,1]
        shift=y-z;shift=shift-shift[100];shift[:101]=0.
        phi=np.angle(rot(q)*rot(d).conjugate())
        g=complex(*goal)
        p=80*np.clip(-np.diff(np.column_stack([abs(g-z),abs(g-(z+shift))]),axis=0),-.02,.02)*before[:,None]
        buf=np.column_stack([wheel,1000*shift[1:].real,1000*shift[1:].imag,1000*phi,
                          1000*(q[1:,[7,9]]-d[1:,[7,9]]),p[:,1]])
        return buf,math.fsum(p[:,0]),math.fsum(p[:,1])
    import torch as t
    def cast(x):return t.as_tensor(x,device='cuda',dtype=t.float64)
    def theta(z):
        a,b,c,w=z[1:,3:7].unbind(1)
        return t.atan2(2*(a*w+b*c),1-2*(c.square()+w.square()))
    x,y=cast(q),cast(d)
    delta=(x[:,11:13]-cast(iw)).diff(dim=0).cumsum(0)*120.
    pos=y[:,:2].clone();pos[101:]=pos[100]+(x[101:,:2]-x[100,:2])
    shift=pos-y[:,:2];u=theta(x)-theta(y);angle=t.atan2(u.sin(),u.cos())
    r=(cast(goal)-t.stack([y[:,:2],pos],1)).norm(dim=2)
    p=80*(r[:-1]-r[1:]).clamp(-.02,.02)*cast(before)[:,None]
    buf=t.column_stack([delta,1000*shift[1:],1000*angle,1000*(x[1:,[7,9]]-y[1:,[7,9]]),p[:,1]])
    return buf.cpu().numpy(),*p.sum(0).tolist()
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
    buf=np.empty((pos,8));arms={}
    for j,(n,k,*_) in enumerate(jobs):
        if j%40==0:resource(out)
        q,state,notes=rows.pop(n);v=k0['arms'][n]
        a,b=[m['records'][n] for m in (d,i)];s=a['start'];end=s+a['length']
        path=np.vstack([dt[s:end,:13],a['last']])
        iw=np.vstack([it[s:end,11:13],b['last'][11:13]])
        before=np.r_[1.,surv[s:end-1]]
        z,base,new=readout(q,path,iw,before,np.array(v['goal'])/1000,cold)
        assert abs(base-v['ten'][0])<=1e-9 and not np.any(z[:100,2:4])
        ten=v['ten'].copy();ten[0]=new
        arms[n]=dict(k=k,ten=ten,G=math.fsum(ten),endpoints=z[99::100,:7].tolist(),
                     state=state,history=notes,start=s,length=end-s)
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
            W=math.fsum(ten)
            assert abs(W-v['K']+v['ten'][0]-ten[0])<=1e-9
            r.update(ten=ten,W=W)
    return dict(data=dict(arms=arms,groups=groups),inputs=files,arrays=save(out,tag+'_DELTA',buf),
        columns='wheel_minus_I_L_mm wheel_minus_I_R_mm dx_mm dy_mm yaw_minus_D_mrad steer_minus_D_L_mrad steer_minus_D_R_mrad progress',
        labels_read=False,forecast_steps=pos,internal_steps=610*1800,corrections=610*6,intervals=610*5)
