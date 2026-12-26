"""T1273. Signed, torque-limited interval motor impulse from observed packets only."""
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
def impulse(mass,e,J,B,tau,cold):
    assert tau.shape==(100,2) and np.isfinite(tau).all()
    A=math.fsum(J)+.2*math.fsum(B);h=.12*mass*e
    assert mass>0. and A>0.
    initial=np.clip(tau,-120.,120.)
    # Both routes use the same final roundoff convention for the next packet.
    lo,hi=sorted((0.,-h/A))
    for _ in range(50):
        mid=(lo+hi)*.5
        val=h+A*mid+.002*float(np.sum(initial-np.clip(tau-35.*mid,-120.,120.)))
        if val>0.:hi=mid
        else:lo=mid
    x=(lo+hi)*.5
    if cold:
        # Integrate the slope changes at the exact entry and exit knots.
        u=tau.ravel()
        t=np.r_[(u-120.)/35.,(u+120.)/35.]
        ds=np.repeat([.07,-.07],u.size)
        perm=np.argsort(t);t=t[perm];ds=ds[perm]
        slopes=A+np.cumsum(ds)
        y=h+t*slopes-np.cumsum(ds*t)-np.dot(ds,np.maximum(-t,0.))
        assert np.diff(y).min()>-1e-9 and min(slopes)>0
        j=np.flatnonzero(y<=0.)
        raw=t[j[-1]]-y[j[-1]]/slopes[j[-1]] if len(j) else t[0]-y[0]/A
        assert abs(raw-x)<=1e-9
        residual=abs(h+A*float(raw)+.002*math.fsum(max(-120.,min(v,120.))-max(-120.,min(v-35.*raw,120.)) for v in u))
    else:
        corrected=np.maximum(-120.,np.minimum(tau-35.*x,120.))
        residual=abs(h+A*x+.002*math.fsum((initial-corrected).ravel()))
    assert residual<=1e-9
    def region(a):return (a>=120.).astype(int)-(a<=-120.).astype(int)
    a,b=region(tau),region(tau-35.*x)
    inside=(a==0).sum(0)
    if x==0.:time=inside*.002
    else:
        # Fraction of the finite increment inside the linear servo region.
        start,end=sorted((0.,x))
        time=.002*np.maximum(0.,np.minimum(end,(tau+120.)/35.)-np.maximum(start,(tau-120.)/35.)).sum(0)/abs(x)
    err=abs(h+(A+35.*sum(time))*x)
    assert err<=1e-9 and max(time)<=.2+1e-12 and x*e<=0.
    return x,dict(positive=(a>0).sum(0).tolist(),negative=(a<0).sum(0).tolist(),
          saturated=(a!=0).sum(0).tolist(),free_ms=(2*inside).tolist(),effective_ms=(1000*time).tolist(),
          transitions=(a!=b).sum(0).tolist(),residual=float(residual),secant_error=float(err),
          linear_same_e=-h/(A+14.))
def fixture():
    vals=[]
    for e,pair,den in [(0.,[0.,0.],14.068),(.1,[10.,-15.],14.068),(.01,[500.,-500.],.068),(-.1,[120.,120.],14.068)]:
        (x,z),(y,w)=[impulse(120.,e,[.02,.03],[.05,.04],np.tile(pair,(100,1)),c) for c in (True,False)]
        assert x==y and abs(x+14.4*e/den)<1e-11
        vals.append([x,z,w])
    assert vals[2][1]['free_ms']==[0,0] and vals[3][1]['transitions']==[100,100]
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
                if not j:
                    mj.mj_step(m,d,nstep=100)
                else:
                    tau=np.empty((100,2));force=np.empty_like(tau)
                    for l in range(100):
                        if cold:
                            tau[l]=[35.*float(d.ctrl[c])-35.*float(d.qvel[c+8]) for c in (2,3)]
                        else:
                            tau[l]=d.ctrl[2:4]*m.actuator_gainprm[2:4,0]+d.qvel[10:12]*m.actuator_biasprm[2:4,2]
                        mj.mj_step(m,d);force[l]=d.actuator_force[2:4]
                    assert np.max(abs(np.clip(tau,-120.,120.)-force))<=1e-9
            q=d.qpos.copy();v=d.qvel.copy()
            obs=engine.update(d,row);engine.wheel(d,q,v)
            A,sub=metric(m,aux,d.qpos,cold)
            if j:
                yaw=angle(q);dv=d.qvel-v
                e=math.cos(yaw)*float(dv[0])+math.sin(yaw)*float(dv[1])
                assert abs(e-obs[0][0])<1e-9
                J=A.diagonal()[10:12]
                avg,details=impulse(mass,e,J,damping,tau,cold)
                half=float(dv[11]-dv[10])*.5
                assert abs(half-.27*dv[5]/.12)<1e-9 and abs(.5*(dv[11]+dv[10])-e/.12)<1e-9
                d.qvel[10:12]=v[10:12]+[avg-half,avg+half]
                notes.append(dict(innovation=e,common=avg,half=half,**details,clipped=obs[1],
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
                     beats=[math.fsum(row) for row in z[:,7].reshape(-1,100)],state=state,history=notes,start=s,length=end-s)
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
            parts=[arms[n]['beats'] for n in ns]
            if cold:beats=[math.fsum(c*z for c,z in zip(co,col)) for col in zip(*parts,strict=True)]
            else:
                a=np.array(parts)
                beats=((a[1]-a[0]) if len(ns)==2 else (a[3]-a[2])-(a[1]-a[0])).tolist()
            assert abs(math.fsum(beats)-ten[0])<=1e-9
            Y=math.fsum(ten)
            assert abs(Y-v['K']+v['ten'][0]-ten[0])<=1e-9
            r.update(ten=ten,Y=Y,beats=beats)
    return dict(data=dict(arms=arms,groups=groups),inputs=files,arrays=save(out,tag+'_DELTA',buf),
        columns='wheel_minus_I_L_mm wheel_minus_I_R_mm dx_mm dy_mm yaw_minus_D_mrad steer_minus_D_L_mrad steer_minus_D_R_mrad progress',
        labels_read=False,forecast_steps=pos,internal_steps=610*1800,corrections=610*6,intervals=610*5)
