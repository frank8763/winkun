"""Joint inertial completion of three unobserved velocities. Forecast inputs only."""
from t1178_control import *
from t1240_response import resource,extract,M
from t1243_geometry import local,forward,geometry
from t1252_scan import reduce_arm,split,cross
from t1246_cross import save
import numpy as np
import mujoco as mj
P=R/'t1252_scan_clock'
B=R/'t1245_history_slip'
H=np.array([2,3,4])
def metric(model,aux,q,cold):
    aux.qpos[:]=q
    mj.mj_fwdPosition(model,aux)
    mass=np.empty((model.nv,model.nv))
    mj.mj_fullM(model,mass,aux.qM)
    assert np.isfinite(mass).all() and np.allclose(mass,mass.T,rtol=0,atol=1e-12)
    rows=mass[H]
    if cold:
        z=np.diag(model.dof_armature)[H].copy()
        jp=np.zeros((3,model.nv));jw=np.zeros_like(jp)
        for j in range(1,model.nbody):
            mj.mj_jacBodyCom(model,aux,jp,jw,j)
            body=aux.ximat[j].reshape(3,3).T@jw
            z+=model.body_mass[j]*(jp[:,H].T@jp)+(body[:,H].T*model.body_inertia[j])@body
        assert np.max(abs(rows-z))<1e-9
    else:z=rows
    return mass,z
def solve(A,z,u,cold):
    assert not np.any(u[H])
    if cold:
        L=np.linalg.cholesky(z[:,H])
        trial=np.linalg.solve(L.T,np.linalg.solve(L,-z@u))
    else:
        keep=np.delete(np.eye(len(u)),H,axis=0)
        C=np.block([[A,keep.T],[keep,np.zeros((len(keep),len(keep)))]])
        result=np.linalg.solve(C,np.r_[np.zeros(len(u)),keep@u])
        assert abs(keep@(result[:len(u)]-u)).max()<1e-9
        trial=result[H]
    v=np.linalg.solve(A[np.ix_(H,H)],-(A[H]@u))
    test=u.copy();test[H]=v
    err=float(np.max(abs(trial-v)));res=float(np.max(abs(z@test)))
    before=float(u@A@u/2);after=float(test@A@test/2)
    assert max(err,res,after-before)<1e-9 and np.linalg.eigvalsh(A[np.ix_(H,H)]).min()>0
    return v,dict(delta=v.tolist(),proposal_error=err,residual=res,cost=[before,after])
def fixtures(cold):
    t=np.eye(6);t[0,2]=t[2,0]=.5
    cases=[]
    for val in [0.,1.]:
        x=np.array([val,0.,0.,0.,0.,0.]);v,s=solve(t,t[H],x,cold)
        assert np.max(abs(v-[-val/2,0,0]))<1e-12
        cases.append(s)
    from t1178_engine import vehicle
    from t1184_wheel import wheel_contract
    m,_=vehicle();wheel_contract(m);tmp=mj.MjData(m)
    q=tmp.qpos.copy();q[:7]=[0,0,.24,1,0,0,0];q[7]=.15;q[9]=.13
    A,z=metric(m,tmp,q,cold)
    u=np.zeros(m.nv);u[[0,1,5,6,7,8,9,10,11]]=[.03,-.02,.07,.3,.2,-.2,.1,.22,.26]
    v,s=solve(A,z,u,cold)
    assert np.linalg.norm(v)>0 and s['cost'][1]<s['cost'][0]
    return cases+[s]
def reconstruct(seq,actions,cold,engine,model,limits,aux):
    d=engine.fresh(model);k=engine.packet_index(seq);notes=[]
    for j,row in enumerate(seq):
        if j or k==6:
            engine.apply(d,row[117:119],limits,cold)
            if cold:
                for _ in range(100):mj.mj_step(model,d)
            else:mj.mj_step(model,d,nstep=100)
        q=d.qpos.copy();v=d.qvel.copy()
        engine.update(d,row);engine.wheel(d,q,v)
        A,z=metric(model,aux,d.qpos,cold)
        delta,stats=solve(A,z,d.qvel-v,cold)
        def static():
            return d.qpos.tobytes(),np.delete(d.qvel,H).tobytes(),d.qacc_warmstart.tobytes(),d.ctrl.tobytes(),d.time
        pre=static();d.qvel[H]+=delta
        assert pre==static()
        notes.append(stats)
    assert len(actions)==18-k and abs(d.time-.2*k)<1e-10
    q=np.empty((100*len(actions)+1,13));q[0]=d.qpos[:13]
    for i,u in enumerate(actions):
        engine.apply(d,u,limits,cold)
        for j in range(100):
            mj.mj_step(model,d)
            q[i*100+j+1]=d.qpos[:13]
    assert abs(d.time-3.6)<1e-10 and not np.any(d.warning.number) and np.isfinite(q).all()
    return local(q,None,cold)[0],notes
def readout(job,g,cold):
    q,p,goal,prev,actions,notes=job
    case,_,y,_=reduce_arm((q,p,goal,prev,(None,actions,0,0.)),g,cold)
    trace=np.column_stack([q[:-1],g[:,:,0],g[:,:,1]])
    return case,y,trace,notes,q[-1].tolist()
def worker(jobs,cold,out):
    if cold:import t1245_cold as engine
    else:import t1245_main as engine
    from t1184_wheel import wheel_contract
    model,limits=engine.vehicle();wheel_contract(model);aux=mj.MjData(model)
    geo=load(M);answers={}
    for j,(n,k,f,ids,actions,people) in enumerate(jobs):
        if j%3==0:resource(out)
        with (ROOT/f/'decisions.jsonl').open('rb') as stream:seq,act,hashes=extract(stream,k,cold)
        assert hashes==ids and engine.packet_index(seq)==k and act.astype('f4').tolist()==actions[0]
        q,notes=reconstruct(seq,actions,cold,engine,model,limits,aux)
        p=forward(people,len(q)-1,cold)
        job=(q,p,10*seq[-1,51:53],seq[-1,117:119],actions,notes)
        answers[n]=readout(job,geometry(q[:-1],p,geo,None),True) if cold else job
    return answers
def cuda(rows,out):
    from t1179_main import Device
    dev=Device();model=load(M);ns=sorted(rows)
    for i in range(0,len(rows),14):
        resource(out);batch=ns[i:i+14]
        q=np.concatenate([rows[n][0][:-1] for n in batch])
        p=np.concatenate([rows[n][1] for n in batch])
        g=geometry(q,p,model,dev);cursor=0
        for n in batch:
            end=cursor+len(rows[n][1])
            rows[n]=readout(rows[n],g[cursor:end],False);cursor=end
        assert cursor==len(g)
def forecast(src,out,role,parallel):
    cold=role=='FORECAST';old=load(P/(role+'.json'));people=load(B/(role+'.json'))
    assert not old['labels_read'] and not people['labels_read']
    verify(old['arrays']);verify(people['arrays'])
    jobs=[];records={};ys={}
    for n,(k,f) in sorted(src['tasks'].items()):
        v=old['records'][n];r=people['predictions'][n]
        assert v['ids']==r['ids'] and v['k']==k
        records[n]=dict(valid=v['valid'],k=k,ids=v['ids'])
        if v['valid']:
            assert v['i']==len(jobs) and people['order'][v['i']]==n
            jobs.append((n,k,f,v['ids'],v['actions'],r['people']))
    assert len(jobs)==610
    rows={n:v for pack in parallel(out,role,cold,jobs) for n,v in pack.items()}
    if not cold:cuda(rows,out)
    trace=np.empty((738400,17));pos=0
    for i,(n,k,*_) in enumerate(jobs):
        case,y,tr,notes,last=rows.pop(n);L=len(tr)
        assert L==100*(18-k) and len(notes)==6 and len(y)==case['stop']
        records[n].update(case=case,start=pos,length=L,i=i,projection=notes,last=last)
        trace[pos:pos+L]=tr;pos+=L;ys[n]=y
    assert not rows and pos==len(trace)
    def pair(v):
        a,b=v['names'];d=dict(valid=v['valid'],names=v['names'],complete=v['complete'])
        if v['valid']:d['new']=split(records[a]['case'],records[b]['case'],ys[a],ys[b],cold)
        return d
    obj={f:{k:pair(v) for k,v in old[f].items()} for f in ('orders','registered')}
    squares={}
    for key,v in old['squares'].items():
        ns=v['names'];u=squares[key]=dict(valid=v['valid'],names=ns)
        if v['valid']:
            assert len({(records[n]['k'],records[n]['ids'][0]) for n in ns})==1
            u['new']=cross([records[n]['case']['G'] for n in ns],cold)
    return dict(**obj,squares=squares,records=records,arrays=save(out,role+'_TRACE',trace),
       columns=['pre_qpos_0_to_12','front_mm','rear_mm','front_part','rear_part'],labels_read=False,
       steps=610*1800,forecast_steps=pos,queries=0,frames=3660)
