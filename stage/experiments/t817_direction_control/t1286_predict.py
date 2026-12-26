"""Frozen six-frame T979 response, drive only. No logged suffix or outcome access."""
from t1178_control import *
from t1240_response import resource,extract
from t1243_geometry import local,yaw,forward
from t1246_cross import save
from t1283_rays import scan_cold,scan_main
from t1285_predict import values,batch
import math,numpy as np
B=R/'t1245_history_slip'
P=R/'t1252_scan_clock'
I=R/'t1259_inertia_projection'
ORIG=R/'t1285_common_clock'
PRE=R/'t1285a_common_clock_continuation'
COL='goal_dx goal_dy yaw s v cos distance H D_aux S_aux progress near drive prior_drive x_change y_change yaw_change fixed_steer'
def worker(jobs,cold,out):
    import mujoco as mj
    if cold:import t1286_cold as m
    else:import t1286_main as m
    from t1184_wheel import wheel_contract
    model,lim=m.vehicle();wheel_contract(model);aux=mj.MjData(model);state=m.weights()
    if cold:state={k:np.asarray(v) for k,v in state.items()}
    tag='FORECAST' if cold else 'MAIN_FORECAST'
    old=np.load(I/(tag+'_TRACE.npy'),mmap_mode='r')
    ans={}
    for j,(n,k,f,ids,actions,people,s,L,last) in enumerate(jobs):
        if j%3==0:resource(out)
        with (ROOT/f/'decisions.jsonl').open('rb') as stream:seq,act,ch=extract(stream,k,cold)
        assert ids==ch and m.packet_index(seq)==k and len(actions)==18-k
        q,u,h,posts=m.roll(seq,act,state,model,lim,aux,actions)
        assert np.max(abs(np.asarray(h)-people))<1e-9 and len(u)==len(actions)
        assert u[0]==actions[0] and all(a[1]==b[1] for a,b in zip(u,actions,strict=True))
        q=local(q,None,cold)[0]
        ref=np.vstack([old[s:s+L,:13],last])
        assert np.max(abs(q[:101]-ref[:101]))<1e-9 and len(q)==L+1
        if cold:
            from t1179_cold import ang
            diff=np.array([[b[0]-a[0],b[1]-a[1],math.remainder(ang(b)-ang(a),math.tau)] for a,b in zip(ref[1:],q[1:],strict=True)])
        else:
            delta=yaw(q[1:])-yaw(ref[1:])
            diff=np.column_stack((q[1:,:2]-ref[1:,:2],np.arctan2(np.sin(delta),np.cos(delta))))
        ans[n]=(diff,u,posts)
    return ans
def increments(u,cold):
    a=np.asarray(u,dtype=np.float64)
    if cold:return [float(y-x) for x,y in zip(a,a[1:])]
    return np.diff(a).tolist()
def fixture():
    ans=[]
    for u in ([.4,.4],[.4,-.2,-.2],[1.,-1.,1.],[-1.,-.5,0.,.5,1.]):
        a=increments(u,True);b=increments(u,False)
        assert a==b and abs(np.cumsum([u[0],*a])-u).max()<1e-12
        z=np.zeros((len(u)*100,5));z[:,0]=1;z[:,3]=1;z[:,4]=np.repeat(u,100)
        assert np.allclose(values(z)[::100,7],.03*((np.asarray(u,dtype='f4').astype(float)+1)/2)**2,rtol=0,atol=1e-12)
        ans.append(a)
    return ans
def prep(base,diff,actions,old,people,g,cold):
    L=len(base);act=np.asarray(actions)
    if cold:
        z=(complex(*g)-base[:,0]-1j*base[:,1])+diff[:,0]+1j*diff[:,1]
        pos=np.column_stack((z.real,z.imag));th=base[:,2]+diff[:,2]
        drive=np.repeat(act[:,0],100)
    else:
        pos=np.asarray(g)-base[:,:2]+diff[:,:2];th=diff[:,2]+base[:,2]
        drive=act[np.arange(L)//100,0]
    scene=np.column_stack((pos,th,forward(people,L,cold).reshape(-1,4)))
    r=np.column_stack((np.asarray(g)-pos,th,base[:,3],drive))
    rest=np.column_stack((drive,np.repeat(np.asarray(old)[:,0],100),diff,np.repeat(act[:,1],100)))
    return r,scene,rest,g
def scalar(job):
    r,z,rest,g=job;w=values(r)
    d=abs(complex(*g)-np.r_[0j,z[:,0]+1j*z[:,1]])
    p=80*(-np.diff(d)).clip(-.02,.02)
    near=scan_cold(z)[:,6]
    return np.column_stack((w,p*w[:,3],near*w[:,3],rest))
def cuda(jobs):
    import torch as t
    r,z,rest,g=map(np.stack,zip(*jobs))
    w=batch(r)
    pose=t.as_tensor(z,dtype=t.float64,device='cuda')
    goal=t.as_tensor(g,dtype=t.float64,device='cuda')[:,None,:]
    d=(goal-t.cat([pose.new_zeros((len(z),1,2)),pose[:,:,:2]],1)).norm(dim=2)
    p=(-d.diff(dim=1)).clamp(-.02,.02)*80
    near=scan_main(pose.reshape(-1,7))[:,6].reshape(p.shape)
    return np.concatenate((w,np.stack((p.cpu().numpy(),near),-1)*w[:,:,3:4],rest),2)
def pre(src,out,tag,parallel):
    cold=tag=='FORECAST';home=ORIG if cold else PRE
    files={};refs=[]
    for loc in (home,B,P,I):
        f=loc/(tag+'.json');x=load(f);assert not x['labels_read']
        files[rel(f)]=sha(f);files.update(x['arrays']);refs.append(x)
    meta,b,p,imp=refs;meta=meta['data'];verify(files)
    base=np.load(home/(tag+'_CLOCK.npy'),mmap_mode='r')
    arms=meta['arms'];jobs=[]
    for n,(k,f) in sorted(src['tasks'].items()):
        u=p['records'][n];v=imp['records'][n];w=b['predictions'][n]
        assert u['ids']==v['ids']==w['ids'] and (n in arms)==u['valid']==v['valid'] and k==v['k']
        if n not in arms:continue
        a=arms[n];assert a['ids']==v['ids'] and a['start']==v['start'] and a['length']==v['length']==(18-k)*100
        jobs.append((n,k,f,u['ids'],u['actions'],w['people'],v['start'],v['length'],v['last']))
    assert len(jobs)==610
    rows={n:v for result in parallel(out,tag,cold,jobs,False) for n,v in result.items()}
    buf=np.full((738400,18),np.nan);result={};moved=0
    for L in [1200,1300]:
        ns=sorted(n for n,v in arms.items() if v['length']==L)
        for i in range(0,len(ns),24):
            resource(out);names=ns[i:i+24];pack=[]
            for n in names:
                d,u,count=rows[n];s=arms[n]['start'];prior=p['records'][n]['actions']
                pack.append(prep(base[s:s+L],d,u,prior,b['predictions'][n]['people'],arms[n]['goal'],cold))
            vals=map(scalar,pack) if cold else cuda(pack)
            for n,z in zip(names,vals,strict=True):
                a=arms[n];s=a['start'];d,u,count=rows.pop(n);q=a['ten'].copy()
                assert abs(d[:100]).max()<1e-9 and np.max(abs(z[:100,7]-base[s:s+100,7]))<1e-9
                assert np.max(abs(z[:,12:14]))<=1
                for j,h in [(0,10),(6,11),(1,7)]:
                    q[j]=math.fsum(z[:,h]) if cold else float(z[:,h].sum())
                du=increments(z[::100,12],cold);buf[s:s+L]=z
                assert np.max(abs(np.cumsum([z[0,12],*du])-z[::100,12]))<1e-9
                moved+=int(np.count_nonzero(z[::100,12]!=z[::100,13]))
                result[n]=dict(start=s,length=L,ten=q,Q=math.fsum(q),ids=a['ids'],goal=a['goal'],actions=u,du=du,posts=count)
    assert not rows and len(result)==610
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
            h.update(ten=v,Q=math.fsum(v),I=w['I'])
    return dict(inputs=files,arrays=save(out,tag+'_DRIVE',buf),data=dict(arms=result,groups=groups,changed_drives=moved),
                columns=COL,forecast_steps=len(buf),labels_read=False,internal_steps=610*1800,offline_actor_forwards=610*18)
