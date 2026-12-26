"""T1252. Whitelisted packets plus sealed forecasts only. No native event access."""
from t1178_control import *
from t1240_response import resource,extract,M
from t1243_geometry import local,forward,yaw,geometry,hit,summarize
from t1246_cross import save
from t1250_clock import arm_case,split,cross
from t1251_rays import cold_rays,tensor_rays
import numpy as np,math
X=R/'t1251_ray_exposure'
B=R/'t1245_history_slip'
def cold_terms(q,people,goal,prev,actions,hit):
    # Complex coordinates. Only rays which could incur a proximity cost need tracing.
    L=len(q)-1
    pos=q[:,0]+1j*q[:,1]
    dest=complex(*goal)-pos
    ds=abs(dest)
    body=np.exp(-1j*yaw(q[1:]))
    align=np.maximum((body*dest[1:]).real/np.maximum(ds[1:],1.e-15),0.)
    v=np.repeat(np.asarray(actions,dtype='f4'),100,axis=0)[:L]
    ratio=(.5+.5*v[:,0].astype(float))**2
    smooth=((v-np.concatenate((np.asarray([prev],dtype='f4'),v[:-1])))**2).sum(1)
    def prog(d):return [80*min(.02,max(-.02,a-b)) for a,b in zip(d,d[1:])]
    p=prog(ds)
    col=np.zeros(L);col[-1]=-12.*int(hit)
    prox=cold_rays(q[1:],people)[:,1]
    tmp=np.zeros(L)
    return np.column_stack((p,.03*ratio*align,-.005*ds[1:],tmp-.005,tmp,col,prox,-.005*smooth.astype(float),tmp,-.02*((ratio<.04)&(col==0))))
def main_terms(q,people,goal,prev,actions,hit,device='cuda'):
    import torch as t
    def g(y):return t.as_tensor(y,dtype=t.float64,device=device)
    L=len(q)-1
    obs=g(q);p=obs[:,:2]
    w,i,j,k=obs[1:,3:7].T
    theta=t.atan2(2*(w*k+i*j),1.-2*(j*j+k*k))
    c,s=theta.cos(),theta.sin()
    d=g(goal)-p
    length=t.linalg.vector_norm(d,dim=1)
    align=((d[1:,0]*c+d[1:,1]*s)/length[1:].clamp_min(1.e-15)).relu()
    a=g(np.vstack([prev,actions])).float()
    idx=t.arange(L,device=device)//100
    cmd=a[1:][idx]
    rat=(cmd[:,0].double()+1).square()/4
    before=t.cat([a[:1],cmd[:-1]],0)
    movement=(cmd-before).square().sum(1).double()
    col=t.zeros_like(rat);col[-1]=int(hit)
    tmp=t.zeros_like(rat)
    step=-80*t.diff(length).clamp(-.02,.02)
    prox=g(tensor_rays(q[1:],people)[:,1])
    y=t.stack([step,.03*align*rat,-.005*length[1:],tmp-.005,tmp,-12*col,prox,-.005*movement,tmp,-.02*((rat<.04)&(col==0)).double()],1)
    assert y.is_cuda and y.dtype==t.float64
    return y.cpu().numpy()

def eligible(depth,T,cold):
    if cold:
        times=[j for j in range(100,T,100)]
        assert all(abs(depth[j-1])>1.e-10 for j in times)
        return next((j for j in times if depth[j-1]<0.),0)
    x=depth[99:T-1:100]
    assert (abs(x)>1.e-10).all()
    z=np.flatnonzero(x<0)
    return 100*(int(z[0])+1) if z.size else 0
def boundary(g,cold):
    x=g[:,:,0];speed=np.zeros_like(x)
    if cold:speed[1:]=(x[:-1]-x[1:])/2.
    else:speed[1:]=-.5*np.diff(x,axis=0)
    return np.concatenate((g,speed[:,:,None]),axis=2)
def fixture(cold):
    out=[]
    for T,depth,want in [(100,-.1,0),(101,-.1,100),(300,.1,0)]:
        arr=np.ones(T);arr[99]=depth
        a=eligible(arr,T,cold)
        g=np.zeros((T,2,2));g[:,:,0]=np.arange(T,0,-1)[:,None]*2.
        g[-1,1,0]=0.
        h=hit(g[:,:,0],cold);speed=boundary(g,cold)[-1,:,2].tolist()
        assert a==want and h==['rear',T] and speed==[1.,2.]
        out.append([a,h,speed])
    return out
def worker(jobs,cold,out):
    tag='FORECAST' if cold else 'MAIN_FORECAST'
    pose=np.load(B/(tag+'.npy'),mmap_mode='r',allow_pickle=False)
    if any(j[-1] for j in jobs):
        if cold:import t1252_cold as engine
        else:import t1252_main as engine
        from t1184_wheel import wheel_contract
        model,lim=engine.vehicle();wheel_contract(model);weights=engine.weights()
    answer={};geo=load(M)
    for j,(i,n,k,f,r,e) in enumerate(jobs):
        if j%4==0:resource(out)
        with (ROOT/f/'decisions.jsonl').open('rb') as stream:seq,act,ids=extract(stream,k,cold)
        assert ids==r['ids'] and act.tolist()==r['action']
        old=[act.astype('f4').tolist()]+r['subsequent']
        if e:
            q,z=engine.predict(seq,act,weights,model,lim);actions=z['actions']
            assert q.shape==((18-k)*100+1,13) and z['calls']==18 and z['steps']==1800
            assert len(actions)==len(old)==18-k and actions[:e//100]==old[:e//100]
            assert abs(q[:e+1]-pose[i,:e+1]).max()<=1.e-9
            assert abs(np.asarray(z['people'])-np.asarray(r['people'])).max()<=1.e-9
        else:
            q=pose[i,:r['readout']['stop']+1];actions=old
        v,_=local(q,None,cold);u=forward(r['people'],len(v)-1,cold)
        changes=np.max(abs(np.asarray(actions)-np.asarray(old)),axis=1)
        ix=np.flatnonzero(changes>1.e-10)
        first=100*int(ix[0]) if len(ix) else 0
        info=(q if e else None,actions,first,float(changes.max()))
        a=(v,u,10*seq[-1,51:53],seq[-1,117:119],info)
        answer[n]=reduce_arm(a,geometry(v[:-1],u,geo,None),True) if cold else a
    return answer
def reduce_arm(a,g,cold):
    q,p,goal,prev,info=a
    end=hit(g[:,:,0],cold)[1] or len(g)
    z=summarize(g[:end],cold)
    w=(cold_terms if cold else main_terms)(q[:end+1],p[:end],goal,prev,info[1],any(z['hit']))
    assert w.shape==(end,10)
    y=np.column_stack((w[:,0],w[:,6],w[:,[1,2,3,4,5,7,8,9]].sum(1),w[:,5]))
    case=arm_case(z,y,cold)
    ten=[math.fsum(v) for v in w.T] if cold else w.sum(0).tolist()
    assert abs(sum(ten)-case['G'])<1.e-9
    case.update(ten=ten,first50=z['first'],hit=z['hit'])
    return case,boundary(g[:end],cold),y,info
def cuda_reduce(table,out):
    from t1179_main import Device
    dev=Device();model=load(M)
    names=sorted(table)
    for i in range(0,len(names),14):
        resource(out)
        keys=names[i:i+14]
        q=np.concatenate([table[n][0][:-1] for n in keys]);p=np.concatenate([table[n][1] for n in keys])
        g=geometry(q,p,model,dev);j=0
        for n in keys:
            k=j+len(table[n][1]);table[n]=reduce_arm(table[n],g[j:k],False);j=k
        assert j==len(g)
def forecast(src,out,role,parallel):
    cold=role=='FORECAST';file=role+'.json'
    old=load(X/file);b=load(B/file)
    assert not old['labels_read'] and not b['labels_read']
    verify(old['arrays']);verify(b['arrays'])
    rays=np.load(X/(role+'_RAYS.npy'),mmap_mode='r',allow_pickle=False)
    jobs=[];rec={}
    for n,(k,f) in sorted(src['tasks'].items()):
        u=old['records'][n];r=b['predictions'][n]
        assert u['ids']==r['ids'] and k==u['k']
        rec[n]=dict(ids=u['ids'],k=k,valid=u['valid'])
        if not u['valid']:continue
        i=len(jobs);assert u['i']==i and b['order'][i]==n and u['T']==r['readout']['stop']
        e=eligible(rays[i,:,2],u['T'],cold)
        jobs.append((i,n,k,f,r,e))
    count=sum(j[-1]>0 for j in jobs)
    assert count<=231 and len(jobs)==610
    table={n:v for group in parallel(out,role,cold,jobs) for n,v in group.items()}
    if not cold:cuda_reduce(table,out)
    bd=np.zeros((610,1300,2,3));paths=np.zeros((count,1301,13));idx=0;ys={}
    for i,n,k,f,r,e in jobs:
        case,g,ys[n],(q,actions,first,delta)=table.pop(n)
        oldarm=old['records'][n];z=rec[n];T=case['stop']
        z.update(i=i,active=e,index=idx if e else None,case=case,actions=actions,first_command=first,max_change=delta)
        if e:
            assert T>e and (not first or first>=e)
            paths[idx,:len(q)]=q;idx+=1
        else:
            assert T==oldarm['T'] and case['event']==oldarm['event'] and case['safe']==oldarm['safe']
            assert abs(case['G']-oldarm['G'][1])<=1.e-9 and delta==0.
        bd[i,:T]=g
    assert idx==count
    def pair(v):
        names=v['names'];r=dict(names=names,valid=v['valid'],complete=v['complete'])
        if v['valid']:
            a,b=names
            r['new']=split(rec[a]['case'],rec[b]['case'],ys[a],ys[b],cold)
        return r
    sets={j:{k:pair(v) for k,v in old[j].items()} for j in ('orders','registered')}
    squares={}
    for key,v in old['squares'].items():
        ns=v['names'];r=squares[key]=dict(valid=v['valid'],names=ns)
        if not v['valid']:continue
        assert len({(rec[n]['k'],rec[n]['ids'][0]) for n in ns})==1
        r['new']=cross([rec[n]['case']['G'] for n in ns],cold)
    counts=dict(reconstructed=count,steps=count*1800,calls=count*18,decisions_changed=sum(bool(v.get('first_command')) for v in rec.values()),
        changed_pre_stop=sum(0<v['first_command']<v['case']['stop'] for v in rec.values() if v['valid']),
        effective_steps=sum(len(y) for y in ys.values()),projected=sum((18-k)*100 if e else r['readout']['stop'] for i,n,k,f,r,e in jobs))
    assert counts['projected']<=610*1300
    return dict(**sets,records=rec,squares=squares,counts=counts,labels_read=False,
        arrays={**save(out,role+'_BOUNDARY',bd),**save(out,role+'_TRAJECTORY',paths)},
        boundary_columns=['pre_gap_mm','part','closing_mps_zero_at_first'],parts=['body','RL','RR','FL','FR'],
        terms='progress heading_motion distance step success collision proximity smoothness near_goal_speed stalled'.split())
