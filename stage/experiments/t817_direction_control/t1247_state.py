"""T1247. Build two new hybrid states from six observed packets; no scoring records."""
from t1178_control import *
from t1240_response import resource,extract,M
from t1243_geometry import local,forward,geometry,hit
from t1246_cross import cell_data,save
import copy, numpy as np
A=R/'t1242_remainder'
B=R/'t1245_history_slip'
X=R/'t1246_crossed_commands'
def route(cold):
    return 'FORECAST' if cold else 'MAIN_FORECAST'
def read(path):
    return np.load(path,allow_pickle=False,mmap_mode='r')
def bases(cold):
    name=route(cold)
    return (read(A/(name+'.npy')),read(X/(name+'_CROSS.npy')),read(B/(name+'.npy')))
def parents(data,i,length):
    a,c,b=data
    return [a[i,:length],c[i,0,:length],c[i,1,:length],b[i,:length]]
def history(e,m,lim,seq,k,h,cold):
    d=e.fresh(m)
    if cold:
        for j in range(6):
            if j or k==6:
                e.apply(d,seq[j,117:119],lim,True)
                for _ in range(100):e.mj.mj_step(m,d)
            q=d.qpos.copy();v=d.qvel.copy()
            e.update(d,seq[j])
            if h or j==5:e.wheel(d,q,v)
    else:
        for t,row in enumerate(seq,k-5):
            if t:
                e.apply(d,row[117:119],lim,False)
                e.mj.mj_step(m,d,nstep=100)
            pre=d.qpos.copy(),d.qvel.copy()
            e.update(d,row)
            if t==k or h:e.wheel(d,*pre)
    assert not d.warning.number.any() and abs(d.time-k*.2)<1e-10
    return d
def state(e,m,d):
    spec=e.mj.mjtState.mjSTATE_INTEGRATION
    v=np.empty(e.mj.mj_stateSize(m,spec))
    e.mj.mj_getState(m,d,v,spec)
    assert np.isfinite(v).all()
    return v
def replace(e,m,d,donor,cold):
    z=copy.copy(d)
    if cold:
        for j in (10,11):z.qvel[j]=donor.qvel[j]
    else:
        z.qvel[10:12]=donor.qvel[10:12]
    assert np.array_equal(z.qvel[10:12],donor.qvel[10:12])
    checked=copy.copy(z);checked.qvel[10:12]=d.qvel[10:12]
    assert np.array_equal(state(e,m,d),state(e,m,checked))
    assert not np.shares_memory(z.qvel,d.qvel)
    return z
def integrate(e,m,lim,d,u,start,end,cold):
    assert start%100==0 and start<end
    if cold:
        q=[]
        for t in range(start,end):
            if t%100==0:e.apply(d,u[t//100],lim,True)
            q.append(d.qpos[:13].copy());e.mj.mj_step(m,d)
        q=np.array(q)
    else:
        q=np.empty((end-start,13))
        for j in range(start,end,100):
            e.apply(d,u[j//100],lim,False)
            for t in range(j,min(end,j+100)):
                q[t-start]=d.qpos[:13];e.mj.mj_step(m,d)
    assert not d.warning.number.any() and np.isfinite(q).all()
    return q
def run_pair(e,m,lim,d,u,v,j,L,cold):
    prefix=integrate(e,m,lim,d,u,0,j,cold)
    if j==L:return np.stack([prefix,prefix])
    twin=copy.copy(d)
    assert np.array_equal(state(e,m,d),state(e,m,twin))
    l=integrate(e,m,lim,d,u,j,L,cold)
    r=integrate(e,m,lim,twin,v,j,L,cold)
    assert np.array_equal(l[0],r[0])
    return np.stack([np.vstack([prefix,l]),np.vstack([prefix,r])])
def motion(q,cold):
    if cold:
        x,_=local(q,None,True)
        return np.column_stack((x[:,:2]*1000,120*(x[:,11:13]-x[0,11:13])))
    w,i,j,k=q[0,3:7]
    theta=np.arctan2(2*(w*k+i*j),1-2*(j*j+k*k))
    c,s=np.cos(theta),np.sin(theta)
    a=q[:,[0,1,11,12]]-q[0,[0,1,11,12]]
    return a@np.array([[1000*c,-1000*s,0,0],[1000*s,1000*c,0,0],[0,0,120,0],[0,0,0,120]])
def worker(jobs,cold,out):
    if cold:import t1184_cold as e
    else:import t1184_main as e
    from t1184_wheel import wheel_contract
    m,lim=e.vehicle();wheel_contract(m)
    ref=bases(cold);res={}
    for i,n,k,folder,L,j,u,v,p,ids,newrate in jobs:
        resource(out)
        with (ROOT/folder/'decisions.jsonl').open('rb') as f:seq,act,dig=extract(f,k,cold)
        assert dig==ids and act.tolist()==u[0]==v[0]
        assert k in (5,6) and max(abs(seq[:,112]-1+np.arange(k-5,k+1)/18))<3e-7
        d=[history(e,m,lim,seq,k,h,cold) for h in (0,1)]
        old=parents(ref,i,L)
        for h in [0,1]:
            assert np.array_equal(d[h].qpos[:13],old[h*3][0])
        rates=[z.qvel[10:12].tolist() for z in d]
        assert rates[1]==newrate
        same=rates[0]==rates[1]
        info=dict(index=i,L=L,first_change=j+1 if j<L else None,rates=rates,
           fork=[state(e,m,z).tolist() for z in d],reused=same,ids=ids,
           model_steps=2*k*100+(0 if same else 2*(2*L-j)))
        if same:
            q=np.stack(old)
        else:
            z=[replace(e,m,d[h],d[1-h],cold) for h in [0,1]]
            q=np.concatenate([run_pair(e,m,lim,o,u,v,j,L,cold) for o in z])
        assert q.shape==(4,L,13)
        res[i]=(q,info)
    if cold:
        projected=project(jobs,res,None,out)
        return {i:(np.stack([motion(z,True) for z in q]),f,projected[i]) for i,(q,f) in res.items()}
    return res
def project(jobs,res,dev,out):
    cold=dev is None
    refgap=read(X/(route(cold)+'_GAP.npy'))
    model=load(M);step=4 if cold else 10
    result={}
    for t in range(0,len(jobs),step):
        resource(out)
        pack=jobs[t:t+step];q=[];p=[];where=[]
        for i,n,k,folder,L,j,u,v,people,ids,rate in pack:
            if res[i][1]['reused']:
                result[i]=refgap[i,:,:L].copy()
                continue
            point=forward(people,L,cold)
            for c in range(4):
                if j==L and c%2:continue
                pose,_=local(res[i][0][c],None,cold)
                q.append(pose);p.append(point);where.append((i,c,L))
            result[i]=np.empty((4,L,2))
        if q:
            d=geometry(np.concatenate(q),np.concatenate(p),model,dev)[:,:,0]
            z=0
            for i,c,L in where:
                result[i][c]=d[z:z+L];z+=L
            assert z==len(d)
        for i,n,k,folder,L,j,*_ in pack:
            if j==L:
                result[i][1]=result[i][0];result[i][3]=result[i][2]
    return result
def bound(g,stops,horizon,cold):
    if cold:
        mm=[[float(min(d[:t,h])) for h in (0,1)] for t,d in zip(stops,g)]
        lo=[min(50.,max(0.,50.-min(row))) for row in mm]
        return dict(mm=mm,D=[[d,d if t==horizon else 50.] for d,t in zip(lo,stops)])
    clock=np.arange(g.shape[1])[None,:]
    mm=np.where((clock<np.asarray(stops)[:,None])[:,:,None],g,np.inf).min(axis=1)
    lo=np.clip(50.-np.min(mm,axis=1),0.,50.)
    return dict(mm=mm.tolist(),D=np.column_stack((lo,np.where(np.asarray(stops)==horizon,lo,50.))).tolist())
def intervals(left,right,cold):
    if cold:return [[a-d,b-c] for (a,b),(c,d) in zip(left,right)]
    return (np.asarray(left)-np.asarray(right)[:,::-1]).tolist()
def forecast(src,out,role,parallel):
    cold=role=='FORECAST'
    raw,missing=cell_data(src,cold)
    archived=load(X/(role+'.json'))['records']
    rates=load(B/(role+'.json'))['predictions']
    jobs=[]
    for i,n,k,folder,limit,split,u,v,p,ids in raw:
        z=archived[n];L=min(z['stops']);j=min(split,L)
        assert z['index']==i and z['ids']==ids and 0<j<=L<=limit==z['limit']
        jobs.append((i,n,k,folder,L,j,u,v,p,ids,rates[n]['spins'][-1]['after'][2:]))
    parts=parallel(out,role,cold,jobs)
    table={i:v for block in parts for i,v in block.items()}
    assert len(table)==610
    if cold:projected={i:v[2] for i,v in table.items()}
    else:
        from t1179_main import Device
        projected=project(jobs,table,Device(),out)
    og=read(X/(role+'_GAP.npy'));base_gap=[0,1,6,7]
    records={};steps=0;skipped=0;proj=0
    shifts=np.zeros((610,4,1300,4));gaps=np.zeros((610,8,1300,2))
    for i,n,k,folder,L,j,*rest in jobs:
        t=table[i];meta=t[1]
        if i%48==0:resource(out)
        disp=t[0] if cold else np.stack([motion(z,False) for z in t[0]])
        g=np.concatenate((og[i,:2,:L],projected[i],og[i,2:,:L]),axis=0)
        assert g.shape==(8,L,2)
        clocks=[hit(v,cold) for v in g]
        limits=[h[1] or L for h in clocks]
        for c in base_gap:assert limits[c]==L
        for c in range(0,8,2):
            assert np.max(abs(g[c,:j]-g[c+1,:j]))<=1e-9
        for c,stop in enumerate(limits):
            gaps[i,c,:stop]=g[c,:stop]
            if c in range(2,6):shifts[i,c-2,:stop]=disp[c-2,:stop]
        records[n]=dict(**meta,clocks=clocks,stops=limits,horizon=1800-100*k,**bound(g,limits,1800-100*k,cold))
        steps+=meta['model_steps'];skipped+=int(meta['reused'])
        if not meta['reused']:proj+=L*(4 if j==L else 8)
    assert steps<=610*(1200+4*1300) and proj<=610*1300*8
    arrays={**save(out,role+'_MOTION',shifts),**save(out,role+'_GAP',gaps)}
    orders={key:intervals(records[x]['D'],records[y]['D'],cold) if x in records and y in records else None
            for key,(x,y) in src['pairs'].items()}
    return dict(records=records,orders=orders,missing=missing,arrays=arrays,labels_read=False,model_steps=steps,
           reused_pairs=skipped,projections=proj,layout='HRU binary, motion 010 011 100 101, pre-step mm: x y left right')
