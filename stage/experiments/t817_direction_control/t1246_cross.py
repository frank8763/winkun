"""Only predictor-side data are decoded in this module. No policy is loaded."""
from t1178_control import *
from t1240_response import resource,extract,M,compare
from t1243_geometry import local,forward,geometry,hit
import numpy as np
A=R/'t1242_remainder'
X=R/'t1245_history_slip'
G=R/'t1243_contact_attribution'
def paths(cold):
    role='FORECAST' if cold else 'MAIN_FORECAST'
    return [np.load(p/(role+'.npy'),mmap_mode='r',allow_pickle=False) for p in (A,X,G)]
def cell_data(src,cold):
    role='FORECAST' if cold else 'MAIN_FORECAST'
    r,s=[load(p/(role+'.json')) for p in [A,X]]
    assert r['order']==s['order']==load(G/(role+'.json'))['order']
    jobs=[];missing=[]
    for n in sorted(src['tasks']):
        l,h=r['predictions'][n],s['predictions'][n]
        assert l['ids']==h['ids'] and l['action']==h['action']
        assert (l['readout'] is None)==(h['readout'] is None)
        if not l['readout']:
            missing.append(n);continue
        assert l['people']==h['people'] and len(l['people'])==2
        L=min(l['readout']['stop'],h['readout']['stop'])
        u,v=([z['action']]+z['subsequent'] for z in [l,h])
        assert len(u)==len(v)==18-src['tasks'][n][0] and 0<L<=100*len(u)
        j=next((i*100 for i,(x,y) in enumerate(zip(u,v)) if i*100<L and x!=y),L)
        assert j>=min(100,L)
        jobs.append((len(jobs),n,*src['tasks'][n],L,j,u,v,l['people'],l['ids']))
    assert [z[1] for z in jobs]==r['order'] and len(jobs)==610 and len(missing)==62
    return jobs,missing
def independent(e,m,lim,seq,k,serial,actions,L):
    d=e.fresh(m)
    for j in range(6):
        if k==6 or j>0:
            e.apply(d,seq[j,117:119],lim,True)
            for _ in range(100):e.mj.mj_step(m,d)
        q=d.qpos.copy();v=d.qvel.copy()
        e.update(d,seq[j])
        if serial or j==5:e.wheel(d,q,v)
    states=[]
    for t in range(L):
        if t%100==0:e.apply(d,actions[t//100],lim,True)
        states.append(d.qpos[:13].copy())
        e.mj.mj_step(m,d)
    assert not d.warning.number.any() and abs(d.time-.002*(100*k+L))<1e-10
    return np.asarray(states)
def main_path(e,m,lim,seq,k,serial,actions,L):
    d=e.fresh(m)
    for t,row in enumerate(seq,start=k-5):
        if t:
            e.apply(d,row[117:119],lim,False)
            e.mj.mj_step(m,d,nstep=100)
        old=d.qpos.copy(),d.qvel.copy()
        e.update(d,row)
        if serial or t==k:e.wheel(d,*old)
    trace=np.empty((L,13))
    for j in range(0,L,100):
        e.apply(d,actions[j//100],lim,False)
        for t in range(j,min(j+100,L)):
            trace[t,:]=d.qpos[:13]
            e.mj.mj_step(m,d)
    assert not d.warning.number.any() and round(500*d.time)==k*100+L
    return trace
def worker(jobs,cold,out):
    if cold:import t1184_cold as engine
    else:import t1184_main as engine
    from t1184_wheel import wheel_contract
    m,lim=engine.vehicle();wheel_contract(m)
    a,b,g=paths(cold);results={}
    for row in jobs:
        resource(out)
        i,n,k,folder,L,j,u,v,p,ids=row
        with (ROOT/folder/'decisions.jsonl').open('rb') as f:seq,act,dig=extract(f,k,cold)
        assert dig==ids and act.tolist()==u[0]==v[0]
        assert k==round(18*(1-seq[-1,112])) and max(abs(seq[:,112]-1+np.arange(k-5,k+1)/18))<3e-7
        cross=[];err=0.
        for s,fixed,ref in [(0,v,a),(1,u,b)]:
            if j==L:raw=ref[i,:L].copy()
            else:
                raw=(independent if cold else main_path)(engine,m,lim,seq,k,s,fixed,L)
                delta=float(abs(raw[:min(j+1,L)]-ref[i,:min(j+1,L)]).max())
                assert delta<=1e-9,(i,j,delta)
                err=max(err,delta)
            cross.append(raw)
        results[i]=(np.stack(cross),err)
    if cold:
        z=project(jobs,results,b,g,None,out)
        return {i:(a,e,z[i]) for i,(a,e) in results.items()}
    return {i:(a,e,None) for i,(a,e) in results.items()}
def project(jobs,results,b,g,dev,out):
    model=load(M);outcome={};batchsize=6 if dev is None else 12
    for start in range(0,len(jobs),batchsize):
        resource(out)
        sub=jobs[start:start+batchsize];poses=[];persons=[]
        for i,n,k,folder,L,j,u,v,p,ids in sub:
            person=forward(p,L,dev is None)
            for q in [*results[i][0],b[i,:L]]:
                pose,_=local(q,None,dev is None)
                poses.append(pose);persons.append(person)
        d=geometry(np.concatenate(poses),np.concatenate(persons),model,dev)[:,:,0]
        offset=0
        for i,n,k,folder,L,j,u,v,p,ids in sub:
            x=d[offset:offset+3*L].reshape(3,L,2);offset+=3*L
            outcome[i]=np.concatenate((g[i,None,:L,:,0],x),axis=0)
        assert offset==len(d)
    return outcome
def save(out,name,arr):
    f=out/(name+'.npy')
    with f.open('xb') as h:np.save(h,arr,allow_pickle=False)
    z=np.load(f,mmap_mode='r',allow_pickle=False)
    assert np.isfinite(z).all() and np.array_equal(arr,z)
    return {rel(f):sha(f)}
def forecast(src,out,role,parallel):
    cold=role=='FORECAST'
    jobs,missing=cell_data(src,cold)
    parts=parallel(out,role,cold,jobs)
    table={k:v for block in parts for k,v in block.items()}
    assert len(table)==610
    if cold:d={i:x[2] for i,x in table.items()}
    else:
        from t1179_main import Device
        a,b,g=paths(cold)
        d=project(jobs,table,b,g,Device(),out)
    records={};cost=0;skipped=0;maxerr=0.
    crossed=np.zeros((610,2,1300,13));gap=np.zeros((610,4,1300,2))
    for i,n,k,folder,L,j,u,v,p,ids in jobs:
        q,err,_=table[i];maxerr=max(maxerr,err)
        if j==L:skipped+=1
        else:cost+=2*(100*k+L)
        clocks=[hit(z,cold) for z in d[i]]
        # Mask the part of each cell after its predicted first contact.
        limits=[clock[1] or L for clock in clocks]
        assert limits[0]==limits[3]==L
        for pos,t in enumerate(limits):
            gap[i,pos,:t]=d[i][pos,:t]
            if pos in [1,2]:crossed[i,pos-1,:t]=q[pos-1,:t]
        assert np.max(abs(d[i][0,:min(j+1,L)]-d[i][1,:min(j+1,L)]))<=1e-9
        assert np.max(abs(d[i][3,:min(j+1,L)]-d[i][2,:min(j+1,L)]))<=1e-9
        records[n]=dict(index=i,limit=L,first_changed_step=None if j==L else j+1,
                        clocks=clocks,stops=limits,ids=ids)
    assert cost<=2196000
    arrays={**save(out,role+'_CROSS',crossed),**save(out,role+'_GAP',gap)}
    return dict(records=records,missing=missing,arrays=arrays,labels_read=False,model_steps=cost,
          reused_pairs=skipped,prechange_max=maxerr,projections=sum(6*z[4] for z in jobs))
