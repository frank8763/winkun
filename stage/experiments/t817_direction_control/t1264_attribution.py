"""T1264. Native TRAIN log decoding and four-factor attribution after prediction sealing."""
from t1264_flow import D0,mmap,forward,resource
from t1178_control import *
from t1243_geometry import local,yaw
from t1251_rays import cold_rays,tensor_rays
import gzip,itertools,math,numpy as np
def unpack(job,cold,trace,flow):
    n,k,folder,c,start,last,cut,people,goal=job
    offset=100*k
    with gzip.open(ROOT/folder/'ticks.jsonl.gz','rb') as fd:
        if cold:rows=[json.loads(l) for l in itertools.islice(fd,offset-1,None)]
        else:rows=list(map(json.loads,fd))[offset-1:]
    N=len(rows)-1;L=min(N,cut)
    assert 0<L<=N<=1800-offset and all(v['step']==offset+j for j,v in enumerate(rows))
    assert not any(v['contact'] for v in rows[:-1])
    if cold:
        times=np.arange(offset+1,offset+1+L)[:,None]*.002
        h=np.stack([np.asarray(o)+times*np.asarray(v) for o,v in zip(c['origin'][:2],c['velocity'][:2])],axis=1)
        q=np.array([v['qpos'][:13] for v in rows[:L+1]])
        terms=np.array([[v['terms'][0],v['terms'][6]] for v in rows[1:]])
    else:
        h=np.asarray(c['origin'][:2])[None]+np.arange(offset+1,offset+L+1)[:,None,None]/500*np.asarray(c['velocity'][:2])[None]
        q=np.asarray([v['qpos'] for v in rows[:L+1]])[:,:13].copy()
        terms=np.asarray([v['terms'] for v in rows[1:]])[:,[0,6]]
    real,w=local(q,h,cold)
    d=trace[start:start+L+1,:13].copy() if L<1800-offset else np.vstack([trace[start:start+L,:13],last])
    assert d.shape==real.shape==(L+1,13)
    return (d,real,forward(people,L,cold),w,np.asarray(goal),terms[:L],flow[start:start+L].copy()),(N,terms.sum(0).tolist())
def permute(x):
    n=int(math.log2(x.shape[1]));y=np.zeros((len(x),n))
    for seq in itertools.permutations(range(n)):
        m=0
        for j in seq:
            z=m|(1<<j);y[:,j]+=x[:,z]-x[:,m];m=z
    return y/math.factorial(n)
def binomial(x,n):
    import torch as t
    z=t.as_tensor(x,dtype=t.float64,device='cuda')
    bit=(t.arange(2**n,device='cuda')[:,None]>>t.arange(n,device='cuda'))&1
    size=bit.sum(1)
    out=[]
    for j in range(n):
        a=z[:,bit[:,j]==0];b=z[:,bit[:,j]==1]
        r=size[bit[:,j]==0];out.append(t.stack([(b-a)[:,r==k].mean(1) for k in range(n)]).mean(0))
    return t.stack(out,1).cpu().numpy()
def factors(raw,cold):
    d,q,p,w,goal,y,f=raw;L=len(y)
    if cold:
        dist=[]
        for mask in range(4):
            x=(q if mask&1 else d)[:,0]-goal[0];z=(q if mask&2 else d)[:,1]-goal[1]
            dist.append(abs(x+1j*z))
        prog=80*np.clip(-np.diff(np.stack(dist,1),axis=0),-.02,.02)
        rays=[]
        for m in range(16):
            a=(q if m&4 else d)[1:].copy()
            a[:,0]=(q if m&1 else d)[1:,0]
            a[:,1]=(q if m&2 else d)[1:,1]
            rays.append(cold_rays(a,w if m&8 else p)[:,1])
        near=np.stack(rays,1)
        cp,cn=permute(prog),permute(near)
    else:
        import torch as t
        flags=(np.arange(16)[:,None]&(1<<np.arange(4)))>0
        xy=np.where(flags[None,:4,:2],q[:,None,:2],d[:,None,:2])
        dist=t.linalg.vector_norm(t.tensor(xy-goal,dtype=t.float64,device='cuda'),dim=2)
        prog=(-80*t.diff(dist,dim=0).clamp(-.02,.02)).cpu().numpy()
        a=np.where(flags[None,:,2,None],q[1:,None,:],d[1:,None,:])
        a[:,:,:2]=np.where(flags[None,:,:2],q[1:,None,:2],d[1:,None,:2])
        h=np.where(flags[None,:,3,None,None],w[:,None],p[:,None])
        near=tensor_rays(a.reshape(-1,13),h.reshape(-1,2,2))[:,1].reshape(L,16)
        cp=binomial(prog,2);cn=binomial(near,4)
    assert np.max(abs(f[:,:2]-np.column_stack((prog[:,0],near[:,0]))))<=1e-9
    err=y-np.column_stack((prog[:,-1],near[:,-1]))
    assert np.max(abs(f[:,:2]+np.column_stack((cp.sum(1),cn.sum(1)))+err-y))<=1e-9
    ang=yaw(d[1:])-yaw(q[1:])
    motion=np.abs(np.column_stack((d[1:,:2]-q[1:,:2],np.arctan2(np.sin(ang),np.cos(ang)),d[1:,[7,9]]-q[1:,[7,9]])))*1000
    v=np.column_stack((f,y,cp,err[:,0],cn,err[:,1],motion))
    assert v.shape==(L,21) and np.isfinite(v).all()
    return np.vstack((np.zeros(21),np.cumsum(v,axis=0)))
def decode(jobs,cold,out):
    assert (out/'SEAL.json').is_file()
    tag='FORECAST' if cold else 'MAIN_FORECAST'
    trace=mmap(D0/'FORECAST_TRACE.npy');flow=mmap(out/(tag+'_FLOW.npy'))
    result={}
    for j,job in enumerate(jobs):
        if j%4==0:resource(out)
        raw,info=unpack(job,cold,trace,flow)
        result[job[0]]=(factors(raw,True) if cold else raw,info)
    return result
def segment(u,v,start,end):
    if end<=start:return None
    a,b=u[end]-u[start],v[end]-v[start]
    y=b-a
    assert abs(y[0]+sum(y[8:11])-y[6])<=1e-9 and abs(y[1]+sum(y[11:16])-y[7])<=1e-9
    return dict(steps=end-start,flow=y[:8].reshape(4,2).tolist(),progress=y[8:11].tolist(),near=y[11:16].tolist(),
                motion=[(x[16:]/(end-start)).tolist() for x in (a,b)])
def paired(ns,paths):
    a,b=[paths[n] for n in ns];m=min(len(a),len(b))-1
    return dict(all=segment(a,b,0,m),first=segment(a,b,0,min(100,m)),later=segment(a,b,100,m))
