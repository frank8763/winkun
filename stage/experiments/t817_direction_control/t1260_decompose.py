"""T1260. Factorial substitutions strictly after forecast sealing. No values returned to the forecaster."""
from t1178_control import *
from t1240_response import M,resource
from t1243_score import decode as native
from t1243_geometry import yaw,orient,forward,first
from t1253_shape import mmap,sources
from t1259_score import T,Z
from t1260_chord import I,B,P
import numpy as np,math

def share(x,cold):
    assert x.ndim==2 and x.shape[1]==256
    out=np.empty((len(x),8))
    if cold:
        for j in range(8):
            bit=1<<j
            indices=[u for u in range(256) if not u&bit]
            weights=np.array([1/(8*math.comb(7,u.bit_count())) for u in indices])
            a=(x[:,np.array(indices)+bit]-x[:,indices])*weights
            out[:,j]=[math.fsum(row) for row in a]
    else:
        masks=(np.arange(256)[:,None]>>np.arange(8))&1
        card=masks.sum(1)
        for j in range(8):
            y=[]
            for r in range(8):
                a=np.flatnonzero((card==r)&(masks[:,j]==0))
                b=np.flatnonzero((card==r+1)&(masks[:,j]==1))
                y.append(np.mean(x[:,b]-x[:,a],axis=1))
            out[:,j]=np.mean(y,axis=0)
    assert np.max(abs(out.sum(1)-(x[:,-1]-x[:,0])))<=1e-9
    return out

def combine(q,r,p,w,cold):
    # q,p are I and r,w are measured. Bit set selects I.
    if cold:
        from t1179_cold import ang
        phi=np.array([math.remainder(ang(a)-ang(b),math.tau) for a,b in zip(q,r)])
        qa=orient(r,phi,True);rb=orient(q,-phi,True)
        poses=[];dots=[]
        for h in range(256):
            v=r.copy()
            if h&1:v[:,0]=q[:,0]
            if h&2:v[:,1]=q[:,1]
            if h&8:v[:,2]=q[:,2]
            v[:,3:7]=[r[:,3:7],qa,rb,q[:,3:7]][(h>>2)&3]
            if h&16:v[:,7]=q[:,7]
            if h&32:v[:,9]=q[:,9]
            if h&64:v[:,[8,10,11,12]]=q[:,[8,10,11,12]]
            poses.append(v);dots.append(p if h&128 else w)
        return np.stack(poses,axis=1).reshape(-1,13),np.stack(dots,axis=1).reshape(-1,2)
    flags=((np.arange(256)[:,None]>>np.arange(8))&1).astype(bool)
    which=flags[:,[0,1,3,3,3,3,3,4,6,5,6,6,6]]
    z=np.where(which[None],q[:,None],r[:,None])
    theta=(yaw(q)-yaw(r))[:,None]*(flags[:,2].astype(int)-flags[:,3].astype(int))[None]
    z=z.reshape(-1,13)
    z[:,3:7]=orient(z,theta.ravel(),False)
    y=np.where(flags[None,:,7,None],p[:,None],w[:,None])
    return z,y.reshape(-1,2)

def project(payload,model,dev):
    cold=dev is None
    q,r,p,w=map(np.stack,zip(*payload))
    z,y=combine(q,r,p,w,cold)
    if cold:
        import t1179_cold as geo
        dist=geo.geometry(z,y,.22,model)
    else:
        import t1179_main as geo
        dist=geo.geometry(dev,z,y,np.full(len(y),.22),model)
    assert np.isfinite(dist).all()
    x=1000*dist.min(1).reshape(-1,256)
    part=dist.argmin(1).reshape(-1,256)
    return x,part,share(x,cold)

def decode(jobs,cold,out):
    assert (out/'SEAL.json').is_file()
    role='INDEPENDENT' if cold else 'MAIN';tag='FORECAST' if cold else 'MAIN_FORECAST'
    table={};model=load(M)
    itr=mmap(I/(tag+'_TRACE.npy'));dtr=mmap(out/(tag+'_TRACE.npy'))
    truth=mmap((Z if cold else T)/(role+'_MEASURED.npy'))
    pg=sources(tag)[2]
    # Small per-arm metadata (including native array offsets) is supplied only to score workers.
    for ix,(job,i0,d0,s,people,stop) in enumerate(jobs):
        if ix%6==0:resource(out)
        i,n,N,evt,q,w,*_=native(job,cold)
        assert len(q)==N+1 and len(w)==N
        L=min(N,stop[0],stop[1]);K=min(L,stop[2])
        a=itr[i0:i0+L];v=forward(people,L,cold)
        gaps=[pg[i,:L,:,0],a[:,13:15],truth[s:s+L,:2],dtr[d0:d0+K,13:15]]
        row=dict(common=L,d_visible=K,first=[first(g<50,cold) for g in gaps],sides=[])
        todo=[]
        for c in range(2):
            jx=[int(np.argmin(g[:,c])) for g in gaps]
            vals=[float(g[j,c]) for g,j in zip(gaps,jx)]
            at=jx[1];shift=float(gaps[2][at,c]-vals[2])
            assert shift>=0.
            alert=row['first'][1][c]
            side=dict(min_step=[j+1 for j in jx],minimum=vals,timing=shift,points=[])
            for j in sorted(set([at,jx[2]]+([alert-1] if alert else []))):
                step=dict(step=j+1,mm=[float(g[j,c]) if j<len(g) else None for g in gaps])
                side['points'].append(step)
                todo.append((a[j,:13].copy(),q[j].copy(),v[j,c].copy(),w[j,c].copy()))
            row['sides'].append(side)
        table[n]=[(N,evt,q[:-1].copy()),row,todo]
    if cold:annotate(table,model,None,out)
    return table

def annotate(table,model,dev,out):
    names=sorted(table)
    for i in range(0,len(names),24):
        resource(out)
        ns=names[i:i+24]
        payload=[v for n in ns for v in table[n].pop()]
        x,part,values=project(payload,model,dev)
        k=0
        for n in ns:
            row=table[n][1]
            for side in row['sides']:
                for h in side['points']:
                    assert abs(x[k,0]-h['mm'][2])<=1e-9 and abs(x[k,255]-h['mm'][1])<=1e-9
                    y=values[k];planar=float(y[:3].sum());other=float(y[3:].sum())
                    h.update(factors=y.tolist(),planar=planar,other=other,restore_xy_yaw=float(x[k,248]),
                        part_R_I_restore=part[k,[0,255,248]].tolist(),
                        dominant=bool(planar<0 and abs(planar)>abs(other) and x[k,248]>=50))
                    if h['step']==side['min_step'][1]:
                        assert abs(planar+other+side['timing']-(side['minimum'][1]-side['minimum'][2]))<=1e-9
                    k+=1
        assert len(x)==k
