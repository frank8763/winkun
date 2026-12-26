"""Post-seal diagnostic. The angle box is a certificate, never an action search."""
from t1178_control import *
from t1240_response import M,resource
from t1253_shape import sources,path,mmap
from t1254_shape import five
from t1243_score import decode as native
import numpy as np, math
A=R/'t1253_drift_onset'
def envelope(grid,error,cold):
    # One grid per probe, independently bound each wheel despite simultaneous evaluation.
    assert grid.shape==(len(error),32,5)
    if cold:
        answer=[]
        for mat,err in zip(grid,error):
            lo=[];hi=[]
            for k in range(5):
                margin=0. if k<3 else math.hypot(120.,35.)*float(err[k-3])/32
                lo.append(float(min(mat[:,k]))-margin)
                hi.append(float(max(mat[:,k]))+margin)
            answer.append([min(lo)-1e-9,min(hi)+1e-9])
        return np.asarray(answer).reshape(-1,2)
    b=np.zeros((len(error),5));b[:,3:]=125.*error/32.
    return np.column_stack(((grid.min(1)-b).min(1)-1e-9,(grid.max(1)+b).min(1)+1e-9))
def fixture(cold):
    m=load(M)
    for j in (1,3):
        assert m['vehicle_geom_size'][j+2]==[.12,.035,0.] and m['vehicle_geom_pos'][j+2]==[0.,0.,0.]
        assert m['jnt_axis'][j]==[0.,0.,1.] and m['body_pos'][j+2]==[0.,0.,0.]
        assert all(m['jnt_pos'][k]==[0.,0.,0.] for k in (j,j+1))
        assert m['jnt_qposadr'][j]==6+j and m['geom_bodyid'][j+24]==j+2
    x=np.full((2,32,5),90.)
    x[0,:,3]=50.3;x[0,:,4]=51.
    x[1,:,3]=50.+.125*((np.arange(32)+.5)/16.-1.)
    err=np.array([[.001,.02],[.001,0.]])
    test=envelope(x,err,cold)
    assert 50.<test[0,0]<50.3<test[0,1] and test[1,0]<=49.875 and test[1,1]>=50.125
    g=np.array([[50.,51.],[49.,50.],[0.,.001]])
    v=clocks(g,cold)
    assert v==(['front',3],[2,3])
    return [test[0].tolist(),test[1].tolist(),v[0],v[1]]
def clocks(g,cold):
    if cold:
        from t1243_geometry import hit,first
        e=hit(g,True)
        return e,first(g[:e[1] or len(g)]<50.,True)
    h=g<=0.;t=int(h.any(1).argmax()+1) if h.any() else 0
    label=['none','front','rear','both'][int(h[t-1]@[1,2])] if t else 'none'
    mask=g[:t or len(g)]<50.
    return [label,t],np.where(mask.any(0),mask.argmax(0)+1,0).tolist()
def disputes(row,cold):
    # (one-based time, person 0/1, threshold)
    e,f=row['events'],row['first50'];out=[]
    if cold:
        for c,(p,r) in enumerate(zip(f[0],f[3])):
            if p!=r:out.append([min(x for x in (p,r) if x),c,50])
        if e[0]!=e[3]:
            t=min(x for x in (e[0][1],e[3][1]) if x)
            for c,k in enumerate(['front','rear']):
                if (e[0][1]==t and e[0][0] in (k,'both'))!=(e[3][1]==t and e[3][0] in (k,'both')):
                    out.append([t,c,0])
    else:
        m=np.asarray([f[0],f[3]])
        for c in np.flatnonzero(m[0]!=m[1]):
            out.append([int(np.where(m[:,c]>0,m[:,c],row['L']+1).min()),int(c),50])
        z={'none':0,'front':1,'rear':2,'both':3}
        t=min(e[0][1] or row['L']+1,e[3][1] or row['L']+1)
        mask=(z[e[0][0]] if e[0][1]==t else 0)^(z[e[3][0]] if e[3][1]==t else 0)
        for c in range(2):
            if mask&(1<<c):out.append([t,c,0])
    assert len(out)<=4 and all(0<x[0]<=row['L'] for x in out)
    return out

def project(group,model,dev):
    cold=dev is None
    q,u,r=[np.concatenate(z) for z in zip(*[v[:3] for v in group])]
    specs=[t for row in group for t in row[3]]
    ids=[];pos=0
    for car,_,_,points in group:
        ids.extend(pos+x[0]-1 for x in points);pos+=len(car)
    assert pos==len(q)==len(u)==len(r)
    ids=np.asarray(ids,dtype=int)
    arms=np.array([t[1] for t in specs],dtype=int)
    if cold:
        s=q.copy();s[:,7]=r[:,7];s[:,9]=r[:,9]
        c=s.copy();c[:,:2]=r[:,:2];c[:,3:7]=r[:,3:7]
        err=np.abs(r[ids][:,[7,9]]-q[ids][:,[7,9]])
        z=np.repeat(q[ids,None,:],32,axis=1)
        for j in range(32):
            z[:,j,7]+=(2*j-31)/32*err[:,0]
            z[:,j,9]+=(2*j-31)/32*err[:,1]
    else:
        s=np.where(np.isin(np.arange(13),[7,9]),r,q)
        c=np.where(np.isin(np.arange(13),[0,1,3,4,5,6,7,9]),r,q)
        err=abs((s-q)[ids][:,[7,9]])
        z=np.broadcast_to(q[ids,None,:],(len(ids),32,13)).copy()
        z[:,:,[7,9]]+=err[:,None,:]*((np.arange(32)+.5)/16.-1.)[None,:,None]
    cars=np.concatenate([s,c,z.reshape(-1,13)])
    ppl=np.concatenate([u,u,np.repeat(u[ids],32,axis=0)])
    g=five(cars,ppl,model,dev)
    assert g.shape==(2*pos+32*len(ids),2,5) and np.isfinite(g).all()
    full=np.stack((g[:pos],g[pos:2*pos]),axis=1)
    grid=g[2*pos:].reshape(len(ids),32,2,5)[np.arange(len(ids)),:,arms,:]
    bounds=envelope(grid,err,cold)
    at=it=0;result=[]
    for a,_,_,points in group:
        end=at+len(a);p=it+len(points)
        result.append((full[at:end].copy(),bounds[it:p].copy(),err[it:p].copy()))
        at=end;it=p
    assert at==len(q) and it==len(ids)
    return result
def decode(jobs,cold,out):
    assert (out/'SEAL.json').is_file()
    tag='FORECAST' if cold else 'MAIN_FORECAST'
    banks=sources(tag);pkt=mmap(A/(tag+'_PACKET.npy'));model=load(M);rows={}
    for off in range(0,len(jobs),6):
        resource(out);group=[];keys=[]
        for job,idx,start,N,evt,L,probes in jobs[off:off+6]:
            i,n,actual,event,real,w,_,_,_=native(job,cold)
            assert (N,evt,L)==(actual,event,len(w)) and len(real)==L+1
            q=path(banks,i,idx,L,cold);u=pkt[start:start+L,:,:2]
            group.append((q,u,real[:-1],probes));keys.append(n)
        rows.update(zip(keys,project(group,model,None) if cold else group))
    return rows
def gpu(rows,out):
    from t1179_main import Device
    device=Device();model=load(M);names=sorted(rows)
    for i in range(0,len(names),12):
        resource(out);batch=names[i:i+12]
        rows.update(zip(batch,project([rows[n] for n in batch],model,device)))
