"""Paired beat ledgers. Only called after the forecast seal."""
from t1265_near import D0,LAST,resource,mmap,grid
from t1264_attribution import unpack,yaw
import math,numpy as np

def factors(raw,cold):
    fields,h=raw
    d,q,p,w,goal,y,f=fields
    rays,rd=grid(d,q,p,w,cold)
    assert abs(rays[:,0]-f[:,1]).max()<=1e-9
    residual=y[:,1]-rays[:,-1]
    angle=yaw(q[1:])-yaw(d[1:])
    body=1000*np.column_stack((q[1:,0]-d[1:,0],np.arctan2(np.sin(angle),np.cos(angle)),q[1:,[7,9]]-d[1:,[7,9]]))
    near=np.column_stack((f[:,[1,3,5]],h[:,3],y[:,1]))
    z=np.column_stack((rd,residual,h[:,:3],near,f[:,[0,4]],y[:,0],h[:,4],body))
    assert z.shape==(len(y),20) and np.isfinite(z).all()
    assert abs(z[:,:4].sum(1)-(near[:,4]-near[:,0])).max()<=1e-9
    assert abs(z[:,4:7].sum(1)-(near[:,2]-near[:,1])).max()<=1e-9
    return np.vstack((np.zeros(20),z))

def decode(jobs,cold,out):
    assert (out/'SEAL.json').is_file()
    tag='FORECAST' if cold else 'MAIN_FORECAST'
    trace=mmap(D0/'FORECAST_TRACE.npy')
    f=mmap(LAST/'FORECAST_FLOW.npy');h=mmap(out/(tag+'_FLOW.npy'))
    result={}
    for j,job in enumerate(jobs):
        if j%4==0:resource(out)
        v,info=unpack(job,cold,trace,f)
        start=job[4];raw=(v,h[start:start+len(v[1])-1].copy())
        result[job[0]]=(factors(raw,True) if cold else raw,info)
    return result

def paired(ns,paths,ref,cold):
    a,b=[paths[n] for n in ns]
    L=min(len(a),len(b))-1
    w=b[:L+1]-a[:L+1]
    def part(t,k):
        if cold:
            vals=[math.fsum(x) for x in w[t+1:k+1,:15].T]
        else:
            vals=(b[t+1:k+1,:15].sum(0)-a[t+1:k+1,:15].sum(0)).tolist()
        x,y=map(float,(w[t,16],w[k,16]))
        return dict(stop=k,rd=vals[:4],fe=vals[4:7],near=vals[7:12],progress=vals[12:15],
                    x_mm=[x,y],speed_error_m_s=(y-x)/((k-t)*2),ID_mm=float(w[k,15]),
                    angles_mrad=w[k,17:].tolist())
    whole=part(0,L);beats=[part(s,min(s+100,L)) for s in range(0,L,100)]
    assert L==ref['steps'] and abs(sum(whole['rd'][:2])-ref['near'][0])<1e-9
    assert max(abs(whole['near'][j]-ref['flow'][k][1]) for k,j in enumerate([0,1,2,4]))<=1e-9
    for label in ('rd','fe','near','progress'):
        for j,x in enumerate(whole[label]):
            assert abs(math.fsum(z[label][j] for z in beats)-x)<=1e-9
    def peak(label):
        v=[abs(sum(z[label][:2])) for z in beats];m=max(v)
        return 0 if m<=1e-10 else next(i+1 for i,z in enumerate(v) if m-z<=1e-10)
    return dict(full=whole,beats=beats,peak_RD=peak('rd'),peak_FE=peak('fe'))
