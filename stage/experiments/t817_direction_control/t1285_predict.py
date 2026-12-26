"""I85. One forecast: recompute heading, distance and time on G84."""
from t1178_control import *
from t1240_response import resource
from t1246_cross import save
from concurrent.futures import ThreadPoolExecutor
import math,queue,numpy as np
PRE=R/'t1284_longitudinal_bridge'
O=R/'t1282_shared_boundary'
P=R/'t1252_scan_clock'
COL='goal_dx goal_dy yaw survival v cosine distance H D S'
def values(x):
    dx,dy,angle,s,u=x.T
    v=(.5+.5*u.astype('f4').astype(float))**2
    z=dx+1j*dy
    c=np.maximum(np.cos(np.angle(z)-angle),0.)
    d=abs(z)
    return np.column_stack((dx,dy,angle,s,v,c,d,.03*v*c*s,-.005*d*s,-.005*s))
def batch(xs):
    import torch as t
    r=t.as_tensor(np.stack(xs),device='cuda',dtype=t.float64)
    g=r[:,:,:2];yaw,s,u=r[:,:,2:].unbind(-1)
    v=(u.float().double()+1).square()/4
    d=g.norm(dim=2)
    c=((g[:,:,0]*yaw.cos()+g[:,:,1]*yaw.sin())/d.clamp_min(1e-15)).relu()
    return t.cat((r[:,:,:4],t.stack([v,c,d,s*.03*c*v,-s*d*.005,-s*.005],2)),2).cpu().numpy()
def fixture():
    x=np.array([[1.,0.,0.,1.,1.],[-1.,0.,0.,1.,0.],[0.,2.,math.pi/2,.5,0.],[1.,0.,0.,0.,-1.]])
    a=values(x)[:,7:]
    expected=[[.03,-.005,-.005],[0.,-.005,-.005],[.00375,-.005,-.0025],[0.,0.,0.]]
    assert abs(a-expected).max()<1e-12
    return a.tolist()
def pre(src,out,tag):
    cold=tag=='FORECAST'
    files={};refs=[]
    for folder in [PRE,O,P]:
        path=folder/(tag+'.json');m=load(path);assert not m['labels_read']
        files[rel(path)]=sha(path);files.update(m['arrays']);refs.append(m.get('data',m))
    verify(files);meta,o,p=refs;arms=meta['arms']
    base=np.load(PRE/(tag+'_BRIDGE.npy'),mmap_mode='r')
    raw=np.load(O/(tag+'_DELTA.npy'),mmap_mode='r')
    buf=np.full((738400,10),np.nan);result={}
    def span(n):
        a=arms[n];return slice(a['start'],a['start']+a['length'])
    def read(n):
        a=arms[n];w=o['arms'][n];r=p['records'][n]
        assert a['ids']==r['ids']==w['ids'] and a['start']==w['start']
        assert src['tasks'][n][0]==w['k']==r['k'] and a['length']==100*len(r['actions'])==100*(18-r['k'])
        sl=span(n);b=base[sl];d=raw[sl];gx,gy=w['goal']
        assert abs(b[:,2]-d[:,6]).max()<1e-9
        u=np.array(r['actions'])[:,0]
        seq=np.repeat(u,100) if cold else u[np.arange(len(b))//100]
        return np.column_stack([gx-b[:,0],gy-d[:,4],d[:,5],b[:,2],seq])
    cores=queue.SimpleQueue()
    for core in [8,9,10,11,12,13,15,24,25,26,27,28,29,31]:cores.put(core)
    def bind():os.sched_setaffinity(0,{cores.get()})
    with ThreadPoolExecutor(14,initializer=bind) as pool:
        for L in (1200,1300):
            ns=sorted(n for n in arms if arms[n]['length']==L)
            for i in range(0,len(ns),42):
                resource(out);keys=ns[i:i+42];jobs=list(pool.map(read,keys))
                vals=pool.map(values,jobs) if cold else batch(jobs)
                for n,b in zip(keys,vals,strict=True):
                    assert b[:,6].min()>1e-12 and b[:,3].min()>=-1e-10 and b[:,3].max()<=1+1e-10
                    buf[span(n)]=b;v=arms[n];q=v['ten'].copy()
                    q[1:4]=[math.fsum(a) if cold else float(a.sum()) for a in b[:,7:].T]
                    result[n]=dict(start=v['start'],length=L,ten=q,I=math.fsum(q),ids=v['ids'],goal=o['arms'][n]['goal'])
    assert len(result)==610 and sum(v['length'] for v in result.values())==len(buf)
    groups={}
    for f,rows in meta['groups'].items():
        g=groups[f]={}
        for key,w in rows.items():
            ns=w['names'];h=g[key]=dict(names=ns,valid=w['valid'])
            if not w['valid']:continue
            t=[result[n]['ten'] for n in ns];co=[-1,1] if len(ns)==2 else [1,-1,-1,1]
            if cold:v=[math.fsum(a*b for a,b in zip(co,c)) for c in zip(*t)]
            else:v=(np.array(co)@np.array(t)).tolist()
            assert max(abs(v[j]-w['ten'][j]) for j in range(10) if j not in (1,2,3))<=1e-9
            h.update(ten=v,I=math.fsum(v),G=w['G'])
    return dict(inputs=files,arrays=save(out,tag+'_CLOCK',buf),data=dict(arms=result,groups=groups),
                columns=COL,forecast_steps=len(buf),labels_read=False,internal_steps=0)
