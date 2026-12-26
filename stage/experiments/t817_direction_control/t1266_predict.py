"""Frozen endpoint test. Prediction module has no outcome readers."""
from t1178_control import *
import math, numpy as np
from concurrent.futures import ThreadPoolExecutor
import queue
DR=R/'t1260_chord_residual'
IR=R/'t1259_inertia_projection'
F=R/'t1264_motion_return'
H=R/'t1265_carry_near'
def arr(p):
    return np.load(p,mmap_mode='r',allow_pickle=False)
def coord(q):
    x,y,_,a,b,c,d,l,_,r=q[:10]
    return [float(1000*x),float(1000*y),1000*math.atan2(2*(a*d+b*c),1-2*(c*c+d*d)),float(1000*l),float(1000*r)]
def gpu(q):
    import torch as t
    u=t.as_tensor(q,device='cuda',dtype=t.float64)
    w,x,y,z=u[...,3:7].unbind(-1)
    phi=t.atan2(2*(w*z+x*y),1-2*(z.square()+y.square()))
    return (t.stack([u[...,0],u[...,1],phi,u[...,7],u[...,9]],-1)*1000).tolist()
def summ(a,cold):
    if cold:return [math.fsum(q) for q in a.reshape(-1,100)]
    import torch as t
    return t.tensor(a,device='cuda',dtype=t.float64).view(-1,100).sum(1).tolist()
def diff(a,cold):
    if cold:
        c=[-1,1] if len(a)==2 else [1,-1,-1,1]
        return [math.fsum(z*w for z,w in zip(b,c)) for b in zip(*a,strict=True)]
    b=np.asarray(a)
    return ((b[1]-b[0]) if len(a)==2 else (b[3]-b[2])-(b[1]-b[0])).tolist()
def pre(src,tag):
    cold=tag=='FORECAST'
    d,i,f,h=[load(base/(tag+'.json')) for base in [DR,IR,F,H]]
    for v in (d,i,f,h):
        assert not v['labels_read'];verify(v['arrays'])
    tr=[arr(b/(tag+'_TRACE.npy')) for b in (DR,IR)]
    y=arr(F/(tag+'_FLOW.npy'));z=arr(H/(tag+'_FLOW.npy'))
    assert y.shape==(738400,6) and z.shape==(738400,5)
    near=summ(y[:,5]-z[:,3],cold)
    names=sorted(n for n,r in d['records'].items() if r['valid'])
    assert len(names)==610 and set(src['tasks'])==set(h['arms'])
    def part(n):
        v=d['records'][n];u=i['records'][n]
        s=v['start'];L=v['length']
        assert v['ids']==u['ids'] and u['start']==f['arms'][n]['start']==h['arms'][n]['start']==s
        assert v['k']==src['tasks'][n][0] and s%100==0 and L==(18-v['k'])*100
        q=np.stack([np.vstack([x[s:s+L:100,:13],r['last']]) for x,r in zip(tr,[v,u])])
        delta=near[s//100:(s+L)//100]
        assert abs(math.fsum(delta)-(f['arms'][n]['G']-h['arms'][n]['G']))<=1e-9
        stop=min(r['case']['stop']-int(r['case']['event']!='none') for r in [v,u])
        meta=dict(stop=stop,FH=delta)
        if cold:meta.update(D=[coord(row) for row in q[0]],I=[coord(row) for row in q[1]])
        return meta,q
    if cold:
        cores=queue.SimpleQueue()
        for core in [8,9,10,11,12,13,15,24,25,26,27,28,29,31]:cores.put(core)
        def bind():os.sched_setaffinity(0,{cores.get()})
        with ThreadPoolExecutor(14,initializer=bind) as pool:pack=list(pool.map(part,names))
    else:
        pack=list(map(part,names))
        cooked=gpu(np.concatenate([q.transpose(1,0,2) for v,q in pack]))
        k=0
        for v,q in pack:
            p=cooked[k:k+q.shape[1]];k+=len(p)
            v.update(D=[j[0] for j in p],I=[j[1] for j in p])
        assert k==len(cooked)
    arms={n:v for n,(v,q) in zip(names,pack)}
    groups={}
    for g,b in [('pairs','orders'),('registered','registered'),('squares','squares')]:
        gr=groups[g]={}
        for key,w in h['groups'][b].items():
            ns=w['names'];a=gr[key]=dict(names=ns,valid=w['valid'])
            if not a['valid']:continue
            fh=diff([arms[n]['FH'] for n in ns],cold)
            assert abs(math.fsum(fh)-(f['groups'][b][key]['F']-w['H']))<=1e-9
            if cold:
                peak=max(map(abs,fh))
                j=next(j for j,x in enumerate(fh) if abs(x)>=peak-1e-10) if peak>1e-10 else None
            else:
                m=np.abs(fh);j=int(np.flatnonzero(m>=m.max()-1e-10)[0]) if m.max()>1e-10 else None
            a.update(FH=fh,peak_begin=j)
    return dict(arms=arms,groups=groups)
