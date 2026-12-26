"""Stage T1010: directly regress the contrast with one fixed piecewise-linear ensemble."""
import os,sys,math,time,fcntl,json,traceback,importlib
from pathlib import Path
import numpy as np
from t1008_readback import E,R,D,t,s,fixed,read,write,base,IdleGPU,guard
OUT=R/'t1010_direct'
AUTH=D/'T1010_DIRECT_AUTHORIZATION.json'
W=E/'paper_20261216/supplement'
OLD=R/'t1007_split'
SEEDS=list(range(2026121610,2026121618))
def inputs():
    import torch
    dep=[Path(__file__).resolve(),D/'T1010_DIRECT_PROTOCOL.md',D/'T1010_DIRECT_SOURCES.md',
         E/'t1008_readback.py',E/'t969_analysis.py',E/'t988_workers.py',D/'T1007_SPLIT_SPEC.md',
         OLD/'LOCAL_READBACK.json',R/'t1009_evidence/LOCAL_READBACK.json',
         *[OLD/'cold'/f'slot{i}/RESULT.json' for i in range(16)],
         *[W/k for k in ('development.json','study_A.json','study_B.json','SHA256SUMS')]]
    return {base.pin(f):fixed.sha(f) for f in dep}
def pred(w,x,cold=False):
    z=np.clip((np.asarray(x)-w['mean'])/w['scale'],-4.,4.)
    a,b,c,d,e,f=map(np.asarray,w['params'])
    if cold:
        out=[]
        for j in range(8):
            h=np.maximum(0,z@a[j]+b[j])
            h=np.maximum(0,h@c[j]+d[j])
            out.append((h@e[j]+f[j])[:,0])
        r=np.array([math.fsum(v)/8 for v in zip(*out)])
    else:
        h=np.maximum(0,np.matmul(z,a)+b)
        h=np.maximum(0,h@c+d)
        r=(h@e+f).mean(0).ravel()
    return np.clip(w['ym']+w['ys']*r,-1,1)
def stats(p,y):
    return dict(rmse=float(np.mean((p-y)**2)**.5),mae=float(np.abs(p-y).mean()),
        correct=int(((abs(y)>=.01)&(p*y>0)&(abs(p)>1e-12)).sum()),active=int((abs(y)>=.01).sum()))
def init():
    stacks=[]
    for seed in SEEDS:
        g=np.random.default_rng(seed);p=[]
        for i,j in [(21,64),(64,64),(64,1)]:
            p.extend([g.uniform(-1/math.sqrt(i),1/math.sqrt(i),(i,j)),np.zeros((1,j))])
        stacks.append(p)
    return [np.stack(x) for x in zip(*stacks)]
def check_last(X,Y,prev,new):
    maximum=0.
    for j in range(8):
        a,b,c,d,e,f=[p[j] for p,m,v in prev]
        h=np.maximum(0,X@a+b);u=np.maximum(0,h@c+d)
        dz=2*(u@e+f-Y)/len(Y);du=(dz@e.T)*(u>0);dh=(du@c.T)*(h>0)
        grads=[X.T@dh,dh.sum(0,keepdims=True),h.T@du,du.sum(0,keepdims=True),u.T@dz,dz.sum(0,keepdims=True)]
        for k,(g,(p,m,v)) in enumerate(zip(grads,prev)):
            if k%2==0:g=g+2e-4*p[j]
            mh=(.9*m[j]+.1*g)/(1-.9**600);vh=(.999*v[j]+.001*g*g)/(1-.999**600)
            ref=p[j]-.003*mh/(np.sqrt(vh)+1e-8)
            maximum=max(maximum,float(abs(ref-new[k][j]).max()))
    assert maximum<1e-7
    return maximum
def fit(x,y,test,gpu):
    import torch as T
    device='cuda' if gpu.meta['enabled'] else 'cpu'
    mu=x.mean(0);sd=x.std(0).clip(1e-6);ym=float(y.mean());ys=float(y.std())
    X=((x-mu)/sd).clip(-4,4);Y=((y-ym)/ys)[:,None]
    tens=lambda a:T.as_tensor(a,device=device,dtype=T.float64)
    p=[tens(a).requires_grad_() for a in init()]
    opt=T.optim.Adam(p,lr=.003,foreach=False,fused=False)
    def forward(z):
        a,b,c,d,e,f=p
        return T.relu(T.relu(z@a+b)@c+d)@e+f
    tx,ty=tens(X),tens(Y)
    for step in range(600):
        if step%20==0:gpu.check()
        if step==599:
            prev=[tuple(v.detach().cpu().numpy().copy() for v in [q,opt.state[q]['exp_avg'],opt.state[q]['exp_avg_sq']]) for q in p]
        opt.zero_grad(set_to_none=True)
        loss=(forward(tx)-ty).square().mean((1,2)).sum()+1e-4*sum(q.square().sum() for q in p[::2])
        loss.backward();opt.step()
    gpu.check()
    values=[q.detach().cpu().numpy() for q in p]
    w=dict(mean=mu.tolist(),scale=sd.tolist(),ym=ym,ys=ys,params=[v.tolist() for v in values])
    with T.no_grad():
        main=(ym+ys*forward(((tens(test)-tens(mu))/tens(sd)).clamp(-4,4)).mean(0).flatten()).clamp(-1,1).cpu().numpy()
    cold=pred(w,test,True);err=float(np.max(abs(main-cold)))
    assert np.isfinite(main).all() and err<1e-7 and np.array_equal(np.sign(main),np.sign(cold))
    return w,main,dict(last=check_last(X,Y,prev,values),pred=err)
def run():
    import torch as T
    T.set_num_threads(1);T.use_deterministic_algorithms(True)
    assert s.workers._resources()[0]==s.workers.CORES and os.sched_getaffinity(0)=={14}
    assert not OUT.exists() and not AUTH.exists()
    assert fixed.sha(W/'development.json')=='35ef4785b754abc8d99c997fdbff2904873a6a521c4c1ff76c95d6b3fb91b8b1'
    for line in (W/'SHA256SUMS').read_text().splitlines():
        h,n=line.split();assert fixed.sha(W/n)==h
    assert fixed.sha(OLD/'LOCAL_READBACK.json')=='35b7f80e1e85f491ad41b392d3b3b0da7bfb55b1c4f4e19595740cc495702017'
    t.check_receipt(OLD/'LOCAL_READBACK.json')
    pins=inputs()
    write(AUTH,dict(inputs=pins,service_pid=os.getpid(),service_ticks=fixed.base.service.startticks(os.getpid()),
        seeds=SEEDS,folds=6,full_fit=1,steps=600,physics=0,actor=0,seconds=900,bytes_max=12*2**20,
        torch=str(T.__version__),adam_sha=fixed.sha(Path(importlib.import_module('torch.optim.adam').__file__)),numpy=np.__version__))
    OUT.mkdir()
    rows=read(W/'development.json')
    cold={(r['dataset'],r['index']):r for i in range(16) for r in read(OLD/'cold'/f'slot{i}/RESULT.json')['rows']}
    assert [(r['batch'],r['index']) for r in rows]==[divmod(i,192) for i in range(576)]
    x=np.array([r['x'] for r in rows]);y=np.array([r['cost'][0]-r['cost'][1] for r in rows])
    ref=[cold[k,j] for k in ('t997_rate','t1001_timing_rep','t1003_risk_readout') for j in range(192)]
    err=float(abs(x-np.array([r['feature'] for r in ref])).max())
    assert err<1e-7 and x.shape==(576,21)
    assert np.max(abs(y+np.diff(np.clip(1-np.array([r['gaps'] for r in ref]).min(2)/.1,0,1)).ravel()))<1e-12
    gpu=IdleGPU();oof=np.empty(576);ridge=oof.copy();checks=[]
    for f in range(6):
        test=np.arange(576)//4%6==f
        assert test.sum()==96
        w,oof[test],check=fit(x[~test],y[~test],x[test],gpu);checks.append(check)
        z=((x-w['mean'])/w['scale']).clip(-4,4)
        i,j=np.triu_indices(21);a=np.c_[np.ones(len(x)),z,z[:,i]*z[:,j]]
        b=a[~test];ridge[test]=(a[test]@np.linalg.solve(b.T@b+np.diag([0]+[.48]*252),b.T@y[~test])).clip(-1,1)
        print('Completed fixed fold',f,flush=True)
    w,dev,check=fit(x,y,x,gpu);checks.append(check)
    write(OUT/'WEIGHTS.json',w);w=read(OUT/'WEIGHTS.json')
    assert np.max(abs(pred(w,x,True)-dev))<1e-7
    previous={}
    for name in ['A','B']:
        starts=read(W/f'study_{name}.json')['starts'];z=np.array([r['x'] for r in starts])
        truth=np.array([r['delta'] for r in starts]);p=pred(w,z);q=pred(w,z,True)
        assert np.max(abs(p-q))<1e-7 and np.array_equal(np.sign(p),np.sign(q))
        previous[name]=dict(prediction=p.tolist(),error=float(abs(p-q).max()),metrics={k:stats(np.array([r['pred'][k] for r in starts]),truth) for k in ('direct','split')}|{'mlp':stats(p,truth)})
    assert pins==inputs()
    u,v=stats(oof,y),stats(ridge,y)
    if gpu.meta['enabled']:gpu.meta.update(peak_bytes=T.cuda.max_memory_allocated())
    a=dict(state='AUDIT_PASS',oof_mlp=u,oof_ridge=v,improved=all(u[k]<v[k] for k in ['mae','rmse']),
        mlp=oof.tolist(),ridge=ridge.tolist(),prior=previous,checks=checks,weights=fixed.sha(OUT/'WEIGHTS.json'),
        gpu=gpu.meta,feature_error=err,member_steps=33600,actor_updates=0,physics=0)
    write(OUT/'AUDIT.json',a)
    files=[AUTH,OUT/'WEIGHTS.json',OUT/'AUDIT.json',Path(__file__).resolve(),D/'T1010_DIRECT_PROTOCOL.md',D/'T1010_DIRECT_SOURCES.md']
    assert sum(p.stat().st_size for p in files)<12*2**20
    t.receipt(files,OUT/'LOCAL_READBACK.json')
    print(u,v,checks,gpu.meta,{n:r['metrics'] for n,r in previous.items()},a['weights'])
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not AUTH.exists() and not OUT.exists()
        try:run()
        except BaseException:
            if OUT.exists():write(OUT/'FAILURE.json',dict(trace=traceback.format_exc()))
            raise
