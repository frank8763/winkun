"""Frozen scalar outputs, one extra training objective. Solve by low-rank updates and independent augmented QR."""
import os,fcntl,traceback,math,sys,hashlib,json
from pathlib import Path
import numpy as np
from t1011_readback import E,R,D,t,s,fixed,read,write,base,IdleGPU,guard
ROOT=fixed.ROOT
OUT=R/'t1013_joint'
AUTH=D/'T1013_JOINT_AUTHORIZATION.json'
W=E/'paper_20261216/supplement'
OLD=R/'t1007_split'
C=R/'t1012_transfer'
DEV=W/'development.json'
def norm(x):
    return np.max(np.abs(x)).item()
def design(x,rows,cold):
    tr=x[rows]
    if cold:
        mu=np.array([math.fsum(z)/len(z) for z in tr.T])
        sd=np.maximum(1e-6,[math.sqrt(math.fsum(v*v for v in z)/len(z)) for z in (tr-mu).T])
        z=np.maximum(-4,np.minimum(4,(x-mu)/sd))
        X=np.stack([np.ones(len(x)),*z.T,*[z[:,j]*z[:,k] for j in range(21) for k in range(j,21)]],1)
    else:
        mu=tr.mean(0);sd=tr.std(0).clip(1.e-6)
        z=np.clip((x-mu)/sd,-4,4);j,k=np.triu_indices(21)
        X=np.c_[np.ones(len(z)),z,z[:,j]*z[:,k]]
    return X,dict(mean=mu.tolist(),scale=sd.tolist())
def decode(y,cold=False):
    if cold:
        risk=lambda g:max(0.,min(1.,1.-min(g)/.10))
        return np.array([risk(v[:2])-risk(v[2:]) for v in y])
    q=np.clip(1-y.reshape(-1,2,2).min(2)/.1,0,1)
    return q[:,0]-q[:,1]
def loss_parts(y,cold):
    if cold:
        h=np.array([[float(a<=b),float(a>b),-float(c<=d),-float(c>d)] for a,b,c,d in y])
    else:
        j=np.argmin(y.reshape(-1,2,2),axis=2)
        h=np.eye(4)[j[:,0]]-np.eye(4)[j[:,1]+2]
    d=(h*y).sum(1);active=abs(decode(y,cold))>=.01
    return h,d,active
def solve(x,y,cold,device,watch):
    n,k=x.shape
    h,d,eligible=loss_parts(y,cold)
    lam=n*.001
    penalty=np.eye(k);penalty[0,0]=0.
    margin=.001*np.sign(d)
    if cold:
        import torch as T
        tensor=lambda x:T.as_tensor(x,dtype=T.float64,device=device)
        core=np.r_[x,math.sqrt(lam)*np.eye(k)[1:]]
        target=np.r_[y,np.zeros((k-1,4))]
        B=T.linalg.lstsq(tensor(core),tensor(target),driver='gels').solution.cpu().numpy()
        block=T.kron(T.eye(4,device=device,dtype=T.float64),tensor(core))
        rhs=tensor(target.T.flatten())
        extra=tensor(np.hstack([x*z[:,None] for z in h.T]))
    else:
        a=x.T@x+lam*penalty
        u=np.linalg.solve(a,x.T)
        B=u@y
        kernel=(x@u)*(h@h.T)
        s0=(x@B*h).sum(1)
    mask=np.zeros(n,dtype=bool)
    for step in range(32):
        watch()
        if cold:
            mat=T.cat([block,extra,extra[tensor(mask).bool()]])
            targets=T.cat([rhs,tensor(d),tensor(margin[mask])])
            sol=T.linalg.lstsq(mat,targets[:,None],driver='gels').solution
            b=sol.cpu().numpy().reshape(4,k).T
        else:
            weight=1.+mask
            avg=(d+mask*margin)/weight
            alpha=np.linalg.solve(kernel+np.diag(1./weight),avg-s0)
            b=B+u@(h*alpha[:,None])
        contrast=(x@b*h).sum(1)
        new=eligible&(contrast*np.sign(d)<.001)
        if np.array_equal(mask,new):break
        mask=new
    else:raise ValueError('Active set did not converge in budget')
    pred=x@b;v=contrast-d+mask*(contrast-margin)
    grad=x.T@(pred-y+h*v[:,None])+lam*penalty@b
    residual=norm(grad)
    assert residual<=1e-7 and np.isfinite(b).all()
    return B,b,dict(iterations=1+step,residual=residual,active=int(mask.sum()),valid=int(eligible.sum()))
def stats(p,y,where):
    err=p[where]-y[where];use=where&(abs(y)>=.01)
    return dict(n=int(where.sum()),rmse=float(np.mean(err*err)**.5),mae=float(np.mean(abs(err))),
        active=int(use.sum()),correct=int((use&(p*y>0)&(abs(p)>1e-12)).sum()),tie=int((use&(abs(p)<=1e-12)).sum()))
def synthetic(device,watch):
    rng=np.random.default_rng(1013);x=np.c_[np.ones(40),rng.normal(size=(40,6))]
    y=rng.uniform(.03,.09,(40,4));y[0]=[.03,.03,.09,.09]
    a,b,m=solve(x,y,False,'cpu',watch);c,d,r=solve(x,y,True,device,watch)
    assert 0<m['active']==r['active'] and max(norm(a-c),norm(b-d))<1e-7
    return max(norm(a-c),norm(b-d))
def start():
    import torch as T
    T.set_num_threads(1)
    assert s.workers._resources()[0]==s.workers.CORES and os.sched_getaffinity(0)=={14}
    assert fixed.sha(DEV)=='35ef4785b754abc8d99c997fdbff2904873a6a521c4c1ff76c95d6b3fb91b8b1'
    assert fixed.sha(R/'t1012_evidence/LOCAL_READBACK.json')=='a54bddd11417eaba5b8b9717003b2dc1400f211cbc4b3316136cef6b1241fd3a'
    for path in (OLD,C,R/'t1012_evidence'):
        guard();t.check_receipt(path/'LOCAL_READBACK.json')
    for f in ('T1010_DIRECT','T1011_TIMING','T1012_TRANSFER'):
        a=read(D/(f+'_AUTHORIZATION.json'))
        assert fixed.base.service.startticks(a['service_pid'])!=a['service_ticks']
    deps=[Path(__file__).resolve(),D/'T1013_JOINT_PROTOCOL.md',D/'T1013_JOINT_SOURCES.md',D/'T1011_TIMING_PROTOCOL.md',
        D/'T1007_SPLIT_SPEC.md',DEV,OLD/'estimate/RESULT.json',C/'estimate/RESULT.json',R/'t1012_evidence/CHECK.json',
        R/'t1012_evidence/LOCAL_READBACK.json',E/'t1011_readback.py',E/'t969_analysis.py',E/'t988_workers.py',
        *[p/'cold'/f'slot{j}/RESULT.json' for p in [OLD,C] for j in range(16)]]
    pins={base.pin(f):fixed.sha(f) for f in deps}
    write(AUTH,dict(inputs=pins,service_pid=os.getpid(),service_ticks=fixed.base.service.startticks(os.getpid()),
        seconds=900,bytes_max=12*2**20,actor_updates=0,physics=0,folds=6,full=1,max_active_iterations=32,
        torch=str(T.__version__),numpy=np.__version__,cpus=s.workers.topology()))
    OUT.mkdir()
    gpu=IdleGPU();device='cuda' if gpu.meta['enabled'] else 'cpu'
    synthetic_error=synthetic(device,gpu.check)
    rows=read(DEV);assert [(r['batch'],r['index']) for r in rows]==[divmod(i,192) for i in range(576)]
    tables={(r['dataset'],r['index']):r for j in range(16) for r in read(OLD/'cold'/f'slot{j}/RESULT.json')['rows']}
    ref=[tables[k,i] for k in ('t997_rate','t1001_timing_rep','t1003_risk_readout') for i in range(192)]
    x,xc=[np.asarray([r[name] for r in rec]) for name,rec in [('x',rows),('feature',ref)]]
    y,yc=[np.asarray([r['gaps'] for r in v]).reshape(-1,4) for v in [rows,ref]]
    assert norm(x-xc)<1e-7 and norm(y-yc)<1e-12
    truth=decode(y);assert norm(truth-decode(yc,True))<1e-12
    baseline=np.empty(576);joint=np.empty(576);logs=[]
    for f in range(7):
        gpu.check()
        test=np.arange(576)//4%6==f;train=~test
        X,m=design(x,train,False);Z,mc=design(xc,train,True)
        b,p,u=solve(X[train],y[train],False,'cpu',gpu.check)
        c,q,v=solve(Z[train],yc[train],True,device,gpu.check)
        err=max(norm(b-c),norm(p-q),norm(X@b-Z@c),norm(X@p-Z@q))
        assert err<1.e-7 and u['active']==v['active']
        for dst,l,r in [(baseline,b,c),(joint,p,q)]:
            main=decode(X@l);cold=decode(Z@r,True)
            sign=lambda t:np.sign(np.where(abs(t)<=1e-12,0,t))
            assert np.array_equal(sign(main),sign(cold)) and norm(main-cold)<1e-7
            dst[test]=main[test]
        logs.append(dict(held=f if f<6 else None,train=int(train.sum()),primary=u,cold=v,error=err))
        print('Checked',f,u,err,flush=True)
    old=read(OLD/'estimate/RESULT.json')['weights']['split']
    assert norm(b-old['coef'])<1e-7
    w=dict(**m,coef=p.tolist(),fallback=y.mean(0).tolist())
    write(OUT/'WEIGHTS.json',w);assert read(OUT/'WEIGHTS.json')==w
    sel=y.reshape(-1,2,2).argmin(2)
    change=sel[:,0]!=sel[:,1]
    summary={k:{j:stats(z,truth,mask) for j,z in [('split',baseline),('joint',joint)]} for k,mask in
      [('all',np.ones(576,dtype=bool)),('switch',change),('same',~change)]}
    old_c=read(C/'estimate/RESULT.json')
    cases=sorted([r for j in range(16) for r in read(C/'cold'/f'slot{j}/RESULT.json')['rows']],key=lambda r:r['index'])
    xev=np.asarray([r['feature'] for r in cases]);assert xev.shape==(192,21)
    normed=((xev-m['mean'])/m['scale']).clip(-4,4)
    i,j=np.triu_indices(21);M=np.c_[np.ones(192),normed,normed[:,i]*normed[:,j]]
    assert norm(decode(M@b)-old_c['prediction']['split'])<1e-7
    yy=np.array(old_c['truth']);prev=np.array(old_c['prediction']['split']);after=decode(M@p)
    assert norm(after-decode(M@q,True))<1e-7
    use=abs(yy)>=.01
    assert [int(j) for j in np.flatnonzero(use&(prev*yy<0))]==[6,14,30,70,78,90,150]
    low=[j for j,r in enumerate(cases) if r['safe']==[True,False]]
    diag=dict(metrics=stats(after,yy,np.ones(192,dtype=bool)),prediction=after.tolist(),low=low,
        low_missed=[j for j in low if after[j]>=-1e-12],corrected=np.flatnonzero(use&(prev*yy<0)&(after*yy>0)).tolist(),
        lost=np.flatnonzero(use&(prev*yy>0)&(after*yy<=0)).tolist())
    if device=='cuda':gpu.meta.update(peak_bytes=T.cuda.max_memory_allocated())
    assert all(fixed.sha(ROOT/k)==v for k,v in pins.items())
    write(OUT/'AUDIT.json',dict(state='AUDIT_PASS',weights=fixed.sha(OUT/'WEIGHTS.json'),actor_updates=0,physics=0,
        checks=logs,synthetic_error=synthetic_error,dev=summary,truth=truth.tolist(),split=baseline.tolist(),joint=joint.tolist(),
        descriptive_C=diag,gpu=gpu.meta,maximum=max(v['error'] for v in logs)))
    files=[AUTH,OUT/'WEIGHTS.json',OUT/'AUDIT.json',*deps[:5]]
    assert sum(f.stat().st_size for f in files)<12*2**20
    t.receipt(files,OUT/'LOCAL_READBACK.json')
    print('PASS',summary,{k:v for k,v in diag.items() if k!='prediction'},gpu.meta,fixed.sha(OUT/'WEIGHTS.json'))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not OUT.exists() and not AUTH.exists()
        try:start()
        except BaseException:
            if OUT.exists():write(OUT/'FAILURE.json',dict(trace=traceback.format_exc()))
            raise
