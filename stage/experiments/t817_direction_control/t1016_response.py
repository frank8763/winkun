"""Single-person speed contrasts on the four per-action clearance labels."""
import os,fcntl,traceback,math,sys,hashlib,json
from pathlib import Path
import numpy as np
from t1014_readback import E,R,D,t,s,fixed,read,write,base,IdleGPU,guard
ROOT=fixed.ROOT
OUT=R/'t1016_response'
AUTH=D/'T1016_RESPONSE_AUTHORIZATION.json'
W=E/'paper_20261216/supplement'
OLD=R/'t1007_split'
C=R/'t1015_transfer'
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
SCRIPTS=[D/(name+'_AUTHORIZATION.json') for name in ['T997_RATE','T1001_TIMING_REP','T1003_RISK_READOUT']]
def layout():
    for file in SCRIPTS:
        cards=read(file)['cards']
        for f in range(48):
            g=[cards[f'L{i:02d}'] for i in range(f*4,f*4+4)]
            assert [c['layout'] for c in g]==['SS','SF','FS','FF']
            for i,j,k in [(0,2,0),(1,3,0),(0,1,1),(2,3,1)]:
                a,b=g[i],g[j]
                assert all(a[el]==b[el] for el in ('pose','org','radii','goal'))
                assert a['paths'][1-k]==b['paths'][1-k] and a['paths'][2]==b['paths'][2]
                x,y=a['paths'][k],b['paths'][k]
                assert abs(x[1][-1])<abs(y[1][-1]) and abs(x[1][-1]+x[0][-1]-y[1][-1]-y[0][-1])<1.e-12
def solve(x,y,cold,device,watch):
    n,k=x.shape
    assert n%4==0 and y.shape==(n,4)
    reg=np.eye(k);reg[0,0]=0.
    lam=.001*n
    watch()
    if cold:
        import torch as T
        a=[i for i in range(n) for bit in (1,2) if not (i&bit)]
        b=[i|bit for i in range(n) for bit in (1,2) if not (i&bit)]
        op=lambda data:data[b]-data[a]
        design=np.r_[x,math.sqrt(lam)*reg[1:]];target=np.r_[y,np.zeros((k-1,4))]
        def fit(dx,dy):
            watch()
            return T.linalg.lstsq(T.tensor(dx,device=device),T.tensor(dy,device=device),driver='gels').solution.cpu().numpy()
        old=fit(design,target)
        aug=np.r_[design,op(x)];rhs=np.r_[target,op(y)]
        new=fit(aug,rhs)
        grad=aug.T@(aug@new-rhs);g0=design.T@(design@old-target)
    else:
        L=np.asarray([[2,-1,-1,0],[-1,2,0,-1],[-1,0,2,-1],[0,-1,-1,2.]])
        mat=x.T@x+lam*reg
        old=np.linalg.solve(mat,x.T@y)
        lap=lambda v:(L@v.reshape(-1,4,v.shape[1])).reshape(v.shape)
        new=np.linalg.solve(mat+x.T@lap(x),x.T@(y+lap(y)))
        r=x@new-y
        grad=x.T@(r+lap(r))+lam*reg@new;g0=x.T@(x@old-y)+lam*reg@old
    residual=max(norm(grad),norm(g0));assert residual<1.e-7
    return old,new,dict(rows=n,edges=n,residual=residual)
def response(g,y):
    out={}
    for label,bit in [('front',2),('rear',1)]:
        i=np.array([j for j in range(len(g)) if not j&bit]);j=i+bit
        a=(g[j]-g[i])-(y[j]-y[i])
        c=a[:,int(label=='rear')::2]
        d=decode(g)-decode(y)
        out[label]=dict(edges=len(i),varied_mae_mm=float(abs(c).mean()*1000),by_action_mm=(1000*abs(c).mean(0)).tolist(),
            all_mae_mm=float(abs(a).mean()*1000),delta_mae=float(abs(d[j]-d[i]).mean()))
    return out
def stats(p,y,where):
    err=p[where]-y[where];use=where&(abs(y)>=.01)
    return dict(n=int(where.sum()),rmse=float(np.mean(err*err)**.5),mae=float(np.mean(abs(err))),
        active=int(use.sum()),correct=int((use&(p*y>0)&(abs(p)>1e-12)).sum()),tie=int((use&(abs(p)<=1e-12)).sum()))
def synthetic(device,watch):
    rng=np.random.default_rng(1013);x=np.c_[np.ones(40),rng.normal(size=(40,6))]
    y=rng.uniform(.03,.09,(40,4));y[0]=[.03,.03,.09,.09]
    a,b,m=solve(x,y,False,'cpu',watch);c,d,r=solve(x,y,True,device,watch)
    assert m['edges']==r['edges']==40 and max(norm(a-c),norm(b-d))<1e-7
    return max(norm(a-c),norm(b-d))
def start():
    import torch as T
    T.set_num_threads(1)
    assert s.workers._resources()[0]==s.workers.CORES and os.sched_getaffinity(0)=={14}
    assert fixed.sha(DEV)=='35ef4785b754abc8d99c997fdbff2904873a6a521c4c1ff76c95d6b3fb91b8b1'
    assert fixed.sha(R/'t1015_evidence/LOCAL_READBACK.json')=='fa71090a6053e0ae66bd435985ff9d9eff80d0faf9f3e9c634b948bbd26d6642'
    for path in (OLD,C,R/'t1015_evidence'):
        guard();t.check_receipt(path/'LOCAL_READBACK.json')
    for f in ('T1010_DIRECT','T1011_TIMING','T1012_TRANSFER','T1013_JOINT','T1014_TIMING','T1015_TRANSFER'):
        a=read(D/(f+'_AUTHORIZATION.json'))
        assert fixed.base.service.startticks(a['service_pid'])!=a['service_ticks']
    deps=[Path(__file__).resolve(),D/'T1016_RESPONSE_PROTOCOL.md',D/'T1016_RESPONSE_SOURCES.md',D/'T1011_TIMING_PROTOCOL.md',
        D/'T1007_SPLIT_SPEC.md',DEV,OLD/'estimate/RESULT.json',C/'estimate/RESULT.json',R/'t1015_evidence/CHECK.json',
        R/'t1015_evidence/LOCAL_READBACK.json',E/'t1014_readback.py',*SCRIPTS,E/'t969_analysis.py',E/'t988_workers.py',
        *[p/'cold'/f'slot{j}/RESULT.json' for p in [OLD,C] for j in range(16)]]
    pins={base.pin(f):fixed.sha(f) for f in deps}
    write(AUTH,dict(inputs=pins,service_pid=os.getpid(),service_ticks=fixed.base.service.startticks(os.getpid()),
        seconds=900,bytes_max=12*2**20,actor_updates=0,physics=0,folds=6,full=1,edge_count=576,
        torch=str(T.__version__),numpy=np.__version__,cpus=s.workers.topology()))
    OUT.mkdir()
    gpu=IdleGPU();device='cuda' if gpu.meta['enabled'] else 'cpu'
    synthetic_error=synthetic(device,gpu.check)
    layout()
    rows=read(DEV);assert [(r['batch'],r['index']) for r in rows]==[divmod(i,192) for i in range(576)]
    tables={(r['dataset'],r['index']):r for j in range(16) for r in read(OLD/'cold'/f'slot{j}/RESULT.json')['rows']}
    ref=[tables[k,i] for k in ('t997_rate','t1001_timing_rep','t1003_risk_readout') for i in range(192)]
    x,xc=[np.asarray([r[name] for r in rec]) for name,rec in [('x',rows),('feature',ref)]]
    y,yc=[np.asarray([r['gaps'] for r in v]).reshape(-1,4) for v in [rows,ref]]
    assert norm(x-xc)<1e-7 and norm(y-yc)<1e-12
    truth=decode(y);assert norm(truth-decode(yc,True))<1e-12
    baseline=np.empty(576);joint=np.empty(576);logs=[];G=np.zeros_like(y);J=np.zeros_like(y)
    for f in range(7):
        gpu.check()
        test=np.arange(576)//4%6==f;train=~test
        X,m=design(x,train,False);Z,mc=design(xc,train,True)
        b,p,u=solve(X[train],y[train],False,'cpu',gpu.check)
        c,q,v=solve(Z[train],yc[train],True,device,gpu.check)
        err=max(norm(b-c),norm(p-q),norm(X@b-Z@c),norm(X@p-Z@q))
        assert err<1.e-7 and u['edges']==v['edges']
        G[test]=X[test]@b;J[test]=X[test]@p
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
    assert norm(decode(G)-baseline)<1.e-12 and norm(decode(J)-joint)<1.e-12
    resp={k:response(g,y) for k,g in [('split',G),('response',J)]}
    summary={k:{'split':d['split'],'response':d['joint']} for k,d in summary.items()}
    if device=='cuda':gpu.meta.update(peak_bytes=T.cuda.max_memory_allocated())
    assert all(fixed.sha(ROOT/k)==v for k,v in pins.items())
    write(OUT/'AUDIT.json',dict(state='AUDIT_PASS',weights=fixed.sha(OUT/'WEIGHTS.json'),actor_updates=0,physics=0,
        checks=logs,synthetic_error=synthetic_error,dev=summary,truth=truth.tolist(),split=baseline.tolist(),response=joint.tolist(),gaps={'split':G.tolist(),'response':J.tolist()},
        oof_response=resp,gpu=gpu.meta,maximum=max(v['error'] for v in logs)))
    files=[AUTH,OUT/'WEIGHTS.json',OUT/'AUDIT.json',*deps[:5]]
    assert sum(f.stat().st_size for f in files)<12*2**20
    t.receipt(files,OUT/'LOCAL_READBACK.json')
    print('PASS',summary,resp,gpu.meta,fixed.sha(OUT/'WEIGHTS.json'))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not OUT.exists() and not AUTH.exists()
        try:start()
        except BaseException:
            if OUT.exists():write(OUT/'FAILURE.json',dict(trace=traceback.format_exc()))
            raise

