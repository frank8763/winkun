"""T1023 grouped nested cross-fitting, without any evaluation-panel outcomes."""
import os,fcntl,traceback,shutil,math
from pathlib import Path
import numpy as np
from t1019_alignment import s,t,E,R,D,ROOT,OLD,DEV,read,write,base,fixed,guard,norm,design,decode,solve,IdleGPU,SCRIPTS,prior,BATCH
from t1023_law import law,synthetic
OUT=R/'t1023_joint';AUTH=D/'T1023_JOINT_AUTHORIZATION.json'
s.pilot.OUT,s.pilot.AUTH=OUT,AUTH
def compact(a):return {k:v.tolist() for k,v in a.items()}
def go():
    import torch as T
    T.set_num_threads(1)
    assert os.sched_getaffinity(0)=={14} and s.workers._resources()[0]==s.workers.CORES
    assert shutil.disk_usage(R).free>=40*2**30
    for name in ['T1019_ALIGNMENT_AUTHORIZATION','T1020_TIMING_AUTHORIZATION','T1021_TRANSFER_AUTHORIZATION','T1022_CHORD_AUTHORIZATION','PAPER_CF_RECOUNT_INPUTS']:
        v=read(D/(name+'.json'))
        assert fixed.base.service.startticks(v['service_pid'])!=v['service_ticks']
    assert fixed.sha(R/'stage_decision_20261216/LOCAL_READBACK.json')=='be5e7df062fa1d4000a46078af2ceee33458747a1a9d079f59f260f0c02d2764'
    assert fixed.sha(DEV)=='35ef4785b754abc8d99c997fdbff2904873a6a521c4c1ff76c95d6b3fb91b8b1'
    assert fixed.sha(OLD/'estimate/RESULT.json')=='1bc360b4df6a1c9f0145bb43a7879a8bce320a54db0e6f66e702d47f0a1c21ad'
    assert fixed.sha(R/'t1019_alignment/LOCAL_READBACK.json')=='dec91f78f3a57050708ee5591f3d535eb2cd2bff3db2c208e31d9230ae0312d0'
    for folder in [OLD,R/'t1019_alignment',R/'t1010_direct']:
        guard();t.check_receipt(folder/'LOCAL_READBACK.json')
    deps=[Path(__file__).resolve(),E/'t1023_law.py',D/'T1023_JOINT_PROTOCOL.md',D/'T1023_JOINT_SOURCES.md',
        E/'t1019_alignment.py',E/'t1016_response.py',E/'t1014_readback.py',E/'t969_analysis.py',E/'t988_workers.py',
        OLD/'estimate/RESULT.json',R/'t1019_alignment/AUDIT.json',R/'t1010_direct/WEIGHTS.json',DEV,*SCRIPTS,
        *[OLD/f'cold/slot{i}/RESULT.json' for i in range(16)]]
    pins={base.pin(p):fixed.sha(p) for p in deps}
    write(AUTH,dict(inputs=pins,service_pid=os.getpid(),service_ticks=fixed.base.service.startticks(os.getpid()),
        seconds=1200,bytes_max=12*2**20,folds=6,inner=5,solves_per_path=36,synthetic=2,full=0,actor_updates=0,physics=0,
        optimizer_steps=0,cpus=[14],torch=str(T.__version__),numpy=np.__version__))
    OUT.mkdir()
    gpu=IdleGPU();device='cuda' if gpu.meta['enabled'] else 'cpu'
    syn=synthetic(device,gpu.check);assert syn<1e-7
    prior.layout()
    rows=read(DEV);assert [(r['batch'],r['index']) for r in rows]==[divmod(i,192) for i in range(576)]
    tab={(r['dataset'],r['index']):r for j in range(16) for r in read(OLD/f'cold/slot{j}/RESULT.json')['rows']}
    ref=[tab[k,i] for k in BATCH for i in range(192)]
    y,yc=[np.asarray([r['gaps'] for r in z]).reshape(-1,4) for z in (rows,ref)]
    x=np.array([r['x'] for r in rows]);xc=np.array([r['feature'] for r in ref])
    assert norm(y-yc)<1e-12 and norm(x-xc)<1e-7
    truth=decode(y);assert norm(truth-decode(yc,True))<1e-12
    logs=[];folds=np.arange(576)//4%6;O=np.zeros_like(y);C=np.zeros_like(y)
    output={};err=0.
    def fit(train,keep):
        gpu.check()
        assert not (train&keep).any() and len(np.unique(folds[keep]))==1
        X,_=design(x,train,False);Z,_=design(xc,train,True)
        b,g=solve(X[train],y[train],False,False,device);c,h=solve(Z[train],yc[train],False,True,device)
        left=X[keep]@b;right=Z[keep]@c
        e=max(norm(b-c),norm(left-right),g,h)
        assert e<1e-7
        logs.append(dict(fit=int(train.sum()),test=int(keep.sum()),maxerr=e,excluded=sorted(set(folds[~train].tolist())),validation=int(folds[keep][0])))
        return left,right
    for f in range(6):
        test=folds==f;train=~test
        O[test],C[test]=fit(train,test)
        L=np.full_like(y,np.nan);M=L.copy()
        for j in range(6):
            if j==f:continue
            inner=folds==j;assert not (inner&test).any()
            L[inner],M[inner]=fit(~(inner|test),inner)
        assert np.isfinite(L[train]).all() and np.isnan(M[test]).all()
        u=law(O[test],y[train]-L[train]);v=law(C[test],yc[train]-M[train],True,device,gpu.check)
        for k in u:
            err=max(err,norm(u[k]-v[k]));assert err<1e-7,(f,k,err)
            output.setdefault(k,np.zeros(len(y)))[test]=u[k]
        print('fold',f,'checked',err,flush=True)
    assert len(logs)==36 and norm(O-read(R/'t1019_alignment/AUDIT.json')['gaps']['split'])<1e-7
    active=(abs(truth)>=.01)&np.array([r['prefix']>=.05 for r in ref])
    target=(truth[active]>0).astype(float)
    def score(p):
        d=p-truth;correct=(abs(p)>1e-12)&(truth*p>0)
        return dict(rmse=float(np.mean(d*d)**.5),mae=float(np.mean(abs(d))),correct=int((correct&active).sum()),n=int(active.sum()))
    def brier(k):return float(np.mean((output[k][active]-target)**2))
    cover=(truth>=output['lo'])&(truth<=output['hi'])
    summary=dict(split=score(decode(O)),joint=score(output['mean']),brier=brier('p'),independent=brier('ind'),
        covered=int(cover.sum()),n=576,width=float(np.mean(output['hi']-output['lo'])),
        joint_var=float(output['var'].mean()),independent_var=float(output['indvar'].mean()))
    if device=='cuda':gpu.meta.update(peak_bytes=T.cuda.max_memory_allocated())
    guard();assert all(fixed.sha(ROOT/k)==h for k,h in pins.items())
    w=dict(residual=(y-O).tolist(),folds=folds.tolist(),base_sha=fixed.sha(OLD/'estimate/RESULT.json'))
    write(OUT/'JOINT.json',w);assert read(OUT/'JOINT.json')==w
    write(OUT/'AUDIT.json',dict(state='AUDIT_PASS',weights=fixed.sha(OUT/'JOINT.json'),folds=logs,summary=summary,truth=truth.tolist(),
        active=active.tolist(),baseline=decode(O).tolist(),prediction=compact(output),synthetic_error=syn,law_error=err,gpu=gpu.meta,
        actor_updates=0,physics=0,solves_per_path=36))
    files=[AUTH,OUT/'AUDIT.json',OUT/'JOINT.json',*deps[:4]]
    assert sum(f.stat().st_size for f in files)<12*2**20
    t.receipt(files,OUT/'LOCAL_READBACK.json')
    print('PASS',summary,gpu.meta,fixed.sha(OUT/'LOCAL_READBACK.json'))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not OUT.exists() and not AUTH.exists()
        try:go()
        except BaseException:
            if OUT.exists():write(OUT/'FAILURE.json',dict(error=traceback.format_exc()))
            raise
