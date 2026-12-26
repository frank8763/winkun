"""T1019. Three development-only contrasts and one matched neural baseline."""
import os,fcntl,traceback,math,shutil
from pathlib import Path
import numpy as np
import t1010_direct as direct
import t1019_geometry as geo
import t1016_response as prior
from t1016_response import design,decode,layout,response,stats,norm,DEV,OLD,ROOT,SCRIPTS
from t1014_readback import E,R,D,t,s,fixed,read,write,base,IdleGPU,guard
OUT=R/'t1019_alignment'
AUTH=D/'T1019_ALIGNMENT_AUTHORIZATION.json'
s.pilot.OUT,s.pilot.AUTH=OUT,AUTH
BATCH=['t997_rate','t1001_timing_rep','t1003_risk_readout']
def check():
    guard()
    assert shutil.disk_usage(R).free>40*2**30
def solve(a,y,contrast,cold,device):
    n,k=a.shape;reg=np.eye(k);reg[0,0]=0;lam=.001*n
    if cold:
        import torch as T
        x=np.r_[a,math.sqrt(lam)*reg[1:]];z=np.r_[y,np.zeros((k-1,4))]
        if contrast:
            diff=lambda v:np.r_[v[3::4]-v[0::4],v[2::4]-v[1::4]]
            x=np.r_[x,diff(a)];z=np.r_[z,diff(y)]
        b=T.linalg.lstsq(T.tensor(x,device=device),T.tensor(z,device=device),driver='gels').solution.cpu().numpy()
        grad=x.T@(x@b-z)
    else:
        h=np.array([[-1.,-1,1,1],[-1.,1,-1,1]])/2
        L=np.eye(4)+(2*h.T@h if contrast else 0)
        op=lambda v:(L@v.reshape(-1,4,v.shape[1])).reshape(v.shape)
        b=np.linalg.solve(a.T@op(a)+lam*reg,a.T@op(y))
        grad=a.T@op(a@b-y)+lam*reg@b
    assert norm(grad)<1e-7
    return b,norm(grad)
def start():
    import torch as T
    T.set_num_threads(1);T.use_deterministic_algorithms(True)
    assert s.workers._resources()[0]==s.workers.CORES and os.sched_getaffinity(0)=={14}
    assert fixed.sha(DEV)=='35ef4785b754abc8d99c997fdbff2904873a6a521c4c1ff76c95d6b3fb91b8b1'
    assert fixed.sha(R/'t1018_evidence/LOCAL_READBACK.json')=='2bddc21778519e50de88b04b9dbeb723df900d760e7d3ff564a19f6187c97487'
    for name in ('T1016_RESPONSE','T1017_TIMING','T1018_TRANSFER'):
        r=read(D/(name+'_AUTHORIZATION.json'))
        assert fixed.base.service.startticks(r['service_pid'])!=r['service_ticks']
    for p in [R/'t1018_evidence',OLD,R/'t1016_response']:
        check();t.check_receipt(p/'LOCAL_READBACK.json')
    deps=[Path(__file__).resolve(),E/'t1019_geometry.py',D/'T1019_ALIGNMENT_PROTOCOL.md',D/'T1019_ALIGNMENT_SOURCES.md',
          E/'t1007_features.py',E/'t1005_beams.py',E/'t1010_direct.py',E/'t1016_response.py',E/'t1014_readback.py',
          DEV,DEV.parent/'scan_features.py',OLD/'estimate/RESULT.json',R/'t1016_response/AUDIT.json',*SCRIPTS,
          R/'t1018_evidence/LOCAL_READBACK.json',D/'T1016_RESPONSE_PROTOCOL.md',D/'T1011_TIMING_PROTOCOL.md',
          E/'t988_workers.py',E/'t969_analysis.py',ROOT/'stage/runtime/mk-mini/training/e2e_phase10_lidar_v1/phase10_scene_e2e_env.py',
          *[OLD/'cold'/f'slot{j}/RESULT.json' for j in range(16)]]
    data=[]
    for name,src in zip(BATCH,SCRIPTS):
        f=R/name/'score/RESULT.json';deps.append(f);rows=read(f)['rows'];cards=read(src)['cards']
        for i,r in enumerate(rows[:192]):
            if i%16==0:check()
            key=f'L{i:02d}';assert r['key']==key and r['arm']=='center'
            root=ROOT/r['source'];trace=root/'trace.npz';done=root/'DONE.json'
            assert trace.resolve().is_relative_to(R/name) and fixed.sha(trace)==read(done)['hashes']['trace.npz']
            deps.extend([trace,done])
            act=[rows[192+2*i+m]['action'] for m in range(2)]
            data.append((trace,act,cards[key]))
    pins={base.pin(f):fixed.sha(f) for f in deps}
    write(AUTH,dict(inputs=pins,service_pid=os.getpid(),service_ticks=fixed.base.service.startticks(os.getpid()),
        seconds=1200,bytes_max=12*2**20,actor_updates=0,physics=0,folds=6,full=1,geometry_inputs=576,
        seeds=direct.SEEDS,adam_member_steps=33600,ridge_per_path=21,synthetic_per_path=2,
        torch=str(T.__version__),numpy=np.__version__,cpus=s.workers.topology()))
    OUT.mkdir()
    gpu=IdleGPU();device='cuda' if gpu.meta['enabled'] else 'cpu'
    rng=np.random.default_rng(1019);a=np.c_[np.ones(40),rng.normal(size=(40,12))];v=rng.random((40,4))
    for alt in (False,True):
        assert norm(solve(a,v,alt,False,device)[0]-solve(a,v,alt,True,device)[0])<1e-7
    layout()
    rows=read(DEV);assert [(r['batch'],r['index']) for r in rows]==[divmod(i,192) for i in range(576)]
    tab={(r['dataset'],r['index']):r for j in range(16) for r in read(OLD/'cold'/f'slot{j}/RESULT.json')['rows']}
    ref=[tab[k,i] for k in BATCH for i in range(192)]
    y,yc=[np.asarray([r['gaps'] for r in z]).reshape(-1,4) for z in (rows,ref)]
    assert norm(y-yc)<1e-12
    truth=decode(y);assert norm(truth-decode(yc,True))<1e-12
    x=np.array([r['x'] for r in rows]);xc=np.array([r['feature'] for r in ref])
    assert norm(x-xc)<1e-7
    adjusted=[];cold=[];geom=[]
    for i,(f,act,c) in enumerate(data):
        if i%8==0:gpu.check()
        with np.load(f,allow_pickle=False) as z:
            p=z['states'][:6].astype(float);pose=z['poses'][:6]
        scan=np.c_[1.-p[:,:48],p[:,48:57],p[:,117:119]]
        assert norm(np.array(geo.feat.observation(p,np.array(act),False))-x[i])<1e-7
        u=geo.align(scan,act,x[i],False);v=geo.align(scan,act,xc[i],True)
        assert u is not None and v is not None and norm(np.subtract(u,v))<1e-7,(i,u,v)
        adjusted.append(u);cold.append(v);geom.append(geo.metrics(scan,x[i],u,pose,c,False))
    new=np.array(adjusted);nc=np.array(cold)
    print('GEOMETRY',geo.summary(geom),flush=True)
    oof={k:np.zeros_like(y) for k in ('split','main_only','aligned')};pred=np.zeros(len(x));logs=[]
    for fold in range(7):
        test=np.arange(576)//4%6==fold;train=~test
        log={}
        for k in oof:
            gpu.check();use=k=='aligned'
            X,m=design(new if use else x,train,False);Z,_=design(nc if use else xc,train,True)
            b,g=solve(X[train],y[train],k=='main_only',False,device)
            h,j=solve(Z[train],yc[train],k=='main_only',True,device)
            dev=max(norm(b-h),norm(X@b-Z@h),norm(decode(X@b)-decode(Z@h,True)))
            assert dev<1e-7,(fold,k,dev)
            assert np.array_equal(np.sign(decode(X@b)),np.sign(decode(Z@h,True)))
            if fold==6 and k=='split':assert norm(b-read(OLD/'estimate/RESULT.json')['weights']['split']['coef'])<1e-7
            log[k]=[g,j,dev];oof[k][test]=X[test]@b
        w,pp,log['direct']=direct.fit(new[train],truth[train],new,gpu)
        assert norm(direct.pred(w,nc,True)-pp)<1e-7
        pred[test]=pp[test];logs.append(log)
        print('CHECKED FOLD',fold,log,flush=True)
    assert norm(oof['split']-read(R/'t1016_response/AUDIT.json')['gaps']['split'])<1e-7
    out=dict(**m,coef=b.tolist(),fallback=y.mean(0).tolist())
    for name,obj in [('WEIGHTS',out),('MATCHED',w)]:
        file=OUT/(name+'.json');write(file,obj);assert read(file)==obj
    results={k:decode(v) for k,v in oof.items()};results['matched']=pred
    scores={k:stats(v,truth,np.ones(len(y),bool)) for k,v in results.items()}
    resp={k:response(v,y) for k,v in oof.items()}
    if device=='cuda':gpu.meta.update(peak_bytes=T.cuda.max_memory_allocated())
    check();assert all(fixed.sha(ROOT/k)==h for k,h in pins.items())
    write(OUT/'AUDIT.json',dict(state='AUDIT_PASS',weights=fixed.sha(OUT/'WEIGHTS.json'),matched=fixed.sha(OUT/'MATCHED.json'),
        actor_updates=0,physics=0,checks=logs,geometry=geo.summary(geom),geometry_rows=geom,feature_error=norm(new-nc),
        dev=scores,truth=truth.tolist(),pred={k:v.tolist() for k,v in results.items()},gaps={k:v.tolist() for k,v in oof.items()},
        oof_response=resp,gpu=gpu.meta))
    files=[AUTH,*OUT.glob('*.json'),*deps[:4]]
    assert sum(f.stat().st_size for f in files)<12*2**20
    t.receipt(files,OUT/'LOCAL_READBACK.json');t.check_receipt(OUT/'LOCAL_READBACK.json')
    print('PASS',scores,resp,gpu.meta,fixed.sha(OUT/'WEIGHTS.json'))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not OUT.exists() and not AUTH.exists()
        try:start()
        except BaseException:
            if OUT.exists():write(OUT/'FAILURE.json',dict(trace=traceback.format_exc()))
            raise
