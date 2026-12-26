"""One-step-early, observational readout. Imported only in standalone, non-simulation processes."""
from pathlib import Path
import os,sys,fcntl,io,traceback,shutil,time,subprocess
import numpy as np
import t1007_features as feat
from t1006_readback import IdleGPU
import t992_trial as s
from t992_trial import fixed,base,guard,read,write,workers,t
from t990_confirm import _unpack
ROOT=fixed.ROOT;R=fixed.RUNS;D=base.DOC;HERE=Path(__file__).resolve();E=HERE.parent
OUT=R/'t1026_early';AUTH=D/'T1026_EARLY_AUTHORIZATION.json'
s.pilot.OUT=OUT;s.pilot.AUTH=AUTH
PANEL=[R/f't{i}_timing' for i in (1011,1014,1017,1020,1024)]
SEALS=['bc89b43ec67b38d960e828f652a61d588a9bcd153262266821762796555ce58f','8a04da63203ca669a0dd4e38ed20717fe430d96b0764e4a6fc58aa1b3281c944','d3dded5ef0bc989bf3ead006e264e314bf59be06dcae3b975962815af36f3867','edb577294e5216f5f65b7d3c170c46510372e12a2b2a9bc37ca7a94339551891','5756a144267b4e7e92fecd8b9734f3908133582c425429c9ae5878a081fc8c60']
def feature(x,cold):
    assert x.shape==(5,120)
    v=feat.observation(x.astype(float)[[0,1,2,3,3,4]],np.array([[-1.,0.],[1.,0.]]),cold)
    if v is None:return None
    for k in [3,8]:v[k]*=2;v[k+1]/=2
    return v[:18]
def unit(work,d,role,slot):
    cold=role=='cold';out=[]
    for i,p in enumerate(PANEL):
        rows=read(p/'score/RESULT.json')['rows']
        assert len(rows)==576
        for j in range(slot,192,16):
            guard();key=f'L{j:02d}'
            cur=[rows[j],*rows[192+2*j:194+2*j]]
            y=[];safe=[];rear=[]
            for n,(r,arm) in enumerate(zip(cur,('center','drive_a','drive_b'))):
                assert (r['key'],r['arm'])==(key,arm)
                ep=ROOT/r['source'];assert ep.resolve().is_relative_to(p)
                done=read(ep/'DONE.json')
                if not n:
                    assert fixed.sha(ep/'trace.npz')==done['hashes']['trace.npz']
                    with np.load(ep/'trace.npz',allow_pickle=False) as z:x=feature(z['states'][:5],cold)
                if cold:
                    g=np.load(io.BytesIO(_unpack(ep,done,'geometry.npy',240)),allow_pickle=False)
                    a=[float(min(col)) for col in g[:,20:23].T]
                    if done['contacts']:
                        idx=s.p.NAMES.index(done['contacts'][0]);a[idx]=0.
                        assert r['contact']==idx
                    else:assert r['contact'] is None
                    assert a==r['gap'] and done['outcome']==r['outcome']
                else:a=r['gap']
                assert a[2]>.15 and (min(a)>=.05 and r['outcome']=='arrival')==r['clear']
                safe.append(r['clear']);y.extend(a[:2]);rear.append(r['contact']==1)
            out.append(dict(id=i*192+j,x=x,y=y,safe=safe,rear=rear))
    return out
def basis(x,m,sd,cold):
    a=(x-m)/sd
    if cold:return np.column_stack([np.ones(len(a)),a,*[a[:,i]*a[:,j] for i in range(a.shape[1]) for j in range(i,a.shape[1])]])
    i,j=np.triu_indices(a.shape[1])
    return np.c_[np.ones(len(a)),a,a[:,i]*a[:,j]]
def fit(x,y,cold,gpu):
    m=x.mean(0);sd=x.std(0);sd[sd<1.e-9]=1.
    a=basis(x,m,sd,cold);reg=.001*len(a)
    h=np.eye(a.shape[1]);h[0,0]=0
    if cold:
        gpu.check()
        aa=np.vstack((a,reg**.5*h));bb=np.vstack((y,np.zeros((len(h),y.shape[1]))))
        if gpu.meta['enabled']:
            import torch
            w=torch.linalg.lstsq(torch.tensor(aa,device='cuda'),torch.tensor(bb,device='cuda'),driver='gels').solution.cpu().numpy()
        else:
            q,r=np.linalg.qr(aa);w=np.linalg.solve(r,q.T@bb)
    else:w=np.linalg.solve(a.T@a+reg*h,a.T@y)
    return dict(m=m.tolist(),sd=sd.tolist(),w=w.tolist())
def train(x,y,valid,cold,gpu):
    x=x[valid];y=y[valid];assert len(y)>200
    best=y.reshape(-1,3,2).min(2).max(1)
    return dict(full=fit(x,np.c_[y,best],cold,gpu),blind=fit(np.delete(x,[3,4,8,9],1),y,cold,gpu),
                majority=bool((best<.05).mean()>=.5),n=len(x))
def predict(x,ok,model,cold=False):
    cols=[]
    for mode in ['full','blind']:
        v=model[mode];a=x if mode=='full' else np.delete(x,[3,4,8,9],1)
        z=basis(a,v['m'],v['sd'],cold)@v['w']
        if cold:best=np.array([max(min(q[k:k+2]) for k in (0,2,4)) for q in z])
        else:best=z[:,:6].reshape(-1,3,2).min(2).max(1)
        cols.append(best)
        if mode=='full':cols.append(z[:,6])
    scores=np.column_stack([*cols,np.full(len(x),0. if model['majority'] else .1)])
    scores[~ok,:3]=0.
    assert np.isfinite(scores).all()
    return scores
def summarize(sc,safe,rear):
    pos=~safe.any(1);small=safe[:,1]&~safe[:,0]&~safe[:,2];res={}
    for name,p in zip(('split','direct','no_speed','majority'),(sc<.05).T):
        res[name]=[int(v.sum()) for v in (pos&p,pos&~p,~pos&p,~pos&~p,rear[:,0]&p,rear[:,0],small&p,small)]
    return res
def gather(role):
    return sorted([r for j in range(16) for r in s.end(f'{role}/slot{j}')],key=lambda r:r['id'])
def arrays(rows):
    ok=np.array([r['x'] is not None for r in rows])
    return np.array([r['x'] or [0.]*18 for r in rows]),ok
def analyze():
    a,b=gather('extract'),gather('cold')
    assert [r['id'] for r in a]==list(range(960))
    x,ok=arrays(a);z,good=arrays(b)
    assert np.array_equal(ok,good) and all({k:v for k,v in r.items() if k!='x'}=={k:v for k,v in w.items() if k!='x'} for r,w in zip(a,b,strict=True))
    np.testing.assert_allclose(x,z,atol=1e-7,rtol=1e-8)
    y,safe,rear=[np.array([r[k] for r in a]) for k in ['y','safe','rear']]
    assert np.array_equal(y.reshape(-1,3,2).min(2)>=.05,safe)
    gpu=IdleGPU();diag={};panel=np.arange(960)//192
    for i,name in enumerate('CDEFGH'):
        guard();use=(panel!=i)&(panel<(4 if i<5 else 5))&ok
        test=panel==i if i<5 else ok
        m=train(x,y,use,False,gpu);q=train(z,y,use,True,gpu)
        for kind in ['full','blind']:np.testing.assert_allclose(m[kind]['w'],q[kind]['w'],atol=1e-7,rtol=1e-7)
        p=predict(x[test],ok[test],m);pc=predict(z[test],ok[test],q,True)
        np.testing.assert_allclose(p,pc,atol=1e-7,rtol=1e-7)
        assert np.array_equal(p<.05,pc<.05)
        if i==5:
            write(OUT/'FROZEN.json',m);break
        diag[name]=dict(missing=int((~ok[test]).sum()),train=m['n'],metrics=summarize(p,safe[test],rear[test]),scores=p.tolist())
    gpu.check()
    if gpu.meta['enabled']:
        import torch
        gpu.meta.update(peak_bytes=torch.cuda.max_memory_allocated())
    return dict(state='AUDIT_PASS',panels=diag,weights=fixed.sha(OUT/'FROZEN.json'),gpu=gpu.meta,feature_max=float(abs(x-z).max()),n=m['n'],actor_updates=0,physics=0)
def synthetic():
    x=np.arange(54).reshape(3,18)/100.
    assert np.array_equal(basis(x,0.,1.,True),basis(x,0.,1.,False))
    s0=np.array([[True,False,False],[False,True,False],[False]*3])
    assert summarize(np.array([[.05]*4,[.049]*4,[.04]*4]),s0,~s0)['split']==[1,0,1,1,2,2,1,1]
    return dict(n=960,threshold=.05,passed=True)
def register():
    assert not AUTH.exists() and not OUT.exists() and workers._resources()[0]==workers.CORES
    assert shutil.disk_usage(R).free>41*2**30 and workers.topology()==s.smt.topology()
    assert fixed.sha(R/'t1025_evidence/LOCAL_READBACK.json')=='c0f16d3acefcda42f35cd1f265bd1f3c7b2fe886775d8965d3a7b65867ed85bc'
    paths=[HERE,E/'t1026_chain.sh',D/'T1026_EARLY_PROTOCOL.md',D/'T1026_EARLY_SOURCES.md',R/'t1025_evidence/LOCAL_READBACK.json',
        *[E/(n+'.py') for n in ('t1007_features','t1005_beams','t990_confirm','t988_workers','t992_trial','t1006_readback','t969_analysis','t913_pilot','t934_workers')]]
    for p,h in zip(PANEL,SEALS):
        guard();f=p/'LOCAL_READBACK.json';assert fixed.sha(f)==h
        t.check_receipt(f);paths.extend([f,p/'score/RESULT.json',p/'audit/RESULT.json'])
        assert read(p/'audit/RESULT.json')['state']=='AUDIT_PASS'
        for rec in p.rglob('START.json'):
            t0=read(rec);assert fixed.base.service.startticks(t0['pid'])!=t0['ticks']
    for n in ['T1023_JOINT','T1024_TIMING','T1025_TRANSFER']:
        f=D/(n+'_AUTHORIZATION.json');a=read(f);paths.append(f)
        assert fixed.base.service.startticks(a['service_pid'])!=a['service_ticks']
    pid=int(os.environ['STAGE_SERVICE_PID'])
    d=dict(inputs={base.pin(f):fixed.sha(f) for f in paths},service_pid=pid,service_ticks=fixed.base.service.startticks(pid),synthetic=synthetic(),
           max_bytes=24*2**20,seconds=1800,max_ridge_systems=12,cpus=workers.topology(),actor_updates=0,physics=0)
    s.leases.verify_inputs(d);write(AUTH,d);OUT.mkdir()
def main(role):
    if role=='register':return register()
    d=read(AUTH);s.leases.verify_inputs(d);guard()
    if role=='close':
        a=s.end('audit');assert a['state']=='AUDIT_PASS' and a['weights']==fixed.sha(OUT/'FROZEN.json')
        files=[AUTH,*[ROOT/k for k in d['inputs']],*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())<d['max_bytes']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json');print(a['gpu'],{k:v['metrics'] for k,v in a['panels'].items()});return
    def run():
        if role in ('zero','verify'):return synthetic()
        if role=='audit':return analyze()
        slots=workers.supervise(OUT/role,d,role,HERE)
        return dict(n=sum(map(len,slots)))
    s.l.record(OUT/role,run)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':workers.worker(sys.argv[2],int(sys.argv[3]),unit)
    else:
        with (R/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:main(sys.argv[1])
            except BaseException:
                if OUT.exists():write(OUT/('FAILURE_'+sys.argv[1]+'.json'),dict(error=traceback.format_exc()))
                raise
