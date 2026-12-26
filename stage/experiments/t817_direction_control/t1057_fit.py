"""T1057. Leave-whole-batch-out checks and frozen six-component readout."""
import sys,os,math,time,fcntl,traceback,shutil
from pathlib import Path
import numpy as np
from t1052_audit import R,E,D,ROOT,guard,workers,t,read,write,_sha,_retired,base,confirm,IdleGPU
from t1057_risk import features,fit,predict
DEST=R/'t1057_split'
PIN=D/'T1057_SPLIT_AUTHORIZATION.json'
PROTO=D/'T1058_FACTOR_PROTOCOL.md'
SOURCES=D/'T1058_FACTOR_SOURCES.md'
HERE=Path(__file__).resolve()
BATCH=(1048,1051,1054)
def trace(n,i):
 b,j=divmod(i,16)
 return R/f't{n}_factor/sequence/slot{(j-b)%16}/{b}/trace.npz'

def prepare():
    assert not DEST.exists() and not PIN.exists() and shutil.disk_usage(R).free>41*2**30
    paths=[HERE,PROTO,SOURCES,E/'t1057_risk.py',E/'t1005_beams.py',E/'t1052_audit.py',E/'t1006_readback.py',E/'t969_analysis.py',E/'t988_workers.py',D/'T1056_ORDER_RESULTS.md',D/'T1055_UNCERTAINTY_RESULTS.md',E/'t1058_trial.py']
    for n,dig in zip(BATCH,['33373ebc8f144d1cb32d13b8a6720c726a2cb86ee519ffbbfe1cfc24bad4a74e','e8a67fd12fcbcd9eb2f760f36bf9efe034b9fecd49cab6b061722b852e64c3d9','c6fb404a528de242f59e3559a67bbe71f63cd9f110f0649d1df2d51d004c0e86']):
        q=R/f't{n+1}_response';guard()
        assert _sha(q/'LOCAL_READBACK.json')==dig
        for folder in [q,R/f't{n}_factor']:
            f=folder/'LOCAL_READBACK.json';t.check_receipt(f);paths.append(f)
            for st in folder.rglob('START.json'):
                p=read(st);assert _retired(p['pid'],p['ticks'])
        paths.extend([q/'read/RESULT.json',q/'FORECAST.json'])
        for i in range(64):
            f=trace(n,i);assert _sha(f)==read(f.parent/'DONE.json')['hashes']['trace.npz'];paths.append(f)
    assert workers._resources()[0]==workers.CORES
    write(PIN,dict(inputs={base.pin(p):_sha(p) for p in paths},start=time.time_ns(),seconds=1800,bytes_max=32*2**20,
        batches=BATCH,actor_updates=0,physics=0,optimizer=0,linear_solves_per_path=456,cpus=workers.topology()))
    DEST.mkdir()

def compute(cold):
    features_all=[];labels=[];truth=[];orig=[]
    for n in BATCH:
        rows=read(R/f't{n+1}_response/read/RESULT.json')
        for i,r in enumerate(rows):
            if i%8==0:guard()
            assert i==r['i']
            with np.load(trace(n,i),allow_pickle=False) as o:f=features(o['states'][:19],cold)
            features_all.append(f)
            u,a=r['arms'][3],r['arms'][2]
            assert u['pre']==a['pre']
            future=lambda z:z['future'] if z['outcome']=='arrival' else [math.nan]*2
            labels.append(u['pre']+future(u)+future(a));truth.append([u['clear'],a['clear']])
    valid=np.array([z is not None for z in features_all])
    assert valid.sum()>=144
    X=np.array([z if z is not None else np.zeros((6,18)) for z in features_all])
    Y=np.array(labels);groups=np.arange(192)//8
    out={}
    for b in range(4):
        train=(groups//8!=b)&valid
        test=np.flatnonzero(groups//8==b) if b!=3 else np.arange(192)
        models=[]
        for j in range(6):
            guard();models.append(fit(X[train,j],Y[train,j],groups[train],cold))
        pred=[predict(features_all[i],models,cold) for i in test]
        out[str(b)]=dict(model=models,hold=pred,truth=[truth[i] for i in test],n=int(train.sum()))
    return dict(folds=out,features=features_all,missing=np.flatnonzero(~valid).tolist())
def check_gpu(data):
    with (R.parent/'.stage_gpu.lock').open('rb') as fp:
        try:fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return dict(enabled=False,reason='busy')
        gpu=IdleGPU()
        if gpu.meta['enabled']:
            import torch
            for b,v in data['folds'].items():
                gpu.check();a=int(b)*64 if b!='3' else 0
                keep=[i for i,z in enumerate(v['hold']) if z['components'] is not None]
                X=np.array([data['features'][a+i] for i in keep])
                z=np.stack([np.c_[np.ones(len(X)),(X[:,j]-m['mu'])/m['sd']] for j,m in enumerate(v['model'])])
                tin=lambda a:torch.as_tensor(np.array(a),device='cuda',dtype=torch.float64)
                zz=tin(z);pred=(zz@tin([m['b'] for m in v['model']])[:,:,None]).squeeze(-1).T
                lev=((zz@tin([m['cov'] for m in v['model']]))*zz).sum(-1).T
                margin=(1+lev).sqrt()*tin([m['q'] for m in v['model']])
                for key,tensor in [('components',pred+tin(X[:,:,0])),('margin',margin)]:
                    np.testing.assert_allclose(tensor.cpu().numpy(),[v['hold'][i][key] for i in keep],atol=1.e-9,rtol=1.e-9)
            gpu.check();gpu.meta.update(verified_components=384*6)
        return gpu.meta
def run(role):
    guard()
    if role=='prepare':return prepare()
    q=read(PIN);assert time.time_ns()-q['start']<1800e9
    assert not list(DEST.glob('FAIL*')) and not (DEST/'LOCAL_READBACK.json').exists()
    for f,sha in q['inputs'].items():assert _sha(ROOT/f)==sha
    if role in ('vector','scalar'):
        assert not (DEST/(role+'.json')).exists()
        entry=dict(pid=os.getpid(),ticks=workers.fixed.base.service.startticks(os.getpid()),cpu=list(os.sched_getaffinity(0)))
        write(DEST/(role+'.json'),dict(process=entry,output=compute(role=='scalar')));return
    assert role=='seal'
    a,b=[read(DEST/(k+'.json')) for k in ('vector','scalar')]
    for z in (a,b):
        p=z['process'];assert _retired(p['pid'],p['ticks']) and p['cpu']==[14]
    confirm(a['output'],b['output'])
    data=a['output'];gpu=check_gpu(data);counts={}
    for k,v in data['folds'].items():
        if k=='3':continue
        truth=np.array(v['truth']);allow=np.array([r['allow'] for r in v['hold']])
        counts[k]=dict(positive=truth.sum(0).tolist(),keep=(allow&truth).sum(0).tolist(),false=(allow&~truth).sum(0).tolist())
    cases={}
    for k,i in [('2',43),('2',47),('0',63)]:
        v=data['folds'][k];cases[str(i)]=dict(need=v['truth'][i],seen=v['hold'][i]['allow'])
    summary=dict(state='PASS',actor_updates=0,physics=0,pid=os.getpid(),ticks=workers.fixed.base.service.startticks(os.getpid()),
        gpu=gpu,counts=counts,cases=cases,missing=data['missing'],conflicts=all(x['need']==x['seen'] for x in cases.values()),
        retention=all(not any(c['false']) and all(n>=.9*m and m for n,m in zip(c['keep'],c['positive'])) for c in counts.values()))
    write(DEST/'CHECK.json',summary);print(summary)
    fs=[HERE,PIN,PROTO,SOURCES,E/'t1057_risk.py',*sorted(DEST.glob('*.json'))]
    assert sum(p.stat().st_size for p in fs)<31*2**20
    t.receipt(fs,DEST/'LOCAL_READBACK.json');print('receipt',_sha(DEST/'LOCAL_READBACK.json'))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:run(sys.argv[1])
        except BaseException:
            if DEST.exists() and not (DEST/'LOCAL_READBACK.json').exists():write(DEST/('FAIL_'+sys.argv[1]+'.json'),dict(error=traceback.format_exc()))
            raise
