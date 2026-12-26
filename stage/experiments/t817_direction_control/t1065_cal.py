"""Reconstruct the old internal folds twice, using development records only."""
import math,sys,os,hashlib,time,traceback,fcntl,shutil
from pathlib import Path
import numpy as np
from t1063_reader import R,D,E,ROOT,read,write,t,s,base,fixed,workers,guard,_ledger,_sha,_retired,IdleGPU
from t1035_risk import confirm
from t1065_margin import profile,solve,calibrated
OUT=s.pilot.OUT=R/'t1065_cal'
AUTH=s.pilot.AUTH=D/'T1065_CAL_AUTHORIZATION.json'
ENTRY=Path(__file__).resolve()
FILES=[ENTRY,D/'T1065_CAL_PROTOCOL.md',E/'t1065_chain.sh',E/'t1065_margin.py',D/'T1058_FACTOR_PROTOCOL.md',D/'T1058_FACTOR_SOURCES.md',
       *[E/(p+'.py') for p in ('t1063_reader','t1057_risk','t1057_fit','t1005_beams','t1035_risk','t1006_readback','t969_analysis','t990_confirm','t988_workers','t934_workers','t905_panel','t913_pilot','t917_learn','t1026_early')],
       Path(fixed.base.resources.resource_isolation.__file__),Path(s.leases.__file__)]
ROLES=['zero','verify','raw','estimate','cold','audit','close']
DEV=[1049,1052,1055]
ORIG=R/'t1057_split'
def prepare(dry):
    assert not OUT.exists() and not AUTH.exists() and workers._resources()[0]==workers.CORES
    assert workers.available_gib()>=10 and shutil.disk_usage(R).free>40*2**30
    pins={base.pin(p):_sha(p) for p in FILES}
    rec=ORIG/'LOCAL_READBACK.json'
    assert _sha(rec)=='ffddc3e8174ab6ebf1dfeba8cf1e4caffd9ceca5916e7877ac7c73c4ea19e044'
    t.check_receipt(rec);pins[base.pin(rec)]=_sha(rec)
    for f in ['vector.json','scalar.json','CHECK.json']:
        a=read(ORIG/f);proc=a.get('process',a);assert _retired(proc['pid'],proc['ticks'])
        pins[base.pin(ORIG/f)]=_sha(ORIG/f)
    spec=read(D/'T1057_SPLIT_AUTHORIZATION.json')
    for n in DEV:
        root=R/f't{n}_response'
        for path in [root/'read/RESULT.json',root/'LOCAL_READBACK.json']:
            pins[base.pin(path)]=spec['inputs'][base.pin(path)]
            assert pins[base.pin(path)]==_sha(path)
        t.check_receipt(root/'LOCAL_READBACK.json')
        for path in root.rglob('START.json'):
            a=read(path);assert _retired(a['pid'],a['ticks'])
    assert synthetic()
    print('ready',len(pins),flush=True)
    if dry:return
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),start_ns=time.time_ns(),inputs=pins,
        cpus=workers.topology(),roles=ROLES,actor_updates=0,optimizer_steps=0,readout_updates=0,batches=DEV,fold_solves_per_path=432,
        seconds=1800,bytes_max=64*2**20,physics=0,threshold_m=.05))
    OUT.mkdir()
def synthetic():
    r=[dict(point=.052,y=.049,s=2.,group=2,valid=True),dict(point=.059,y=.051,s=1.,group=3,valid=True)]
    a,b=[profile(r,.008,c) for c in (False,True)]
    assert a==b and abs(a['q']-.001)<1e-12 and a['cross']==1 and a['omit_max']==.008
    assert calibrated(dict(components=None),[],[])['calibrated']==[False,False]
    return dict(ok=True)
def worker(path,spec,role,slot):
    cold=role=='cold';assert role in ('raw','cold')
    d=read(ORIG/('scalar.json' if cold else 'vector.json'))['output']
    assert d['missing']==[]
    X=np.asarray(d['features']);assert X.shape==(192,6,18)
    y=[];valid=[]
    for n in DEV:
        for i,r in enumerate(read(R/f't{n}_response/read/RESULT.json')):
            assert r['family']==i//8 and r['i']==i
            if cold:u,a=[next(v for v in r['arms'] if v['arm']==name) for name in ('unbraked','advance')]
            else:u,a=r['arms'][3],r['arms'][2]
            assert u['pre']==a['pre']
            y.append(u['pre']+u['future']+a['future'])
            valid.append([True]*2+[u['outcome']=='arrival']*2+[a['outcome']=='arrival']*2)
    y=np.array(y);valid=np.array(valid)
    assert y.shape==valid.shape==(192,6) and np.isfinite(y).all()
    jobs=[(b,k,g) for b in range(4) for k in range(6) for g in range(24) if g//8!=b]
    assert len(jobs)==432
    group=np.arange(192)//8;rows=[]
    for j in range(slot,len(jobs),16):
        guard();b,k,g=jobs[j];test=np.flatnonzero(group==g)
        train=(group//8!=b)&(group!=g)&valid[:,k]
        assert not np.any(train[test])
        pts,scales=solve(X[:,k],y[:,k],train,test,cold)
        rows.append(dict(j=j,b=b,k=k,group=g,n=int(train.sum()),samples=[dict(i=int(i),group=g,valid=bool(valid[i,k]),y=float(y[i,k]),point=float(p),s=float(s0)) for i,p,s0 in zip(test,pts,scales,strict=True)]))
    return dict(rows=rows,cpu=workers.topology()[slot])
def summarize(rows,cold):
    d=read(ORIG/('scalar.json' if cold else 'vector.json'))['output']
    res={}
    for b in range(4):
        guard();f=d['folds'][str(b)];model=f['model']
        profiles=[profile([x for r in rows if r['b']==b and r['k']==k for x in r['samples']],m['q'],cold) for k,m in enumerate(model)]
        qs=[z['q'] for z in profiles]
        item=dict(profiles=profiles,q=qs)
        if b<3:
            source=read(R/f't{DEV[b]}_response/read/RESULT.json')
            y=[[v['outcome']=='arrival' and min(v['gap'])>=.05 for v in r['arms'][3:1:-1]] for r in source]
            assert y==f['truth']
            pred=[calibrated(dict(v,features=d['features'][b*64+i]),model,qs,cold) for i,v in enumerate(f['hold'])]
            orig=[v['allow'] for v in f['hold']];new=[v['calibrated'] for v in pred]
            def count(x):
                if cold:return dict(kept=[sum(a[k] and z[k] for a,z in zip(x,y)) for k in (0,1)],false=[sum(a[k] and not z[k] for a,z in zip(x,y)) for k in (0,1)],exact=sum(a==z for a,z in zip(x,y)))
                a,z=np.array(x),np.array(y)
                return dict(kept=(a&z).sum(0).tolist(),false=(a&~z).sum(0).tolist(),exact=int(np.all(a==z,axis=1).sum()))
            item.update(positive=np.sum(y,axis=0).tolist(),old=count(orig),new=count(new),pred=pred,
                     changes=[dict(i=i,truth=y[i],old=orig[i],new=new[i]) for i in range(64) if orig[i]!=new[i]])
        res[str(b)]=item
    cases={str(i):res[str(b)]['pred'][i]['calibrated']==d['folds'][str(b)]['truth'][i] for b,i in [(2,43),(2,47),(0,63)]}
    passed=all(not any(v['new']['false']) and all(n and k*10>=9*n for n,k in zip(v['positive'],v['new']['kept'])) for v in list(res.values())[:3])
    return dict(folds=res,cases=cases,retention=passed,gate=passed and all(cases.values()))
def gpucheck(summary):
    with (R.parent/'.stage_gpu.lock').open('rb') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:os.environ['CUDA_VISIBLE_DEVICES']=''
        gpu=IdleGPU()
        if gpu.meta['enabled']:
            import torch
            d=read(ORIG/'vector.json')['output']
            for j in range(4):
                gpu.check();f=d['folds'][str(j)];model=f['model']
                x=d['features'][64*j:64*j+64] if j<3 else d['features']
                a=lambda z:torch.tensor(z,device='cuda',dtype=torch.float64)
                X=a(x);m=lambda k:a([v[k] for v in model])
                z=torch.cat([torch.ones_like(X[:,:,:1]),(X-m('mu'))/m('sd')],2)
                p=X[:,:,0]+(z*m('b')).sum(2)
                s0=(1+((z.transpose(0,1)@m('cov')).transpose(0,1)*z).sum(2)).sqrt()
                q=summary['folds'][str(j)]['q']
                lo=p-s0*a(q)
                np.testing.assert_allclose(p.cpu().numpy(),[v['components'] for v in f['hold']],atol=1e-9,rtol=0)
                if j<3:
                    chk=torch.stack([lo[:,[0,1,k,k+1]].min(1).values for k in [2,4]],1).cpu().numpy()
                    np.testing.assert_allclose(chk,[v['adjusted'] for v in summary['folds'][str(j)]['pred']],atol=1e-9,rtol=0)
            gpu.check();gpu.meta.update(components=2304,heldout_actions=384)
        return gpu.meta
def run(role):
    guard()
    if role in ('dry','prepare'):return prepare(role=='dry')
    spec=read(AUTH);assert spec['batches']==DEV and spec['roles']==ROLES
    assert not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists() and time.time_ns()-spec['start_ns']<1800e9
    assert int(os.environ['STAGE_SERVICE_PID'])==spec['service_pid'] and not _retired(spec['service_pid'],spec['service_ticks'])
    s.leases.verify_inputs(spec)
    if role!='zero':s.end(ROLES[ROLES.index(role)-1])
    if role=='close':
        assert s.end('audit')['state']=='AUDIT_PASS'
        files=[AUTH,*FILES,*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<46*2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json');return
    def execute():
        if role in ('zero','verify'):return synthetic()
        if role in ('raw','cold'):
            blocks=workers.supervise(OUT/role,spec,role,ENTRY)
            assert [v['cpu'] for v in blocks]==workers.topology()
            return sorted([r for v in blocks for r in v['rows']],key=lambda x:x['j'])
        rows=s.end('cold' if role=='audit' else 'raw')
        assert [v['j'] for v in rows]==list(range(432))
        summary=summarize(rows,role=='audit')
        if role=='estimate':return summary
        confirm(rows,s.end('raw'));confirm(summary,s.end('estimate'))
        for k in ('0','1','2'):
            assert [z['calibrated'] for z in summary['folds'][k]['pred']]==[z['calibrated'] for z in s.end('estimate')['folds'][k]['pred']]
        write(OUT/'BUFFER.json',dict(q=s.end('estimate')['folds']['3']['q'],cold=summary['folds']['3']['q'],model_sha=_sha(ORIG/'vector.json'),threshold_m=.05))
        logs={k:_ledger(OUT/k,read(OUT/k/'SAMPLING.json')) for k in ['raw','cold']}
        return dict(state='AUDIT_PASS',summary=summary,ledger=logs,gpu=gpucheck(summary),
            gate=summary['gate'],solves_per_path=432,
            readout_updates=0,physics=0,actor_updates=0,optimizer_steps=0)
    s.l.record(OUT/role,execute)
if __name__=='__main__':
    assert __debug__
    role=sys.argv[1]
    if role=='worker':workers.worker(sys.argv[2],int(sys.argv[3]),worker)
    else:
        with (R/'.stage_writer.lock').open('rb') as lk:
            fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert role in ['dry','prepare']+ROLES and not (OUT/role).exists() and not (OUT/'LOCAL_READBACK.json').exists()
            try:run(role)
            except BaseException:
                if OUT.exists():write(OUT/('FAILURE_'+role+'.json'),dict(error=traceback.format_exc()))
                raise
