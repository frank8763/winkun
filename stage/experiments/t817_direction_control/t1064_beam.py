"""Offline two-ray stress check. Never touches an actuator or fits a parameter."""
import math,sys,os,hashlib,time,traceback,fcntl,shutil
from pathlib import Path
import numpy as np
from t1063_reader import R,D,E,ROOT,read,write,t,s,base,fixed,workers,guard,_ledger,_sha,_retired,IdleGPU
from t1057_risk import features,predict
from t1035_risk import confirm
OUT=s.pilot.OUT=R/'t1064_beam'
AUTH=s.pilot.AUTH=D/'T1064_BEAM_AUTHORIZATION.json'
ENTRY=Path(__file__).resolve()
FILES=[ENTRY,D/'T1064_BEAM_PROTOCOL.md',E/'t1064_chain.sh',D/'T1005_SIGNAL_PROTOCOL.md',D/'T1005_SIGNAL_RESULTS.md',D/'T1058_FACTOR_PROTOCOL.md',
       *[E/(p+'.py') for p in ('t1063_reader','t1057_risk','t1005_beams','t1035_risk','t1006_readback','t969_analysis','t990_confirm','t988_workers','t934_workers','t905_panel','t913_pilot','t917_learn','t1026_early')],
       Path(fixed.base.resources.resource_isolation.__file__),Path(s.leases.__file__)]
PANELS={'T1058':('t1058_factor',64),'T1062':('t1062_minimal',8),'T1063':('t1063_front',16)}
MODES={'clean':[],'edge':[0,47],'central':[23,24]}
SOURCES={'t1057_split':'ffddc3e8174ab6ebf1dfeba8cf1e4caffd9ceca5916e7877ac7c73c4ea19e044',
't1058_factor':'3810f2b68f64ca99ab4889f142e4f6843fefbc941c9881eebc18ae23f2816c74',
't1059_response':'d59caac1a3b02b76c8e10b75b526354b4e4bab47b940668a8dc7d99a363ebdf8',
't1062_minimal':'63605e106e790ce514702f1a4dd4b4af89d0f35a7621a2388729937b5470cbec',
't1063_front':'ec25924820dae1995300fe0ff7f0ee3bdfaf66ca789c2a3031d7139c146c00c0'}
ROLES=['zero','verify','raw','estimate','cold','audit','close']

def prepare(dry):
    assert not OUT.exists() and not AUTH.exists() and workers._resources()[0]==workers.CORES
    assert workers.available_gib()>=10 and shutil.disk_usage(R).free>40*2**30
    pins={base.pin(p):_sha(p) for p in FILES}
    for f,h in SOURCES.items():
        guard();folder=R/f;p=folder/'LOCAL_READBACK.json'
        assert _sha(p)==h and not list(folder.rglob('FAIL*')) and not (folder/'STOP').exists()
        pins[base.pin(p)]=h;t.check_receipt(p)
        for row in read(p)['members']:assert pins.setdefault(row['path'],row['sha256'])==row['sha256']
        for q in folder.rglob('START.json'):
            a=read(q);assert _retired(a['pid'],a['ticks'])
    for code in ('T1057_SPLIT','T1058_FACTOR','T1059_RESPONSE','T1062_MINIMAL','T1063_FRONT'):
        p=D/(code+'_AUTHORIZATION.json');d=read(p)
        if code=='T1057_SPLIT':
            for file in ('vector.json','scalar.json','CHECK.json'):
                old=read(R/'t1057_split'/file);old=old.get('process',old);assert _retired(old['pid'],old['ticks'])
        else:assert _retired(d['service_pid'],d['service_ticks'])
        assert pins.setdefault(base.pin(p),_sha(p))==_sha(p)
    jobs=[]
    for code,(folder,n) in PANELS.items():
        root=R/folder;assert read(root/'audit/RESULT.json')['score_sha']==_sha(root/'score/RESULT.json')
        rows=read(root/'score/RESULT.json')['rows']
        assert len(rows)==4*n
        for i in range(n):
            key=f'L{i:02d}';u,=[r for r in rows if r['key']==key and r['arm']=='unbraked']
            path=ROOT/u['source']/'trace.npz'
            assert path.resolve().is_relative_to(root) and _sha(path)==pins[base.pin(path)]
            jobs.append(dict(panel=code,i=i,path=base.pin(path)))
    assert len(jobs)==len({j['path'] for j in jobs})==88
    for k in ('vector.json','scalar.json'):assert base.pin(R/'t1057_split'/k) in pins
    assert all(base.pin(R/f/'FORECAST.json') in pins for f in ['t1059_response','t1062_minimal','t1063_front'])
    print('preflight',len(pins),len(jobs),synthetic(),flush=True)
    if dry:return
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),start_ns=time.time_ns(),
        inputs=pins,jobs=jobs,masks=MODES,cpus=workers.topology(),roles=ROLES,fit=0,actor_updates=0,optimizer_steps=0,
        seconds=1800,bytes_max=48*2**20,physics=0,threshold_m=.05,valid_fraction=.95,prefix_evaluations=528))
    OUT.mkdir()

def mask(x,ids,columns,cold):
    v=x.copy()
    if cold:
        hits=[0,0]
        for j in columns:
            for k in range(19):
                v[k,j]=1.
                for a in (0,1):hits[a]+=int(ids[k,j]==a)
    else:
        v[:,columns]=1.
        hits=[int(np.sum(ids[:,columns]==a)) for a in (0,1)]
    return v,hits
def synthetic():
    x=np.arange(2280,dtype='f4').reshape(19,120);ids=np.tile(np.arange(48)%2,(19,1))
    for cols in MODES.values():
        a,b=[mask(x,ids,cols,c) for c in [False,True]]
        assert a[1]==b[1]==[19*(len(cols)//2)]*2 and np.array_equal(a[0],b[0])
        assert np.array_equal(a[0][:,48:],x[:,48:]) and np.all(a[0][:,cols]==1.)
    assert predict(None,[],False)['allow']==[False,False]
    return dict(pass_mask=True,invalid_reject=True)
def worker(path,spec,role,slot):
    cold=role=='cold';assert role in ('raw','cold')
    model=read(R/'t1057_split'/('scalar.json' if cold else 'vector.json'))['output']['folds']['3']['model']
    rows=[]
    for j in range(slot,len(spec['jobs']),16):
        guard();job=spec['jobs'][j];file=ROOT/job['path']
        assert _sha(file)==spec['inputs'][job['path']]
        with np.load(file,allow_pickle=False) as z:x=z['states'][:19];ids=z['ids'][:19]
        assert x.shape==(19,120) and ids.shape==(19,48)
        result={}
        for name,cols in MODES.items():
            v,hits=mask(x,ids,cols,cold)
            try:f=features(v,cold)
            except np.linalg.LinAlgError:f=None
            out=predict(f,model,cold)
            geo=[False,False] if f is None else [min(f[k][0] for k in (0,1,a,a+1))>=.05 for a in (2,4)]
            result[name]=dict(**out,geo=geo,x=f,hits=hits,obs=hashlib.sha256(v.tobytes()).hexdigest())
        rows.append(dict(j=j,panel=job['panel'],i=job['i'],modes=result))
    return dict(rows=rows,cpu=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[36]))

def count(y,p,cold):
    if not cold:
        y=np.array(y,bool);p=np.array(p,bool);kept=(y&p).sum(0).tolist()
        return dict(kept=kept,false=(~y&p).sum(0).tolist(),exact=int((p==y).all(1).sum()))
    return dict(kept=[sum(a[k] and b[k] for a,b in zip(y,p)) for k in (0,1)],
                false=[sum(not a[k] and b[k] for a,b in zip(y,p)) for k in (0,1)],
                exact=sum(a==b for a,b in zip(y,p)))
def summarize(rows,cold):
    result={}
    for code,(folder,n) in PANELS.items():
        block=[r for r in rows if r['panel']==code];assert [r['i'] for r in block]==list(range(n))
        saved=read(R/('t1059_response' if code=='T1058' else folder)/'FORECAST.json')['split' if code=='T1058' else 'rows']
        phy=read(R/folder/'score/RESULT.json')['rows'];by={(r['key'],r['arm']):r for r in phy}
        y=[];b=[]
        for i,r in enumerate(block):
            arms=[by[f'L{i:02d}',k] for k in ['unbraked','advance']]
            y.append([a['outcome']=='arrival' and min(a['gap'])>=.05 if cold else a['clear'] for a in arms])
            clean=r['modes']['clean'];b.append(clean['allow'])
            for key in ['point','allow','joint','lower']:confirm(clean[key],saved[i][key])
        result[code]=dict(positive=[sum(v[j] for v in y) for j in (0,1)])
        for name in MODES:
            p=[r['modes'][name] for r in block]
            t0={key:count(y,[v[key] for v in p],cold) for key in ['geo','point','allow']}
            lost=[];bad=[];won=[]
            for i,(target,original,z) in enumerate(zip(y,b,p,strict=True)):
                for j,a in enumerate('UA'):
                    if original[j] and target[j] and not z['allow'][j]:lost.append([i,a])
                    if not original[j] and z['allow'][j]:(won if target[j] else bad).append([i,a])
            valid=sum(z['x'] is not None for z in p)
            result[code][name]=dict(**t0,valid=valid,n=n,removed=[sum(v['hits'][j] for v in p) for j in (0,1)],
                lost=lost,new_false=bad,gained=won,passed=20*valid>=19*n and not any(t0['allow']['false']) and not lost)
    return result

def gpucheck(rows):
    with (R.parent/'.stage_gpu.lock').open('rb') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:os.environ['CUDA_VISIBLE_DEVICES']=''
        gpu=IdleGPU()
        if gpu.meta['enabled']:
            import torch
            valid=[v for r in rows for v in r['modes'].values() if v['x'] is not None]
            models=read(R/'t1057_split/vector.json')['output']['folds']['3']['model']
            as64=lambda z:torch.as_tensor(z,device='cuda',dtype=torch.float64)
            param=lambda k:as64([m[k] for m in models])
            with torch.no_grad():
                gpu.check();x=as64([v['x'] for v in valid])
                z=torch.cat([torch.ones_like(x[:,:,:1]),(x-param('mu'))/param('sd')],dim=2)
                val=x[:,:,0]+(z*param('b')).sum(2)
                lev=((z.transpose(0,1)@param('cov')).transpose(0,1)*z).sum(2)
                lower=val-param('q')*torch.sqrt(lev+1.)
                check=torch.stack([lower[:,[0,1,j,j+1]].min(1).values for j in (2,4)],1).cpu().numpy()
                np.testing.assert_allclose(check,[v['lower'] for v in valid],atol=1e-6,rtol=1e-6)
                np.testing.assert_array_equal(check>=.05,[v['allow'] for v in valid]);gpu.check()
                gpu.meta.update(verified=len(valid))
        return gpu.meta
def run(role):
    guard()
    if role in ('dry','prepare'):return prepare(role=='dry')
    spec=read(AUTH);assert spec['masks']==MODES and spec['roles']==ROLES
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
        assert [v['j'] for v in rows]==list(range(88))
        summary=summarize(rows,role=='audit')
        if role=='estimate':return summary
        confirm(rows,s.end('raw'));assert summary==s.end('estimate')
        logs={k:_ledger(OUT/k,read(OUT/k/'SAMPLING.json')) for k in ['raw','cold']}
        return dict(state='AUDIT_PASS',summary=summary,ledger=logs,gpu=gpucheck(rows),
            gate=all(v[m]['passed'] for v in summary.values() for m in ['edge','central']),
            fit=0,physics=0,actor_updates=0,optimizer_steps=0)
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
