"""T1081. Later estimates conditional on the recorded U branch only."""
import os,sys,time,shutil,fcntl,traceback,io
from pathlib import Path
import numpy as np
import t1081_refresh as model
from t1079_develop import (OUT as PRIOR,AUTH as REG,old,R,E,D,s,t,workers,_sha,_receipt,
    _retired,guard,read,write,base,fixed,confirm,ledger,PANELS,stats,source,splits,labels,IdleGPU,C,G)
from t990_confirm import _unpack
HERE=Path(__file__).resolve()
OUT=s.pilot.OUT=R/'t1081_refresh'
AUTH=s.pilot.AUTH=D/'T1081_REFRESH_AUTHORIZATION.json'
ROLES='zero verify prefix prefixqr solve solveqr freeze revisit revisitqr audit close'.split()
SRC=[HERE,E/'t1081_refresh.py',E/'t1081_chain.sh',D/'T1081_REFRESH_PROTOCOL.md',REG,
     PRIOR/'LOCAL_READBACK.json',PRIOR/'FROZEN.json',PRIOR/'audit/RESULT.json']
def prepare(dry):
    guard()
    assert not OUT.exists() and not AUTH.exists() and shutil.disk_usage(R).free>41*2**30
    assert workers._resources()[0]==workers.CORES and workers.available_gib()>=10
    assert _sha(REG)=='faf80e11f9bee62164c9e1e2b7210ce0daf72048c7a63cb823f95088730c0810'
    assert _receipt(PRIOR,REG,guard)['sha256']=='d6e176ab8a2e66882a0ec0132fe51032be7ea81008dbbe2db48531a80a5f9072'
    assert read(PRIOR/'audit/RESULT.json')['go_new_layout'] is False
    a=read(REG);assert _retired(a['service_pid'],a['service_ticks'])
    for f in PRIOR.rglob('START.json'):
        v=read(f);assert _retired(v['pid'],v['ticks']) and read(f.parent/'END.json')['state']=='PASS'
    pins=dict(a['inputs'])
    for f in SRC+[PRIOR/k/'RESULT.json' for k in ('prefix','prefixqr','solve','solveqr','revisit','revisitqr')]:
        assert pins.setdefault(base.pin(f),_sha(f))==_sha(f)
    s.leases.verify_inputs(dict(inputs=pins))
    assert model.synthetic()['no_lookahead']
    print('READY',len(pins),workers.available_gib(),flush=True)
    if dry:return
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),start_ns=time.time_ns(),
        inputs=pins,roles=ROLES,seconds=1800,bytes_max=96*2**20,cpus=workers.topology(),
        cohorts=[1048,1051,1054],outer=4,solves_per_path=24,rank=2,cuts=list(model.CUTS),ridge=.01,
        methods=list(model.KEYS),physics=0,actor_updates=0,optimizer_steps=0,diagnostic_only=True))
    OUT.mkdir()

def extract(tag,i,pre,cold):
    guard()
    path=source(tag,i);d=read(path/'DONE.json')
    with np.load(path/'trace.npz',allow_pickle=False) as f:a=f['states'][:30]
    assert len(a)==30
    features={str(j):model.feature(a[:19+j],pre,j,cold) for j in model.CUTS}
    # This field is for retrospective timing counts only.
    g=np.load(io.BytesIO(_unpack(path,d,'geometry.npy',240)),allow_pickle=False)[:,20:23]
    if cold:
        first=next((l for l,r in enumerate(g) if min(r)<.05),-1)
    else:
        where=np.flatnonzero(np.min(g,1)<.05)
        first=int(where[0]) if len(where) else -1
    return dict(i=i,features=features,first=first)

def worker(work,d,role,slot):
    cold=role=='prefixqr'
    rows=read(PRIOR/role/'RESULT.json')
    items=[extract('dev',i,rows[i]['x'],cold) for i in range(slot,192,16)]
    return dict(cpu=workers.topology()[slot],items=items)

def inputs(rows,j):
    r=[z['features'][str(j)] for z in rows]
    return np.array([z['x'] for z in r]),np.array([z['progress'] for z in r])
def assess(y,v,j,records,prior,scenes,cold,ref=None):
    met=model.metrics(y,v,j,cold)
    groups={}
    if ref is None:
        for i in range(3):
            sl=slice(i*64,i*64+64)
            groups[str(1048+i*3)]=model.metrics(y[sl],{k:a[sl] for k,a in v.items()},j,cold)
    rows=[];methods={k:[] for k in model.KEYS}
    for i,r in enumerate(prior):
        guard()
        p=r['Multi'];a=scenes[i];row={}
        for k in model.KEYS:
            z=np.array(p['lon']);z[12:]+=v[k][i,-1]/1000-z[11];z[:12]=v[k][i]/1000
            score=old.apply(old.project(z,a['motion']['pose'],a['alignment'],cold),p)
            if k=='Original':confirm(score['adjusted'],p['adjusted']);assert p['calibrated']==score['calibrated']
            assert score['adjusted'][1]==p['adjusted'][1]
            if ref is not None:methods[k].append(a|score)
            row[k]=dict(score=score['adjusted'],allow=score['calibrated'])
        rows.append(row)
    tables={}
    for k in model.KEYS:
        if ref is None:
            truth=np.array([r['truth'] for r in prior],bool)
            allow=np.array([z[k]['allow'] for z in rows],bool)
            if cold:
                keep=[sum(bool(u[l] and z[k]['score'][l]>.05+1e-12) for u,z in zip(truth,rows)) for l in (0,1)]
                false=[sum(bool(not u[l] and z[k]['score'][l]>.05+1e-12) for u,z in zip(truth,rows)) for l in (0,1)]
            else:
                keep=(truth&allow).sum(0).tolist();false=(~truth&allow).sum(0).tolist()
            tables[k]=dict(kept=keep,false=false)
        else:tables[k]=(stats.scalar if cold else stats.vector)(ref,methods[k])
    early=[z['i'] for z in records if 0<=z['first']<=100*(18+j)]
    return dict(metrics=met,groups=groups,rows=rows,tables=tables,already_below=early,
                pred={k:a.tolist() for k,a in v.items()})

def develop(cold):
    f=s.end('prefixqr' if cold else 'prefix')
    p=read(PRIOR/('solveqr' if cold else 'solve')/'RESULT.json')['rows']
    y=labels('dev',cold);target=np.cumsum(y[:,:,0],axis=1)
    lon=np.array([r['Multi']['lon'][:12] for r in p])*1000
    original=read(C/'audit/RESULT.json')['summary']['rows'] if cold else read(C/'estimate/RESULT.json')['rows']
    aligned=read(G/('devqr' if cold else 'dev')/'RESULT.json')
    scenes=[dict(motion=dict(pose=a['pose']),alignment=b['d']) for a,b in zip(original,aligned,strict=True)]
    result={}
    for j in model.CUTS:
        x,h=inputs(f,j);folds=[];v=[]
        for tr,te in splits():
            guard()
            m=model.fit(x[tr],y[tr],j,cold)
            folds.append(dict(train=tr.tolist(),model=m))
            if len(te):v.append(model.predict(m,x[te],h[te],lon[te],j,cold))
        pred={k:np.vstack([a[k] for a in v]) for k in model.KEYS}
        result[str(j)]=dict(folds=folds,**assess(target,pred,j,f,p,scenes,cold))
    return result

def gpu_check(main):
    with (R.parent/'.stage_gpu.lock').open('rb') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return dict(enabled=False,reason='busy')
        gpu=IdleGPU()
        if not gpu.meta['enabled']:return gpu.meta
        import torch
        tensor=lambda v:torch.as_tensor(np.asarray(v),dtype=torch.float64,device='cuda')
        f=s.end('prefix');n=0;err=0.
        for j in model.CUTS:
            gpu.check();a=main[str(j)];x,h=inputs(f,j)
            for b,(tr,te) in enumerate(splits()):
                if not len(te):break
                for k,m in a['folds'][b]['model'].items():
                    val=(tensor(x[te])-tensor(m['mx']))/tensor(m['sx'])
                    pred=(val@tensor(m['coef'])+tensor(m['bias'])).reshape(len(te),12-j,-1)[:,:,0]+tensor(h[te,-1:])
                    err=max(err,torch.max(abs(pred-tensor(np.asarray(a['pred'][k])[te,j:]))).item());n+=pred.numel()
        gpu.check()
        assert err<1e-8
        return dict(**gpu.meta,coordinates=n,max_mm=err)

def revisit(cold):
    frozen=read(OUT/'FROZEN.json')['qr' if cold else 'main']
    prev=read(PRIOR/('revisitqr' if cold else 'revisit')/'RESULT.json')
    result={}
    for tag,(h,raw,src) in PANELS.items():
        scenes=read(h/'cold_forecast/RESULT.json') if cold else read(h/'FORECAST.json')['rows']
        if tag=='T1073':scenes=[v|v['frozen'] for v in scenes]
        prior=prev[tag]['rows']
        f=[extract(tag,i,row['x'],cold) for i,row in enumerate(prior)]
        lon=np.array([r['Multi']['lon'][:12] for r in prior])*1000
        target=labels(tag,cold)[:,:,0].cumsum(1)
        ref=read(raw/'read/RESULT.json')
        result[tag]=dict(records=f)
        for j in model.CUTS:
            x,obs=inputs(f,j)
            pred=model.predict(frozen[str(j)],x,obs,lon,j,cold)
            result[tag][str(j)]=assess(target,pred,j,f,prior,scenes,cold,ref)
            confirm(result[tag][str(j)]['tables']['Original'],prev[tag]['tables']['Multi'])
    return result

def execute(role,d):
    if role in ('zero','verify'):return model.synthetic()
    if role in ('prefix','prefixqr'):
        chunks=workers.supervise(OUT/role,d,role,HERE)
        assert [v['cpu'] for v in chunks]==workers.topology()
        items=sorted([r for v in chunks for r in v['items']],key=lambda r:r['i'])
        assert [r['i'] for r in items]==list(range(192))
        return items
    if role in ('solve','solveqr'):return develop(role=='solveqr')
    if role=='freeze':
        a=s.end('solve');b=s.end('solveqr')
        confirm(s.end('prefix'),s.end('prefixqr'));confirm(a,b)
        frozen={name:{k:z['folds'][3]['model'] for k,z in u.items()} for name,u in [('main',a),('qr',b)]}
        write(OUT/'FROZEN.json',frozen)
        return dict(sha=_sha(OUT/'FROZEN.json'),gpu=gpu_check(a))
    assert _sha(OUT/'FROZEN.json')==s.end('freeze')['sha']
    if role in ('revisit','revisitqr'):return revisit(role=='revisitqr')
    assert role=='audit'
    a=s.end('revisit');b=s.end('revisitqr');confirm(a,b)
    dev=s.end('solveqr')
    logs={k:ledger(OUT/k,read(OUT/k/'SAMPLING.json')) for k in ('prefix','prefixqr')}
    def slim(result):
        return {str(k):{n:result[str(k)][n] for n in ('metrics','groups','tables','already_below')} for k in model.CUTS}
    return dict(state='AUDIT_PASS',dev=slim(dev),retrospective={tag:slim(w) for tag,w in b.items()},
                frozen=s.end('freeze'),ledger=logs,actor_updates=0,optimizer_steps=0,physics=0,
                solves_per_path=24,diagnostic_only=True,go_new_layout=False)
def main(role):
    guard()
    if role in ('dry','prepare'):return prepare(role=='dry')
    d=read(AUTH)
    assert d['roles']==ROLES and time.time_ns()-d['start_ns']<d['seconds']*10**9
    assert int(os.environ['STAGE_SERVICE_PID'])==d['service_pid'] and not _retired(d['service_pid'],d['service_ticks'])
    s.leases.verify_inputs(d)
    if role!='zero':s.end(ROLES[ROLES.index(role)-1])
    if role=='close':
        assert s.end('audit')['state']=='AUDIT_PASS'
        files=[AUTH,*SRC,*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['bytes_max']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        return
    s.l.record(OUT/role,lambda:execute(role,d))


if __name__=='__main__':
    assert __debug__
    role=sys.argv[1]
    if role=='worker':
        workers.worker(sys.argv[2],int(sys.argv[3]),worker)
    else:
        with (R/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert role in ['dry','prepare',*ROLES]
            assert not (OUT/role).exists() and not (OUT/'LOCAL_READBACK.json').exists()
            assert not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists()
            try:
                main(role)
                print(role,'PASS',flush=True)
            except BaseException:
                if OUT.exists() and not (OUT/'LOCAL_READBACK.json').exists():
                    write(OUT/('FAILURE_'+role+'.json'),dict(error=traceback.format_exc()))
                raise

