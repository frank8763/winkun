"""T1074. Fixed development, immutable controls, and two retrospective panels."""
import fcntl,os,sys,time,traceback,shutil,hashlib
from pathlib import Path
import numpy as np
import t1072_develop as prev
import t1073_ledger as last
import t1074_model as model
import t1074_metrics as check
import t1071_stats as stats
from t1074_resources import ledger
from t1072_develop import (R,D,E,C,G,H,IdleGPU,guard,workers,s,t,base,write,read,
    _sha,_retired,confirm,fixed,trace,mo,align)
from t1071_reader import loc

HERE=Path(__file__).resolve()
OUT=s.pilot.OUT=R/'t1074_separate'
AUTH=s.pilot.AUTH=D/'T1074_SEPARATE_AUTHORIZATION.json'
ROLES=['zero','verify','prefix','prefixqr','solve','solveqr','freeze','revisit','revisitqr','audit','close']
PRIOR=R/'t1072_pair'
SRC=[HERE,E/'t1074_chain.sh',E/'t1074_model.py',E/'t1074_metrics.py',E/'t1074_resources.py',
     E/'t1073_ledger.py',E/'t1072_develop.py',D/'T1074_SEPARATE_PROTOCOL.md',
     D/'T1073_FACTOR_RESULTS.md',D/'T1072_PAIR_RESULTS.md']
PANELS={'T1071':(H,H,loc),'T1073':(last.OUT,last.ALT,last.loc)}


def prepare(dry):
    guard()
    assert not OUT.exists() and not AUTH.exists() and shutil.disk_usage(R).free>41*2**30
    assert workers._resources()[0]==workers.CORES and workers.available_gib()>=10
    previous=D/'T1072_PAIR_AUTHORIZATION.json'
    pins=dict(read(previous)['inputs'])
    files=SRC.copy()
    for name,digest in [('T1072_PAIR','0f274e2fb0d1c6e7de01fc04b2158bf3e0301021dbd4288d7089d785ce857bb4'),
                         ('T1073_FACTOR','87850af365dbe76eac21369f696a7b4a1578a7f1d6a839f6b899b1303ee6b418'),
                         ('T1073_READONLY','c31344c26b0917364f3fcf39c9a80e0caf5711e8bf71608e27711a0fd8352980')]:
        f=D/f'{name}_AUTHORIZATION.json'
        assert _sha(f)==digest
        a=read(f);assert _retired(a['service_pid'],a['service_ticks'])
        files.append(f)
    for path,expected in [
        ('t1071_cross/LOCAL_READBACK.json','e7eadd417cff0c492ec4fccdca553151d209b7b576486c18fe3b6d67e4fcf1f4'),
        ('t1072_pair/LOCAL_READBACK.json','6a6da3d7bcb81f7917b5a4d7d7d3f83f47239dd2a6e0af330b66b56e364f6722'),
        ('t1073_readonly/ORIGINALS.json','0954cc628116ee759c92c19403969166082a8942e1ae9e54bbe7fcd561d21e5c'),
        ('t1073_readonly/LOCAL_READBACK.json','5fa4e957ad7a0534438dd4909fcc1642363fe6e17996a2c747e5c3f3eb8bb94a'),
        ('t1073_paper/LOCAL_READBACK.json','0f16d1f4bcd8457ea1b8aca22623ddb5b6479e9a525e710733b9faeb9e602fc5')]:
        f=R/path;assert _sha(f)==expected
        t.check_receipt(f);files.append(f)
    for folder in [PRIOR,H,last.OUT,last.ALT]:
        for f in folder.rglob('START.json'):
            v=read(f);assert _retired(v['pid'],v['ticks'])
    assert read(last.ALT/'recount/RESULT.json')['state']=='OFFLINE_AUDIT_PASS'
    assert read(PRIOR/'audit/RESULT.json')['state']=='AUDIT_PASS'
    files += [PRIOR/k/'RESULT.json' for k in ('prefix','prefixqr','solve','solveqr','audit')]
    files += [C/'audit/RESULT.json',E/'t1069_align.py',E/'t1071_stats.py',E/'t990_confirm.py',E/'t1071_reader.py']
    originals={v['path']:v['sha256'] for v in read(last.ALT/'ORIGINALS.json')['members']}
    for h,raw,source in PANELS.values():
        files+=[h/'FORECAST.json',h/'cold_forecast/RESULT.json',raw/'read/RESULT.json',raw/'recount/RESULT.json']
        for i in range(64):
            f=source(i,3)/'trace.npz'
            if h==last.OUT:assert _sha(f)==originals[base.pin(f)]
            files.append(f)
    for f in files:assert pins.setdefault(base.pin(f),_sha(f))==_sha(f)
    s.leases.verify_inputs(dict(inputs=pins))
    assert model.synthetic()['interaction']
    print('ready',len(pins),workers.available_gib(),flush=True)
    if dry:return
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),inputs=pins,start_ns=time.time_ns(),
        roles=ROLES,seconds=1800,bytes_max=96*2**20,cpus=workers.topology(),batches=[1048,1051,1054],
        retrospective=list(PANELS),fits_per_path=384,constant_per_path=128,anchor=.245,step=.03,ridge=.01,
        main='I',threshold_m=.05,actor_updates=0,physics=0,optimizer_steps=0))
    OUT.mkdir()


def feature_worker(work,d,role,slot):
    cold=role=='prefixqr'
    data=read(C/('labels' if cold else 'observations')/'RESULT.json')
    aligned=read(G/('devqr' if cold else 'dev')/'RESULT.json')
    previous=read(PRIOR/role/'RESULT.json')
    records=[]
    for i in range(slot,192,16):
        guard()
        f=trace(i)
        assert _sha(f)==d['inputs'][base.pin(f)]
        with np.load(f,allow_pickle=False) as z:x=z['states'][:19]
        a=align(x,cold)
        desc=mo.describe(x,cold)
        confirm(a,aligned[i]['d']);confirm(desc['x'],data[i]['d']['x'])
        confirm(model.design(x,a,desc['x'],cold),previous[i]['x'])
        features=model.features(x,a,desc['x'],cold)
        assert (features[0]<0)==(i%4<2) and len(features)==29
        records.append(dict(i=i,x=features))
    return dict(cpu=workers.topology()[slot],rows=records)


def develop(cold):
    guard()
    data=read(C/('labels' if cold else 'observations')/'RESULT.json')
    aligned=read(G/('devqr' if cold else 'dev')/'RESULT.json')
    original=read(C/'audit/RESULT.json')['summary']['rows'] if cold else read(C/'estimate/RESULT.json')['rows']
    previous=read(PRIOR/('solveqr' if cold else 'solve')/'RESULT.json')['rows']
    q=read(G/'calibrate/RESULT.json')['qr' if cold else 'main']['motion']
    history=read(R/'t1065_cal/estimate/RESULT.json')['folds']
    risk=read(R/'t1057_split'/('scalar.json' if cold else 'vector.json'))['output']['folds']
    X=np.array([r['x'] for r in s.end('prefixqr' if cold else 'prefix')])
    labels=np.full((192,32),np.nan)
    for i,r in enumerate(data):
        assert i==r['i']==original[i]['i']==previous[i]['i']==aligned[i]['i']
        w=np.asarray(r['poses'][0])
        labels[i,:len(w)]=w[:,0]
    assert np.isfinite(labels[:,:12]).all() and X.shape==(192,29)
    folds=[];rows=[]
    for b in range(4):
        guard()
        train=np.flatnonzero(np.arange(192)//64!=b)
        test=np.flatnonzero(np.arange(192)//64==b)
        assert not set(train//8).intersection(test//8)
        fit=model.fit(X,labels,train,cold)
        folds.append(dict(train=train.tolist(),model=fit))
        for ii in test:
            guard();i=int(ii)
            a=aligned[i];p=original[i];key=str(b)
            oldstate=dict(**risk[key]['hold'][i%64],**history[key]['pred'][i%64])
            base=mo.decide(a['motion']|dict(scale=a['scale']),oldstate,q)
            assert base['calibrated']==previous[i]['old'] and data[i]['truth']==previous[i]['truth']
            item=dict(i=i,target=labels[i,:12].tolist(),truth=data[i]['truth'],front=data[i]['future'][0],
                old=dict(**base,lon=np.asarray(p['pose'])[0,:12,0].tolist()))
            for name in ('direct','paired'):
                w=previous[i][name]
                item[name]=dict(**model.apply(w['values'][:2],base),lon=w['lon'][0])
                assert item[name]['calibrated']==w['allow']
            for name,curve in model.infer(X[i],fit,cold).items():
                val=model.project(curve,p['pose'],a['d'],cold)
                item[name]=dict(**model.apply(val,base),lon=curve.tolist())
            rows.append(item)
    m=check.metrics(rows,cold)
    return dict(folds=folds,rows=rows,metrics=m,gates=check.gates(m))


def gpu_verify(main):
    with (R.parent/'.stage_gpu.lock').open('rb') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return dict(enabled=False,reason='busy')
        gpu=IdleGPU()
        if not gpu.meta['enabled']:return gpu.meta
        import torch
        def tensor(a):return torch.as_tensor(np.array(a),device='cuda',dtype=torch.float64)
        raw=tensor([w['x'] for w in s.end('prefix')])
        for b in range(3):
            gpu.check()
            m=main['folds'][b]['model']
            sel=slice(64*b,64*b+64);x=raw[sel];r=x[:,0:1]
            z=(x[:,1:]-tensor(m['norm']['mu']))/tensor(m['norm']['sd'])
            ones=torch.ones_like(r)
            level=torch.cat([ones,z],1)
            vehicle=torch.cat([ones,z[:,model.DYNAMIC]],1)
            common=tensor(model.NOMINAL)+level@tensor(m['level']).T
            curves=dict(B=common,S=common+r*tensor(m['constant']),I=common+r*(vehicle@tensor(m['slope']).T),
                        J=tensor(model.NOMINAL)+torch.cat([level,r*vehicle],1)@tensor(m['joint']).T)
            for name,value in curves.items():
                np.testing.assert_allclose(value.cpu().numpy(),[v[name]['lon'] for v in main['rows'][sel]],rtol=0,atol=1e-10)
        gpu.check()
        return dict(**gpu.meta,knots=192*4*32)


def revisit(cold):
    frozen=read(OUT/'FROZEN.json')['qr' if cold else 'main']
    result={}
    for tag,(h,raw,source) in PANELS.items():
        p=read(h/'cold_forecast/RESULT.json') if cold else read(h/'FORECAST.json')['rows']
        by={k:[] for k in model.METHODS}
        output=[]
        for i,v in enumerate(p):
            guard()
            old=v if tag=='T1071' else v|v['frozen']
            with np.load(source(i,3)/'trace.npz',allow_pickle=False) as z:x=z['states'][:19]
            assert hashlib.sha256(x.tobytes()).hexdigest()==old['obs19']
            f=model.features(x,old['alignment'],old['design'],cold)
            row=dict(i=i,x=f)
            for key,curve in model.infer(f,frozen,cold).items():
                val=model.project(curve,old['motion']['pose'],old['alignment'],cold)
                dec=model.apply(val,old)
                row[key]=dict(**dec,lon=curve.tolist())
                by[key].append(old|dec)
            output.append(row)
        truth=read(raw/'read/RESULT.json')
        count=stats.scalar if cold else stats.vector
        tables={k:count(truth,v) for k,v in by.items()}
        ref=read(raw/'recount/RESULT.json')
        frozen_stats=ref['stats'] if tag=='T1071' else ref['extra']['frozen']
        assert tables['I']['truth']==frozen_stats['truth']
        result[tag]=dict(rows=output,tables=tables)
    return result

def execute(role,d):
    if role in ('zero','verify'):return model.synthetic()
    if role in ('prefix','prefixqr'):
        pieces=workers.supervise(OUT/role,d,role,HERE)
        assert [p['cpu'] for p in pieces]==workers.topology()
        records=sorted([r for p in pieces for r in p['rows']],key=lambda r:r['i'])
        assert [r['i'] for r in records]==list(range(192))
        return records
    if role in ('solve','solveqr'):return develop(role=='solveqr')
    if role=='freeze':
        normal=s.end('solve');cold=s.end('solveqr')
        confirm(s.end('prefix'),s.end('prefixqr'));confirm(normal,cold)
        write(OUT/'FROZEN.json',dict(main=normal['folds'][3]['model'],qr=cold['folds'][3]['model']))
        return dict(sha=_sha(OUT/'FROZEN.json'),gpu=gpu_verify(normal),gates=normal['gates'])
    assert _sha(OUT/'FROZEN.json')==s.end('freeze')['sha']
    if role in ('revisit','revisitqr'):return revisit(role=='revisitqr')
    assert role=='audit'
    a=s.end('revisit');b=s.end('revisitqr')
    confirm(a,b)
    dev=s.end('solveqr')
    gates=check.gates(check.metrics(dev['rows'],True))
    assert gates==s.end('freeze')['gates']
    logs={k:ledger(OUT/k,read(OUT/k/'SAMPLING.json')) for k in ('prefix','prefixqr')}
    return dict(state='AUDIT_PASS',gates=gates,go_new_layout=all(gates.values()),metrics=dev['metrics'],
                retrospective={tag:w['tables'] for tag,w in b.items()},frozen=s.end('freeze'),ledger=logs,
                actor_updates=0,optimizer_steps=0,physics=0,solves_per_path=384,intercepts_per_path=128)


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
        workers.worker(sys.argv[2],int(sys.argv[3]),feature_worker)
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

