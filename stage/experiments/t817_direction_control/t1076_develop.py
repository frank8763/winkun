"""T1076 single bounded nested-regression service. No new simulator activity."""
import fcntl,os,sys,time,traceback,shutil
from pathlib import Path
import numpy as np
import t1076_model as model
import t1076_counts as counts
import t1074_model as old
from t1074_develop import (PANELS,C,G,OUT as PRIOR,AUTH as REG,stats,ledger,R,D,E,s,t,
    _sha,_retired,write,read,workers,base,guard,fixed,IdleGPU,confirm)
from t1071_reader import _receipt
HERE=Path(__file__).resolve()
OUT=s.pilot.OUT=R/'t1076_residual'
AUTH=s.pilot.AUTH=D/'T1076_RESIDUAL_AUTHORIZATION.json'
ROLES=['zero','verify','prefix','prefixqr','solve','solveqr','freeze','revisit','revisitqr','audit','close']
SRC=[HERE,E/'t1076_chain.sh',E/'t1076_model.py',E/'t1076_counts.py',D/'T1076_RESIDUAL_PROTOCOL.md',
     D/'T1075_MOTION_RESULTS.md',D/'T1074_SEPARATE_RESULTS.md',E/'t1074_develop.py',E/'t1074_resources.py',
     E/'t1074_model.py',E/'t1074_metrics.py',REG,D/'T1075_MOTION_CHECK_AUTHORIZATION.json']
def prepare(dry):
    guard()
    assert not OUT.exists() and not AUTH.exists() and shutil.disk_usage(R).free>41*2**30
    assert workers._resources()[0]==workers.CORES and workers.available_gib()>=10
    pins=dict(read(REG)['inputs'])
    files=list(SRC)
    for root,reg,sha in [(PRIOR,REG,'48001ec4e3f1581b303a30411e720d758e5584fbc1df3fdac0aaccaf1b057a88'),
                   (R/'t1075_motion',SRC[-1],'fb293ee47a1654a0a7cc095736b0a28a4c69821968104a52cd1e20c419781286')]:
        assert _receipt(root,reg,guard)['sha256']==sha
        a=read(reg);assert _retired(a['service_pid'],a['service_ticks'])
        files += [root/'LOCAL_READBACK.json',root/'audit/RESULT.json']
        for f in root.rglob('START.json'):
            w=read(f);assert _retired(w['pid'],w['ticks']) and read(f.parent/'END.json')['state']=='PASS'
    paper=R/'t1075_paper/LOCAL_READBACK.json'
    assert _sha(paper)=='89eb070d29484a7cc8038490f36754037f76dc1658f659f5885a3eb9eaa96172'
    t.check_receipt(paper)
    files+=[paper,PRIOR/'FROZEN.json',*[PRIOR/k/'RESULT.json' for k in ('prefix','prefixqr','solve','solveqr','revisit','revisitqr')]]
    for f in files:assert pins.setdefault(base.pin(f),_sha(f))==_sha(f)
    s.leases.verify_inputs(dict(inputs=pins))
    assert model.synthetic()['inner_isolated']
    assert len(model.FAMILIES)==72 and len(set(model.FAMILIES))==72
    print('READY',len(pins),workers.available_gib(),flush=True)
    if dry:return
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),start_ns=time.time_ns(),
        inputs=pins,roles=ROLES,seconds=1800,bytes_max=96*2**20,cpus=workers.topology(),
        cohorts=[1048,1051,1054],outer=4,inner=72,inner_fits=864,correction_fits=64,
        main='P',ablation=['R','T'],knots=[3.6,4.8,6.0],ridge=.01,threshold_m=.05,
        physics=0,actor_updates=0,optimizer_steps=0))
    OUT.mkdir()

def data(cold):
    suffix='qr' if cold else ''
    d=read(PRIOR/('solve'+suffix)/'RESULT.json')
    f=read(PRIOR/('prefix'+suffix)/'RESULT.json')
    assert [v['i'] for v in f]==[v['i'] for v in d['rows']]==list(range(192))
    x=np.array([v['x'] for v in f])
    src=read(C/('labels' if cold else 'observations')/'RESULT.json')
    y=np.stack([np.array(v['poses'][0])[:12,0] for v in src])
    np.testing.assert_allclose(y,[v['target'] for v in d['rows']],rtol=0,atol=1.e-11)
    assert np.isfinite(y).all() and x.shape==(192,29)
    return d,x,y

def worker(work,d,role,slot):
    cold=role=='prefixqr'
    guard()
    _,x,y=data(cold)
    items=[]
    for b,f in model.FAMILIES[slot::16]:
        guard()
        items.append(model.inner(x,y,b,f,cold))
    return dict(cpu=workers.topology()[slot],items=items)

def check_inner(items):
    assert [(row['b'],row['f']) for row in items]==model.FAMILIES
    for v in items:
        b=v['b'];f=v['f']
        assert v['train']==[i for i in range(192) if i//64!=b and i//8!=f]
        assert v['test']==list(range(8*f,8*f+8))
        assert np.isfinite(v['pred']).all() and np.shape(v['pred'])==(8,12)

def update(f,prior,pred,pose,alignment,cold):
    curves=model.predict(f,pred['B']['lon'],prior,pred['model'],cold)
    out={}
    for k,z in curves.items():
        v=old.project(z,pose,alignment,cold)
        result=old.apply(v,pred['B'])
        out[k]=dict(**result,lon=z.tolist())
    return out

def develop(cold):
    prior,x,y=data(cold)
    inners=s.end('prefixqr' if cold else 'prefix')
    check_inner(inners)
    original=read(C/'audit/RESULT.json')['summary']['rows'] if cold else read(C/'estimate/RESULT.json')['rows']
    aligned=read(G/('devqr' if cold else 'dev')/'RESULT.json')
    folds=[];rows=[]
    for b,fold in enumerate(prior['folds']):
        guard()
        ids=np.flatnonzero(np.arange(192)//64!=b)
        assert list(ids)==fold['train']
        parts=[v for v in inners if v['b']==b]
        assert [i for v in parts for i in v['test']]==ids.tolist()
        p=np.vstack([v['pred'] for v in parts])
        m=model.fit(x[ids],y[ids],p,fold['model'],cold)
        folds.append(dict(b=b,model=m))
        for u in np.flatnonzero(np.arange(192)//64==b):
            guard();i=int(u)
            row=prior['rows'][i]
            assert row['i']==original[i]['i']==aligned[i]['i']==i
            new=update(x[i],fold['model'],dict(B=row['B'],model=m),original[i]['pose'],aligned[i]['d'],cold)
            rows.append({k:row[k] for k in ('i','truth','target','front','old','B','I')}|new)
    met=counts.metrics(rows,cold)
    for name,tab in met.items():
        for k in ('old','B','I'):
            z=tab['table'][k];v=prior['metrics'][name]['table'][k]
            np.testing.assert_allclose([z['point'],z['periods']['full']['err'],z['front']],[v['absolute'],v['change'],v['front_mae']],rtol=0,atol=1.e-9)
            assert z['kept']==v['kept'] and z['false']==v['false']
    return dict(folds=folds,rows=rows,metrics=met,gates=counts.gates(met))

def gpu_check(main):
    with (R.parent/'.stage_gpu.lock').open('rb') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return dict(enabled=False,reason='busy')
        gpu=IdleGPU()
        if not gpu.meta['enabled']:return gpu.meta
        import torch
        def tensor(v):return torch.as_tensor(np.asarray(v),dtype=torch.float64,device='cuda')
        prior,x,y=data(False)
        for b in range(3):
            gpu.check()
            ids=slice(b*64,b*64+64)
            m=main['folds'][b]['model']
            base=tensor([z['B']['lon'] for z in main['rows'][ids]])
            a=tensor(model.motion(x[ids],prior['folds'][b]['model']))
            drift=base[:,:12]-tensor(model.N[:12])
            u=torch.stack((drift[:,5],drift[:,11]-drift[:,5]),1)
            f=torch.cat([torch.ones_like(u[:,:1]),(u-tensor(m['mu']))/tensor(m['sd'])],1)
            t=a@tensor(m['T'])@tensor(model.H).T
            for k,v in dict(R=a@tensor(m['R']),T=t,P=t+f@tensor(m['P'])@tensor(model.H).T).items():
                pred=base+torch.cat((v,v[:,-1:].expand(-1,20)),1)
                np.testing.assert_allclose(pred.cpu().numpy(),[q[k]['lon'] for q in main['rows'][ids]],atol=1.e-10,rtol=0)
        gpu.check()
        return dict(**gpu.meta,knots=192*3*32)

def revisit(cold):
    frozen=read(OUT/'FROZEN.json')['qr' if cold else 'main']
    prev=read(PRIOR/('revisitqr' if cold else 'revisit')/'RESULT.json')
    result={}
    for tag,(h,raw,source) in PANELS.items():
        p=read(h/'cold_forecast/RESULT.json') if cold else read(h/'FORECAST.json')['rows']
        out=[];methods={k:[] for k in model.NEW}
        ref=read(raw/'read/RESULT.json')
        for i,v in enumerate(p):
            guard()
            a=v if tag=='T1071' else v|v['frozen']
            row=prev[tag]['rows'][i]
            assert row['i']==i and a['adjusted'][1]==row['B']['adjusted'][1]
            add=update(row['x'],frozen['prior'],dict(B=row['B'],model=frozen['model']),a['motion']['pose'],a['alignment'],cold)
            for k,item in add.items():
                assert item['adjusted'][1]==a['adjusted'][1]
                methods[k].append(a|item)
            out.append(dict(i=i,**add))
        fn=stats.scalar if cold else stats.vector
        tab={k:fn(ref,z) for k,z in methods.items()}
        assert all(v['truth']==prev[tag]['tables']['I']['truth'] and not v['missing'] for v in tab.values())
        result[tag]=dict(rows=out,tables=tab)
    return result

def execute(role,d):
    if role in ('zero','verify'):return model.synthetic()
    if role in ('prefix','prefixqr'):
        chunks=workers.supervise(OUT/role,d,role,HERE)
        assert [v['cpu'] for v in chunks]==workers.topology()
        items=sorted([r for v in chunks for r in v['items']],key=lambda r:(r['b'],r['f']))
        check_inner(items)
        return items
    if role in ('solve','solveqr'):return develop(role=='solveqr')
    if role=='freeze':
        a=s.end('solve');b=s.end('solveqr')
        confirm(s.end('prefix'),s.end('prefixqr'));confirm(a,b)
        frozen={}
        for name,r in [('main',a),('qr',b)]:
            p=read(PRIOR/'FROZEN.json')[name]
            frozen[name]=dict(prior={k:p[k] for k in ('level','norm')},model=r['folds'][3]['model'])
        write(OUT/'FROZEN.json',frozen)
        return dict(sha=_sha(OUT/'FROZEN.json'),gpu=gpu_check(a),gates=a['gates'])
    assert _sha(OUT/'FROZEN.json')==s.end('freeze')['sha']
    if role in ('revisit','revisitqr'):return revisit(role=='revisitqr')
    assert role=='audit'
    a=s.end('revisit');b=s.end('revisitqr')
    confirm(a,b)
    dev=s.end('solveqr')
    gates=counts.gates(counts.metrics(dev['rows'],True))
    assert gates==s.end('freeze')['gates']
    logs={k:ledger(OUT/k,read(OUT/k/'SAMPLING.json')) for k in ('prefix','prefixqr')}
    return dict(state='AUDIT_PASS',gates=gates,go_new_layout=all(gates.values()),metrics=dev['metrics'],
                retrospective={tag:w['tables'] for tag,w in b.items()},frozen=s.end('freeze'),ledger=logs,
                actor_updates=0,optimizer_steps=0,physics=0,solves_per_path=928,inner=72)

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
