"""T1079 and T1080. New parameter fits only on development training rows."""
import os,sys,time,shutil,fcntl,traceback
from pathlib import Path
from unittest.mock import patch
import numpy as np
import t1079_dynamics as model
import t1076_counts as counts
import t1074_model as old
from t1078_audit import source
from t1078_verify import P,F,W,OLD,PIN,check
from t1074_develop import (PANELS,C,G,stats,ledger,R,D,E,s,t,mo,align,
    _sha,_retired,write,read,workers,base,guard,fixed,IdleGPU,confirm)
from t1071_reader import _receipt
HERE=Path(__file__).resolve()
OUT=s.pilot.OUT=R/'t1079_dynamics'
AUTH=s.pilot.AUTH=D/'T1079_DYNAMICS_AUTHORIZATION.json'
ROLES='zero verify prefix prefixqr proxy proxyqr solve solveqr freeze revisit revisitqr audit close'.split()
SRC=[HERE,E/'t1079_chain.sh',E/'t1079_dynamics.py',D/'T1079_DYNAMICS_PROTOCOL.md',E/'t1078_verify.py',
     E/'t1078_audit.py',D/'T1076_RESIDUAL_RESULTS.md',D/'T1078_WHEEL_PROTOCOL.md',E/'t1076_counts.py',
     E/'t1074_develop.py',E/'t1074_resources.py',E/'t1074_model.py',E/'t988_workers.py',E/'t1067_motion.py']
def prepare(dry):
    guard()
    assert not OUT.exists() and not AUTH.exists() and shutil.disk_usage(R).free>41*2**30
    assert workers._resources()[0]==workers.CORES and workers.available_gib()>=10
    check()
    assert _sha(P/'LOCAL_READBACK.json')=='557edd100b92ab459101224a605597d863a9424ff055555454cab8dff1390146'
    t.check_receipt(P/'LOCAL_READBACK.json')
    pins=dict(read(D/'T1078_WHEEL_AUTHORIZATION.json')['inputs'])
    files=SRC+[P/'LOCAL_READBACK.json']
    for root,name,a,b in PIN:files.extend([root/'LOCAL_READBACK.json',D/(name+'_AUTHORIZATION.json'),root/'audit/RESULT.json'])
    for root,roles in [(W,['prefix','prefixqr']),(F,['solve','solveqr','revisit','revisitqr']),
               (OLD,['prefix','prefixqr','revisit','revisitqr']),(C,['audit','estimate']),(G,['dev','devqr'])]:
        files.extend(root/role/'RESULT.json' for role in roles)
    for f in files:assert pins.setdefault(base.pin(f),_sha(f))==_sha(f)
    s.leases.verify_inputs(dict(inputs=pins))
    assert model.synthetic()['linear_identity'] and sum(k.endswith('/trace.npz') for k in pins)==320
    print('READY',len(pins),workers.available_gib(),flush=True)
    if dry:return
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),start_ns=time.time_ns(),
        inputs=pins,roles=ROLES,seconds=1800,bytes_max=96*2**20,cpus=workers.topology(),
        cohorts=[1048,1051,1054],outer=4,proxy_solves=8,reduced_rank_solves=36,rank=2,
        main='Multi',methods=list(model.METHODS),knots=[3.6,4.8,6.0],ridge=.01,threshold_m=.05,
        physics=0,actor_updates=0,optimizer_steps=0))
    OUT.mkdir()

def feature(tag,i,cold,ref):
    guard()
    f=source(tag,i)/'trace.npz'
    with np.load(f,allow_pickle=False) as z:x=z['states'][:19]
    d=align(x,cold)
    pre=old.features(x,d,mo.describe(x,cold)['x'],cold)
    assert ref['i']==i
    confirm(ref['x'],pre)
    return model.history(x,d['angles'],pre,cold)

def worker(work,d,role,slot):
    cold=role=='prefixqr'
    rows=read(OLD/role/'RESULT.json')
    items=[dict(i=i,x=feature('dev',i,cold,rows[i])) for i in range(slot,192,16)]
    return dict(cpu=workers.topology()[slot],items=items)

def labels(tag,cold):
    a=read(W/('prefixqr' if cold else 'prefix')/'RESULT.json')[tag]
    assert [v['i'] for v in a]==list(range(192 if tag=='dev' else 64))
    return model.channels(np.asarray([v['values'][6:] for v in a]),cold)
def data(cold):
    x=np.array([q['x'] for q in s.end('prefixqr' if cold else 'prefix')])
    y=labels('dev',cold)
    assert x.shape==(192,38) and y.shape==(192,12,5)
    return x,y
def splits():
    for b in range(4):
        tr=np.flatnonzero(np.arange(192)//64!=b)
        te=np.flatnonzero(np.arange(192)//64==b)
        assert not set(tr//8).intersection(te//8) and set(tr^2)==set(tr)
        yield tr,te

def measure(y,v,cold):
    result={}
    for name,idx in zip(['1048','1051','1054','all'],[slice(i,i+64) for i in (0,64,128)]+[slice(None)]):
        result[name]=model.score(y[idx],{k:z[idx] for k,z in v.items()},cold)
    return result
def proxy(cold):
    x,y=data(cold);folds=[];pred=[]
    for tr,te in splits():
        guard()
        m=model.learn_proxy(x[tr],y[tr],cold)
        folds.append(dict(train=tr.tolist(),model=m))
        if len(te):pred.append(model.proxy(x[te],m,cold))
    v={k:np.vstack([r[k] for r in pred]) for k in pred[0]}
    return dict(folds=folds,metrics=measure(y,v,cold),pred={k:j.tolist() for k,j in v.items()})

def gate(metrics,diag):
    d=diag['all'];group=metrics['all'];tab=group['table'];m=tab['Multi'];p=m['periods']
    # Maintain the previous joint criteria, with Multi replacing P.
    gates=counts.gates({k:z|dict(table=z['table']|dict(P=z['table']['Multi'])) for k,z in metrics.items()})
    for k in ('Direct','NoAux','Wheel'):
        v=tab[k]['periods']
        gates['beats_'+k]=p['full']['err']<v['full']['err'] and p['within']['err']<v['within']['err']
    gates['D_point']=d['Direct']['D']['step']['point']<d['Mean']['D']['step']['point']
    gates['D_late']=d['Direct']['D']['late']['response']<d['Direct']['D']['late']['zero']
    gates['W_late']=d['Direct']['W']['late']['response']<d['Direct']['W']['late']['zero']
    gates['late_direction_vs_old']=p['late']['direction']>tab['old']['periods']['late']['direction']
    return gates

def combine(x,models,proxy_pred,cold):
    p=model.predict(x,models,cold)
    p['Direct']=model.accumulated(proxy_pred['Direct'],cold)
    return p

def update(v,b,pose,alignment,cold):
    result={}
    for k in model.METHODS:
        z=np.array(b['lon'],copy=True)
        target=v[k][:,0]/1000.
        z[12:]+=target[-1]-z[11];z[:12]=target
        assert len(z)==32
        w=old.apply(old.project(z,pose,alignment,cold),b)
        assert w['adjusted'][1]==b['adjusted'][1] and w['calibrated'][1]==b['calibrated'][1]
        result[k]=dict(**w,lon=z.tolist())
    return result

def develop(cold):
    x,y=data(cold)
    part=s.end('proxyqr' if cold else 'proxy')
    prior=read(F/('solveqr' if cold else 'solve')/'RESULT.json')
    original=read(C/'audit/RESULT.json')['summary']['rows'] if cold else read(C/'estimate/RESULT.json')['rows']
    aligned=read(G/('devqr' if cold else 'dev')/'RESULT.json')
    folds=[];rows=[];pred=[]
    for b,(tr,te) in enumerate(splits()):
        guard()
        assert part['folds'][b]['train']==tr.tolist()
        m=model.fit(x[tr],y[tr],cold)
        folds.append(dict(train=tr.tolist(),model=m))
        if not len(te):continue
        v=combine(x[te],m,{'Direct':np.asarray(part['pred']['Direct'])[te]},cold);pred.append(v)
        for j,u in enumerate(te):
            guard();i=int(u)
            r=prior['rows'][i]
            assert r['i']==original[i]['i']==aligned[i]['i']==i
            np.testing.assert_allclose(y[i,:,0].cumsum(),np.array(r['target'])*1000,rtol=0,atol=1e-8)
            new=update({k:a[j] for k,a in v.items()},r['B'],original[i]['pose'],aligned[i]['d'],cold)
            rows.append({k:r[k] for k in ('i','truth','target','front','old','B','I','P')}|new)
    with patch.object(counts,'NAMES',('old','B','I','P',*model.METHODS)):met=counts.metrics(rows,cold)
    for label,tab in met.items():
        for k in ('old','B','I','P'):confirm(tab['table'][k],prior['metrics'][label]['table'][k])
    h={k:np.vstack([r[k] for r in pred]) for k in pred[0]}
    return dict(folds=folds,rows=rows,metrics=met,gates=gate(met,part['metrics']),
                accumulated={k:r.tolist() for k,r in h.items()})

def gpu_check(main,prox):
    with (R.parent/'.stage_gpu.lock').open('rb') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return dict(enabled=False,reason='busy')
        gpu=IdleGPU()
        if not gpu.meta['enabled']:return gpu.meta
        import torch
        tensor=lambda v:torch.as_tensor(np.asarray(v),dtype=torch.float64,device='cuda')
        def apply(x,m):
            return ((x-tensor(m['mx']))/tensor(m['sx']))@tensor(m['coef'])+tensor(m['bias'])
        x,_=data(False);n=0;err=0.
        for b,(tr,te) in enumerate(splits()):
            if not len(te):break
            gpu.check();a=tensor(x[te])
            for k,m in prox['folds'][b]['model'].items():
                v=apply(a if k=='Direct' else a[:,model.KEEP],m).reshape(-1,12,5)
                z=tensor(np.array(prox['pred'][k])[te])
                err=max(err,torch.max(abs(v-z)).item());n+=v.numel()
            for k,ms in main['folds'][b]['model'].items():
                step,d=model.config(k)
                w=[apply(a[:,model.KEEP] if k=='Blind' else a,m).reshape(-1,step,d) for m in ms]
                v=w[0] if step==12 else torch.cat((w[0],w[1]+w[0][:,-1:]),1)
                z=tensor(np.array(main['accumulated'][k])[te])
                err=max(err,torch.max(abs(v-z)).item());n+=v.numel()
            gpu.check()
        assert err<1.e-8
        return dict(**gpu.meta,coordinates=n,max_mm=err)

def revisit(cold):
    frozen=read(OUT/'FROZEN.json')['qr' if cold else 'main']
    prev=read(OLD/('revisitqr' if cold else 'revisit')/'RESULT.json')
    result={}
    for tag,(h,raw,src) in PANELS.items():
        p=read(h/'cold_forecast/RESULT.json') if cold else read(h/'FORECAST.json')['rows']
        prior=prev[tag]['rows']
        x=np.array([feature(tag,i,cold,row) for i,row in enumerate(prior)])
        pred=model.proxy(x,frozen['proxy'],cold)
        v=combine(x,frozen['model'],pred,cold)
        out=[];methods={k:[] for k in model.METHODS}
        for i,w in enumerate(p):
            guard()
            a=w if tag=='T1071' else w|w['frozen']
            b=prior[i]['B']
            assert a['adjusted'][1]==b['adjusted'][1]
            add=update({k:c[i] for k,c in v.items()},b,a['motion']['pose'],a['alignment'],cold)
            for k,item in add.items():methods[k].append(a|item)
            out.append(dict(i=i,x=x[i].tolist(),**add))
        ref=read(raw/'read/RESULT.json')
        fn=stats.scalar if cold else stats.vector
        tab={k:fn(ref,z) for k,z in methods.items()}
        assert all(v['truth']==prev[tag]['tables']['I']['truth'] and not v['missing'] for v in tab.values())
        result[tag]=dict(rows=out,tables=tab,proxy=model.score(labels(tag,cold),pred,cold),
                         accumulated={k:r.tolist() for k,r in v.items()})
    return result

def execute(role,d):
    if role in ('zero','verify'):return model.synthetic()
    if role in ('prefix','prefixqr'):
        chunks=workers.supervise(OUT/role,d,role,HERE)
        assert [v['cpu'] for v in chunks]==workers.topology()
        items=sorted([r for v in chunks for r in v['items']],key=lambda r:r['i'])
        assert [r['i'] for r in items]==list(range(192))
        return items
    if role in ('proxy','proxyqr'):return proxy(role=='proxyqr')
    if role in ('solve','solveqr'):return develop(role=='solveqr')
    if role=='freeze':
        a=s.end('solve');b=s.end('solveqr');p=s.end('proxy');q=s.end('proxyqr')
        confirm(s.end('prefix'),s.end('prefixqr'));confirm(p,q);confirm(a,b)
        frozen={}
        for name,r,u in [('main',a,p),('qr',b,q)]:
            frozen[name]=dict(proxy=u['folds'][3]['model'],model=r['folds'][3]['model'])
        write(OUT/'FROZEN.json',frozen)
        return dict(sha=_sha(OUT/'FROZEN.json'),gpu=gpu_check(a,p),gates=a['gates'])
    assert _sha(OUT/'FROZEN.json')==s.end('freeze')['sha']
    if role in ('revisit','revisitqr'):return revisit(role=='revisitqr')
    assert role=='audit'
    a=s.end('revisit');b=s.end('revisitqr');confirm(a,b)
    dev=s.end('solveqr');proxy_metrics=s.end('proxyqr')['metrics']
    with patch.object(counts,'NAMES',('old','B','I','P',*model.METHODS)):met=counts.metrics(dev['rows'],True)
    gates=gate(met,proxy_metrics)
    assert gates==s.end('freeze')['gates']
    logs={k:ledger(OUT/k,read(OUT/k/'SAMPLING.json')) for k in ('prefix','prefixqr')}
    return dict(state='AUDIT_PASS',gates=gates,go_new_layout=all(gates.values()),metrics=met,proxy=proxy_metrics,
                retrospective={tag:w['tables'] for tag,w in b.items()},frozen=s.end('freeze'),ledger=logs,
                actor_updates=0,optimizer_steps=0,physics=0,solves_per_path=44)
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

