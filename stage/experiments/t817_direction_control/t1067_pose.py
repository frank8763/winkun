"""T1067. Grouped out-of-batch pose forecasting, independent verification and freeze."""
import os,sys,time,traceback,fcntl,shutil,math
from pathlib import Path
import numpy as np
from t1066_reader import R,D,E,ROOT,read,write,t,s,base,fixed,workers,guard,_ledger,_sha,_retired,IdleGPU,_unpack
from t1035_risk import confirm
import t1067_motion as mo
OUT=s.pilot.OUT=R/'t1067_pose'
AUTH=s.pilot.AUTH=D/'T1067_POSE_AUTHORIZATION.json'
HERE=Path(__file__).resolve()
DEV=[1048,1051,1054]
FILES=[HERE,D/'T1067_POSE_PROTOCOL.md',E/'t1067_chain.sh',E/'t1067_motion.py',D/'T1058_FACTOR_SOURCES.md',
       *[E/(p+'.py') for p in ('t1066_reader','t1065_margin','t1057_risk','t1005_beams','t1035_risk','t1006_readback','t969_analysis','t990_confirm','t988_workers','t934_workers','t905_panel','t913_pilot','t917_learn','t1026_early','t992_trial')],
       Path(fixed.base.resources.resource_isolation.__file__),Path(s.leases.__file__)]
ROLES=['zero','verify','observations','raw','estimate','labels','cold','audit','close']
TASKS=[(b,g) for b in range(4) for g in [*range(24),-1] if g//8!=b]
assert len(TASKS)==76
def synthetic():
    rnd=np.random.default_rng(1067)
    x=rnd.standard_normal((80,26));y=mo.BASE+rnd.normal(0,.002,(80,2,32,3))
    y[:5,1,15:]=np.nan
    r=dict(origin=[.15,.01,.035],people=[[1.1,.08,-.24,.22],[-.51,-.56,.28,.22]],x=x[76].tolist())
    out=[]
    for cold in (False,True):
        m=mo.fit(x,y,np.arange(72),cold)
        m0=mo.project(r,m,cold,False);out.append(m0)
        p,scale=mo.infer(r,m,cold)
        np.testing.assert_allclose(mo.interp(p,cold)[:,9::10],p,atol=1e-12)
        assert scale>1 and p.shape==(2,32,3)
        assert m['n'][1][14:16]==[72,67]
        v=mo.decide(dict(value=[.05,.07,.06,.061],scale=1.),dict(components=[.3,.3],buffer=[0.,0.]),[0.]*4)
        assert v['calibrated']==[False,True]
    confirm(*out)
    return dict(ok=True,synthetic=True)
def ep(n,i,h):
    b,a=divmod(i if h==0 else 2*i+1,16)
    return R/f't{n}_factor'/('sequence' if h==0 else 'measure')/f'slot{(a-b)%16}'/str(b)
def prepare(dry):
    assert not OUT.exists() and not AUTH.exists() and workers._resources()[0]==workers.CORES
    assert workers.available_gib()>=10 and shutil.disk_usage(R).free>41*2**30
    spec=D/'T1057_SPLIT_AUTHORIZATION.json'
    assert _sha(spec)=='2b7bfbb5d8093aea366618255d161948daf3ba0e67337575a6f92bd853ee88d5'
    saved=read(spec)['inputs']
    fs=FILES+[spec,D/'T1066_CROSS_RESULTS.md',D/'T1065_CAL_RESULTS.md',D/'T1065_CAL_PROTOCOL.md']
    for n,digest in [('t1057_split','ffddc3e8174ab6ebf1dfeba8cf1e4caffd9ceca5916e7877ac7c73c4ea19e044'),
                     ('t1065_cal','eba3781c1ea6332d0f3ff8320f632cf166dd690d4d3501d01208d759a7e1e933'),
                     ('t1066_paper','8f7a1c5419f2226894c58e898407c47df60e5046c4a84e5c0880582074790167')]:
        path=R/n/'LOCAL_READBACK.json'
        assert _sha(path)==digest;t.check_receipt(path);fs.append(path)
    for n in DEV:
        for root in [R/f't{n}_factor',R/f't{n+1}_response']:
            guard();rec=root/'LOCAL_READBACK.json';assert _sha(rec)==saved[base.pin(rec)]
            t.check_receipt(rec);fs.append(rec)
            for f in root.rglob('START.json'):
                a=read(f);assert _retired(a['pid'],a['ticks'])
        fs.append(R/f't{n+1}_response/read/RESULT.json')
        for i in range(64):
            for h in [0,1]:
                u=ep(n,i,h);v=read(u/'DONE.json')
                assert v['key']==f'L{i:02d}' and v['arm']==('unbraked','advance')[h]
                fs.extend(u/k for k in ['DONE.json','trace.npz','physics.f64.z'])
    for num,tag in [(1065,'CAL'),(1066,'CROSS')]:
        a=read(D/f'T{num}_{tag}_AUTHORIZATION.json');assert _retired(a['service_pid'],a['service_ticks'])
    fs+=[R/'t1057_split'/k for k in ('vector.json','scalar.json')]
    fs+=[R/'t1065_cal'/k for k in ('estimate/RESULT.json','audit/RESULT.json','BUFFER.json')]
    pins={base.pin(p):_sha(p) for p in fs}
    assert synthetic()
    print('READY',len(pins),flush=True)
    if dry:return
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),start_ns=time.time_ns(),inputs=pins,
      cpus=workers.topology(),roles=ROLES,actor_updates=0,optimizer_steps=0,batches=DEV,solves_per_path=4864,
      seconds=1800,bytes_max=128*2**20,physics=0,threshold_m=.05,ridge=.01,main_steps=12))
    OUT.mkdir()
def sample(n,i,cold,row):
    poses=[];valid=[];futures=[];truth=[];obs=None
    for h in [0,1]:
        u=ep(n,i,h);v=read(u/'DONE.json');y=row['arms'][3-h]
        assert v['key']==f'L{i:02d}' and v['arm']==y['arm']==('unbraked','advance')[h]
        assert v['steps']==y['steps']>3000 and v['hashes']['trace.npz']==_sha(u/'trace.npz')
        with np.load(u/'trace.npz',allow_pickle=False) as z:
            x=z['states'][:19].copy()
            if h==0:obs=x
            else:assert np.array_equal(x,obs)
            assert np.array_equal(x[1:,117:119],z['actions'][:18])
            k=min(32,(v['steps']-1)//100-18)
            if cold:tr=z['poses'][18:19+k].copy()
            else:
                b=np.frombuffer(_unpack(u,v,'physics.f64',136),'<f8').reshape(-1,17)
                assert len(b)==v['steps']
                tr=b[1799:1800+k*100:100,:3]
            assert tr.shape==(k+1,3) and k>=12
            poses.append(mo.target(tr,cold).tolist())
        futures+=y['future'];truth.append(y['outcome']=='arrival' and min(y['gap'])>=.05)
        assert truth[-1]==y['clear']
    assert row['i']==i and row['family']==i//8
    d=mo.describe(obs,cold);assert d is not None
    return dict(i=64*DEV.index(n)+i,d=d,poses=poses,future=futures,truth=truth)
def worker(work,spec,role,slot):
    cold=role in ['labels','cold'];rows=[]
    if role in ['observations','labels']:
        for n in DEV:
            y=read(R/f't{n+1}_response/read/RESULT.json')
            for i in range(slot,64,16):
                guard();rows.append(sample(n,i,cold,y[i]))
    else:
        data=s.end('labels' if cold else 'observations')
        x=np.array([r['d']['x'] for r in data]);Y=np.full((192,2,32,3),np.nan)
        for r in data:
            for h,v in enumerate(r['poses']):Y[r['i'],h,:len(v)]=v
        assert x.shape==(192,26) and np.isfinite(Y[:,:,:12]).all()
        group=np.arange(192)//8
        for j in range(slot,len(TASKS),16):
            guard();b,g=TASKS[j];ids=np.flatnonzero((group//8!=b)&(group!=g))
            test=np.flatnonzero(group==g if g!=-1 else group//8==b)
            assert not np.intersect1d(ids,test).size and len(ids)==(192 if b==3 else 128)-(8 if g!=-1 else 0)
            m=mo.fit(x,Y,ids,cold)
            pred=[dict(i=int(i),**mo.project(data[i]['d'],m,cold,g==-1)) for i in test]
            rows.append(dict(i=j,b=b,g=g,train=ids.tolist(),pred=pred,model=m if g==-1 else None))
    return dict(rows=rows,cpu=workers.topology()[slot])
def metrics(data,rows):
    assert len(rows)==len(data)
    tab={}
    y=np.array([v['truth'] for v in data])
    for k in ['old','new','point']:
        v=np.array([r[k] for r in rows]);tab[k]=dict(kept=(y&v).sum(0).tolist(),false=(~y&v).sum(0).tolist(),exact=int((v==y).all(1).sum()))
    obs=np.array([[np.array(p[:12]) for p in r['poses']] for r in data])
    for name,p in [('straight',mo.BASE[None,:,:12]),('forecast',np.asarray([r['pose'] for r in rows])[:,:,:12])]:
        delta=(p-obs)*1000
        tab[name]=dict(axis=abs(delta).mean((0,2)).tolist(),ade=np.linalg.norm(delta[:,:,:,:2],axis=3).mean((0,2)).tolist(),fde=np.linalg.norm(delta[:,:,-1,:2],axis=2).mean(0).tolist())
    target=np.array([v['future'] for v in data])
    tab['mae']={k:(abs(np.array([r[k] for r in rows])-target).mean(0)*1000).tolist() for k in ['geo','long','turn','value','prior']}
    tab.update(positive=y.sum(0).tolist(),n=len(y))
    return tab
def aggregate(cold):
    data=s.end('labels' if cold else 'observations');jobs=s.end('cold' if cold else 'raw')
    old=read(R/'t1057_split'/('scalar.json' if cold else 'vector.json'))['output']
    cal=read(R/'t1065_cal/estimate/RESULT.json')['folds']
    assert len(data)==192 and len(jobs)==76
    folds=[];overall=[]
    for b in range(4):
        guard();m=old['folds'][str(b)];sub=[r for r in jobs if r['b']==b]
        train=sorted([z for r in sub if r['g']!=-1 for z in r['pred']],key=lambda z:z['i'])
        assert [r['i'] for r in train]==[i for i in range(192) if i//64!=b]
        qs=[];profile=[]
        for k in range(4):
            neg=[row for row in train if data[row['i']]['future'][k]<.05]
            cross=[row for row in neg if row['value'][k]>=.05]
            risk=[(row['value'][k]-.05)/row['scale'] for row in neg]
            q=max([0.]+risk) if neg else m['model'][k+2]['q']
            qs.append(q);profile.append(dict(bad=len(neg),groups=sorted({r['i']//8 for r in cross}),cross=len(cross),q=q))
        rows=[]
        assert sub[-1]['g']==-1
        for r in sub[-1]['pred']:
            i=r['i'];u=i%64
            prior=dict(**m['hold'][u],**cal[str(b)]['pred'][u])
            confirm(data[i]['d']['features'],old['features'][i])
            new=mo.decide(r,prior,qs)
            rows.append(dict(**r,old=prior['calibrated'],new=new['calibrated'],point=new['point'],prior=prior['components'][2:],adjusted=new['adjusted']))
        if b<3:
            met=metrics(data[64*b:64*b+64],rows);overall+=rows
            assert met['old']==cal[str(b)]['new']
            folds.append(dict(q=qs,profile=profile,metrics=met))
        else:full=dict(q=qs,profile=profile)
    m=metrics(data,overall)
    cases={str(i):overall[b*64+i]['new']==data[b*64+i]['truth'] for b,i in [(2,43),(2,47),(0,63)]}
    safe=all(not any(r['metrics']['new']['false']) and all(n and 10*k>=9*n for k,n in zip(r['metrics']['new']['kept'],r['metrics']['positive'])) for r in folds)
    return dict(folds=folds,rows=overall,metrics=m,full=full,cases=cases,
        position=all(a<b for a,b in zip(m['forecast']['ade'],m['straight']['ade'])),
        clearance=all(m['mae']['value'][j]<m['mae']['prior'][j] for j in (0,3)),safety=safe and all(cases.values()))
def gpucheck(summary):
    with (R.parent/'.stage_gpu.lock').open('rb') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return dict(enabled=False,reason='busy')
        gpu=IdleGPU()
        if gpu.meta['enabled']:
            import torch
            jobs=s.end('raw');data=s.end('observations')
            T=lambda a:torch.as_tensor(np.asarray(a),device='cuda',dtype=torch.float64)
            for b in range(3):
                gpu.check();m=next(z['model'] for z in jobs if z['b']==b and z['g']==-1)
                points=data[b*64:b*64+64];x=T([z['d']['x'] for z in points])
                z=torch.cat([torch.ones_like(x[:,:1]),(x-T(m['mu']))/T(m['sd'])],1)
                y=T(mo.BASE)+torch.einsum('nc,abcd->nabd',z,T(m['weights']))
                np.testing.assert_allclose(y.cpu().numpy(),[r['pose'] for r in summary['rows'][b*64:b*64+64]],rtol=0,atol=1e-9)
                error=y[:,:,:12]-T([[v[:12] for v in r['poses']] for r in points])
                ade=torch.linalg.vector_norm(error[:,:,:,:2],dim=-1).mean((0,2))*1000
                np.testing.assert_allclose(ade.cpu().numpy(),summary['folds'][b]['metrics']['forecast']['ade'],atol=1e-8,rtol=0)
            gpu.check();gpu.meta.update(poses=192*2*32)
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
        assert sum(f.stat().st_size for f in files)<126*2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json');return
    def execute():
        if role in ('zero','verify'):return synthetic()
        if role in ('observations','labels','raw','cold'):
            blocks=workers.supervise(OUT/role,spec,role,HERE)
            assert [v['cpu'] for v in blocks]==workers.topology()
            rows=sorted([r for v in blocks for r in v['rows']],key=lambda x:x['i'])
            assert [r['i'] for r in rows]==list(range(192 if role in ('observations','labels') else 76))
            return rows
        if role=='estimate':return aggregate(False)
        for a,b in [('observations','labels'),('raw','cold')]:confirm(s.end(a),s.end(b))
        summary=aggregate(True);orig=s.end('estimate');confirm(summary,orig)
        for a,b in zip(summary['rows'],orig['rows'],strict=True):
            assert a['new']==b['new'] and a['point']==b['point']
        frozen={key:dict(model=s.end(role)[-1]['model'],q=v['full']['q']) for key,role,v in [('main','raw',orig),('check','cold',summary)]}
        write(OUT/'FROZEN.json',dict(**frozen,history_sha=_sha(R/'t1065_cal/BUFFER.json'),threshold_m=.05))
        logs={k:_ledger(OUT/k,read(OUT/k/'SAMPLING.json')) for k in ['observations','raw','labels','cold']}
        return dict(state='AUDIT_PASS',summary=summary,ledger=logs,gpu=gpucheck(orig),solves_per_path=4864,
          frozen_sha=_sha(OUT/'FROZEN.json'),physics=0,actor_updates=0,optimizer_steps=0)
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
