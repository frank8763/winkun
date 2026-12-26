"""T967. Whole-prefix grouped, cross-fitted response surfaces. No simulation or Actor update."""
import sys,time,os,math,fcntl,hashlib,traceback
from pathlib import Path
import numpy as np
from t952_trial import read,write,fixed,base,t,smt,leases,cal
from t962_paper_check import available
HERE=Path(__file__).resolve()
PRE=fixed.RUNS/'t966_control'
OUT=fixed.RUNS/'t967_readout'
AUTH=base.DOC/'T967_READOUT_AUTHORIZATION.json'
ARMS=['brake_minus','brake_plus','drive_minus','drive_plus']
NAMES=['history','last']
SOURCES=base.DOC/'T967_READOUT_SOURCES.md'
PROTO=base.DOC/'T967_READOUT_PROTOCOL.md'
CHAIN=HERE.with_name('t967_chain.sh')
def features(h,name):
    assert h.shape==(11,120) and np.isfinite(h).all()
    x=h.astype(float) if name=='history' else h[-1:].astype(float)
    z=np.pad(1-x[:,:48],((0,0),(1,1)))
    rays=(z[:,:-2]+2*z[:,1:-1]+z[:,2:])/4
    return np.hstack([rays,x[:,48:57],x[:,117:119]]).ravel()
def infer(x,y,z,guard,check):
    guard()
    dist=((x[:,None]-x[None,:])**2).sum(2)
    scale=float(np.median(dist[dist>0]));assert scale>0 and np.isfinite(scale)
    tr=np.exp(-dist/scale)+.1*np.eye(len(x))
    a=y.mean(0)
    alpha=np.linalg.solve(tr,y-a)
    guard()
    cross=np.exp(-((z[:,None]-x[None,:])**2).sum(2)/scale)
    p=cross@alpha+a
    avg=np.broadcast_to(p.mean(1,keepdims=True),p.shape)
    predictions=dict(blind=avg,additive=avg+(a-a.mean()),conditioned=p)
    if check:
        # Direct Euclidean norms, scalar contrast reconstruction and Cholesky solve.
        def D(u,v):return math.dist(u,v)**2
        v=np.median([d for i,row in enumerate(x) for r in x[:i] if (d:=D(row,r))>0])
        assert abs(v-scale)<1.e-10
        mat=np.array([[math.exp(-D(u,r)/v) for r in x] for u in x])
        L=np.linalg.cholesky(mat+.1*np.eye(len(x)))
        b=np.linalg.solve(L.T,np.linalg.solve(L,y-a))
        independent=np.asarray([[math.exp(-D(u,r)/v) for r in x] for u in z])@b+a
        np.testing.assert_allclose(p,independent,rtol=0,atol=1.e-10)
        for i,row in enumerate(independent):
            for j in range(4):
                assert abs(avg[i,j]-math.fsum(row)/4)<1.e-10
                assert abs(predictions['additive'][i,j]-math.fsum(row)/4-a[j]+math.fsum(a)/4)<1.e-10
    return dict(scale=scale,alpha=alpha.tolist(),offset=a.tolist()),{k:v.tolist() for k,v in predictions.items()}
def verify():
    cal.resource();smt.topology()
    assert os.sched_getaffinity(0)=={14}
    h=np.arange(11*120,dtype='f4').reshape(11,120)/1440
    alt=h.copy();alt[:-1]=0.
    assert np.array_equal(features(h,'last'),features(alt,'last'))
    assert not np.array_equal(features(h,'history'),features(alt,'history'))
    alt=h.copy();alt[:,57:117]=2.;alt[:,-1]=6.
    assert np.array_equal(features(h,'history'),features(alt,'history'))
    ar=np.array([[0.,0.],[1.,1.],[2.,1.],[.5,2.]])
    y=np.arange(16).reshape(4,4)*.01
    m,p=infer(ar,y,ar[:1],lambda:None,True)
    assert np.allclose(p['conditioned'],p['additive'])
    return dict(history_dim=649,last_dim=59,synthetic=True,shared_mean=True,check_cholesky=True)
def register():
    assert not AUTH.exists() and not OUT.exists()
    t.check_receipt(PRE/'LOCAL_READBACK.json')
    verdict=read(PRE/'audit/RESULT.json')
    assert verdict['state']=='AUDIT_PASS' and verdict['passed'] and verdict['missing']==0
    assert fixed.sha(PRE/'score/RESULT.json')==verdict['score_sha']
    assert fixed.base.service.startticks(875623)!='35862866'
    for p in PRE.rglob('START.json'):
        r=read(p);assert fixed.base.service.startticks(r['pid'])!=r['ticks']
    files=[HERE,Path(smt.__file__),Path(leases.__file__),HERE.with_name('t962_paper_check.py'),CHAIN,
        PROTO,SOURCES,base.DOC/'T966_CONTROL_AUTHORIZATION.json',base.DOC/'T966_CONTROL_PROTOCOL.md',
        PRE/'measure/RESULT.json',PRE/'score/RESULT.json',PRE/'audit/RESULT.json',PRE/'LOCAL_READBACK.json']
    prev={x['path']:x['sha256'] for x in read(PRE/'LOCAL_READBACK.json')['members']}
    traces=sorted((PRE/'measure').glob('slot*/*/trace.npz'));assert len(traces)==256
    files+=traces
    pins={base.pin(f):fixed.sha(f) for f in files}
    for f in [*traces,PRE/'measure/RESULT.json',PRE/'score/RESULT.json',PRE/'audit/RESULT.json']:
        assert pins[base.pin(f)]==prev[base.pin(f)]
    d=dict(inputs=pins,preflight=verify(),cpus=smt.topology(),fold_size=8,solves=16,discarded=16,
           actor_updates=0,physics=0,limit_bytes=64*2**20,max_seconds=2400)
    leases.verify_inputs(d);assert leases.resource_sample()[0]==set(range(8,16))
    write(AUTH,d);OUT.mkdir();print('REGISTERED',fixed.sha(AUTH),len(pins),flush=True)
def raw(until,cold):
    a=read(PRE/'score/RESULT.json')['data']['roots'];b=read(PRE/'measure/RESULT.json')
    assert len(a)==64 and len(b)==256
    both={k:{} for k in NAMES};info={}
    for i,key in enumerate(sorted(a)):
        available(14,until);assert key==f'F{i:02d}';hist=None
        for j in (range(3,-1,-1) if cold else range(4)):
            k=i+j*64;v=b[k];assert v['key']==key and v['arm']==ARMS[j]
            ep=PRE/'measure'/f'slot{k%16}'/str(k//16)
            p=ep/'trace.npz';assert fixed.sha(p)==v['hashes']['trace.npz']
            with np.load(p,allow_pickle=False) as f:h=f['states'][:11].copy()
            if hist is None:hist=h
            assert h.tobytes()==hist.tobytes()
        r=a[key];arms=[r['arms'][k] for k in ARMS]
        y=np.array([0. if arm['hit'] else max(0.,min(.25,*arm['gap'])) for arm in arms])
        assert [arm['clear'] for arm in arms]==(y>=.05).tolist()
        info[key]=dict(history=hashlib.sha256(hist.tobytes()).hexdigest(),truth=y.tolist())
        for name in NAMES:both[name][key]=dict(x=features(hist,name),y=y,hit=[bool(arm['hit']) for arm in arms])
    return both,info

def worker(i,work,both,until,cold):
    cpu=smt.CPUS[i];os.sched_setaffinity(0,{cpu})
    def guard():available(cpu,until)
    guard();pid=os.getpid();ticks=fixed.base.service.startticks(pid)
    def actual():return int(Path('/proc/self/stat').read_text().rsplit(') ',1)[1].split()[36])
    assert actual()==cpu
    meta=dict(pid=pid,ticks=ticks,cpu=cpu,actual=actual(),fold=i%8,group=NAMES[i//8],auth=fixed.sha(AUTH))
    write(work/f'start{i}.json',meta)
    rows=both[meta['group']];keys=sorted(rows)[(i%8)*8:(i%8+1)*8]
    train={k:v for k,v in rows.items() if k not in keys};test={k:rows[k] for k in keys}
    assert len(train)==56 and len(test)==8 and not set(train)&set(test)
    guard()
    x=np.stack([r['x'] for r in train.values()]);y=np.stack([r['y'] for r in train.values()])
    z=np.stack([r['x'] for r in test.values()])
    m,est=infer(x,y,z,guard,cold)
    m.update(train=list(train),test=list(test))
    res=dict(keys=keys,truth=[r['y'].tolist() for r in test.values()],pred=est,
             hit=[r['hit'] for r in test.values()],model_sha=hashlib.sha256(repr(m).encode()).hexdigest())
    if cold:
        assert res==read(OUT/'fit'/f'result{i}.json') and read(OUT/'fit'/f'model{i}.json')==m
    else:write(work/f'model{i}.json',m)
    guard();assert actual()==cpu
    write(work/f'result{i}.json',res)
    write(work/f'end{i}.json',dict(actual=actual(),thread_masks=[sorted(os.sched_getaffinity(int(p.name))) for p in Path('/proc/self/task').iterdir() if p.exists()]))


def score(work,both,cold):
    metrics={};errs={}
    for k,name in enumerate(NAMES):
        vals=[read(work/f'result{i+8*k}.json') for i in range(8)]
        assert sum([r['keys'] for r in vals],[])==sorted(both[name])
        y=np.concatenate([r['truth'] for r in vals]);hit=np.concatenate([r['hit'] for r in vals])
        assert np.array_equal(y,np.stack([r['y'] for r in both[name].values()]))
        safe=y>=.05;assert not (hit&safe).any()
        dr=safe[:,2:].any(1)&~safe[:,:2].any(1)
        br=safe[:,:2].any(1)&~safe[:,2:].any(1)
        assert all(sum(x)>=6 for x in (dr,br))
        for mode in ('blind','additive','conditioned'):
            pred=np.concatenate([r['pred'][mode] for r in vals])
            assert y.shape==pred.shape==(64,4) and np.isfinite(pred).all()
            key=name+'_'+mode
            sq=((pred-y)*100)**2;errs[key]=sq.mean(1)
            bias=(((pred-y).mean(1)*100)**2).mean()
            diff=pred[:,2:].max(1)-pred[:,:2].max(1)
            missed=(pred>=.05)&~safe
            stats=dict(rmse_cm=float(np.sqrt(sq.mean())),bias_fraction=float(bias/sq.mean()),
                       missed=int(missed.sum()),missed_contacts=int((hit&missed).sum()),
                       false_alarm=int(((pred<.05)&safe).sum()),drive=int(((diff>1.e-10)&dr).sum()),
                       brake=int(((diff< -1.e-10)&br).sum()),fold_rmse_cm=np.sqrt(errs[key].reshape(8,8).mean(1)).tolist())
            if cold:
                sd=sb=miss=mc=false=0;res=[]
                for true,est,contact in zip(y,pred,hit,strict=True):
                    for a,b,c in zip(true,est,contact,strict=True):
                        res.append(1.e4*(a-b)**2)
                        miss+=int(a<.05<=b);mc+=int(c and b>=.05);false+=int(b<.05<=a)
                    if max(true[:2])<.05<=max(true[2:]):sd+=int(max(est[2:])-max(est[:2])>1.e-10)
                    if max(true[2:])<.05<=max(true[:2]):sb+=int(max(est[:2])-max(est[2:])>1.e-10)
                assert (sd,sb,miss,mc,false)==tuple(stats[a] for a in ('drive','brake','missed','missed_contacts','false_alarm'))
                assert abs(math.sqrt(math.fsum(res)/256)-stats['rmse_cm'])<1.e-10
            metrics[key]=stats
    idx=np.random.default_rng(967).integers(0,64,(10000,64))
    deltas={};full='history_conditioned';f=metrics[full]
    for ref in ('history_blind','history_additive','last_conditioned'):
        r=metrics[ref];change=errs[ref]-errs[full];ci=np.quantile(change[idx].mean(1),[.025,.975])
        gate=dict(rmse=f['rmse_cm']<=.95*r['rmse_cm'],positive=bool(ci[0]>0),
            missed=f['missed']<=r['missed'],contact=f['missed_contacts']<=r['missed_contacts'])
        deltas[ref]=dict(reduction_pct=100*(1-f['rmse_cm']/r['rmse_cm']),mse_difference_cm2=float(change.mean()),
              interval_cm2=ci.tolist(),better_folds=int((change.reshape(8,8).mean(1)>0).sum()),gate=gate,passed=all(gate.values()))
    direction=dict(drive=bool(f['drive']>=.65*dr.sum()),brake=bool(f['brake']>=.65*br.sum()))
    success=all(direction.values()) and all(deltas[m]['passed'] for m in ('history_blind','history_additive'))
    return dict(metrics=metrics,deltas=deltas,directions=direction,main_pass=success,
        history_pass=deltas['last_conditioned']['passed'],roots=64,branches=256,unsafe=int((~safe).sum()),
        safe=int(safe.sum()),contacts=int(hit.sum()),drive=int(dr.sum()),brake=int(br.sum()))

def run(role):
    verify()
    if role=='register':return register()
    d=read(AUTH);leases.verify_inputs(d)
    assert d['cpus']==smt.topology() and __import__('shutil').disk_usage(fixed.ROOT).free>40*2**30
    if role=='close':
        a=read(OUT/'audit/RESULT.json');assert a['state']=='AUDIT_PASS' and a['summary']==read(OUT/'fit/RESULT.json')['summary']
        for p in [*OUT.glob('*/start*.json'),*OUT.glob('*/ROLE.json')]:
            r=read(p);assert fixed.base.service.startticks(r['pid'])!=r['ticks']
        files=[AUTH,HERE,CHAIN,PROTO,SOURCES,*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['limit_bytes']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json');print('READBACK',len(files),a['summary'],flush=True);return
    assert role in ('fit','audit')
    cold=role=='audit';until=time.monotonic()+585
    work=OUT/role;work.mkdir()
    write(work/'ROLE.json',dict(pid=os.getpid(),ticks=fixed.base.service.startticks(os.getpid()),auth=fixed.sha(AUTH)))
    if cold:
        prior=read(OUT/'fit/ROLE.json')
        assert fixed.base.service.startticks(prior['pid'])!=prior['ticks']
        assert read(OUT/'fit/RESULT.json')['state']=='FIT_PASS'
    both,info=raw(until,cold)
    write(work/'EXTRACTION.json',info)
    if cold:assert info==read(OUT/'fit/EXTRACTION.json')
    while leases.resource_sample()[0]!=set(range(8,16)):available(14,until);time.sleep(.1)
    kids=[]
    for i in range(16):
        k=os.fork()
        if not k:
            try:worker(i,work,both,until,cold)
            except BaseException:
                write(work/f'FAILED{i}.json',dict(error=traceback.format_exc()));os._exit(1)
            os._exit(0)
        kids.append(k)
    assert not any([os.waitpid(k,0)[1] for k in kids])
    for i,k in enumerate(kids):
        r=read(work/f'start{i}.json');v=read(work/f'end{i}.json')
        assert r['pid']==k and r['cpu']==smt.CPUS[i]==r['actual']==v['actual']
        assert all(mask==[r['cpu']] for mask in v['thread_masks']) and fixed.base.service.startticks(k)!=r['ticks']
    available(14,until);summary=score(work,both,cold)
    if cold:assert summary==read(OUT/'fit/RESULT.json')['summary']
    leases.verify_inputs(d)
    write(work/'RESULT.json',dict(state='AUDIT_PASS' if cold else 'FIT_PASS',root_count=len(info),summary=summary,physics=0,
        actor_updates=0,solves=16,optimizer_steps=0,discarded=cold,missing=0,seconds=585-(until-time.monotonic())))
    print(role,'complete',flush=True)
if __name__=='__main__':
    assert __debug__
    role=sys.argv[1]
    if role=='dry':print(verify())
    else:
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:run(role)
            except BaseException:
                if OUT.exists():write(OUT/f'FAILED_{role}.json',dict(error=traceback.format_exc()))
                raise

