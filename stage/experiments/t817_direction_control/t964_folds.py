"""T964. Train-only, paired out-of-fold evaluation. One forked task per Stage CPU."""
import sys,time,os,math,fcntl,hashlib,traceback,inspect
from pathlib import Path
import numpy as np
import t964_rear as rear
from t963_predict import H,STEPS,arrays
from t952_trial import read,write,fixed,base,t,smt,leases,cal
from t962_paper_check import available
ref=rear.ref
HERE=Path(__file__).resolve()
PRE=fixed.RUNS/'t963_risk'
OUT=fixed.RUNS/'t964_rear'
AUTH=base.DOC/'T964_REAR_AUTHORIZATION.json'
ARMS=['brake_minus','brake_plus','drive_minus','drive_plus']
NAMES=['summary','motion']
def verify():
    cal.resource();smt.topology()
    assert inspect.getsource(fit).strip()==inspect.getsource(ref.fit).replace('len(X)==64','len(X)==56').strip()
    v=rear.synthetic();assert os.sched_getaffinity(0)=={14}
    return v
def register():
    assert not AUTH.exists() and not OUT.exists()
    assert fixed.sha(PRE/'fit/RESULT.json')=='60686da7dc0190f7dc33f17372b113f6ed8f4031beee48fac2cb7eb19446d9d3'
    assert fixed.sha(PRE/'train/RESULT.json')=='5d7b9a765d078cd63483e3229f8dae09295444d09de4872483625cf2817a88fe'
    assert fixed.sha(PRE/'LOCAL_READBACK.json')=='90b55ed7792d3eaf469d6e7313dd5237598af77547a45f2eb66784adbeeba2a8'
    t.check_receipt(fixed.RUNS/'t963_report/LOCAL_READBACK.json')
    for p in PRE.rglob('START.json'):
        v=read(p);assert fixed.base.service.startticks(v['pid'])!=v['ticks']
    files=[HERE,Path(rear.__file__),Path(ref.__file__),Path(ref.sensor.__file__),Path(smt.__file__),Path(leases.__file__),
      HERE.with_name('t962_paper_check.py'),HERE.with_name('t964_chain.sh'),base.DOC/'T964_REAR_PROTOCOL.md',base.DOC/'T964_REAR_SOURCES.md',
      base.DOC/'T963_RISK_RESULTS.md',PRE/'fit/RESULT.json',PRE/'train/RESULT.json',PRE/'LOCAL_READBACK.json']
    receipt={x['path']:x['sha256'] for x in read(PRE/'LOCAL_READBACK.json')['members']}
    files+=sorted((PRE/'train').glob('slot*/*/trace.npz'))
    assert len(files)==270
    pins={base.pin(f):fixed.sha(f) for f in files}
    for f in files[-256:]:assert pins[base.pin(f)]==receipt[base.pin(f)]
    d=dict(inputs=pins,preflight=verify(),cpus=smt.topology(),fold_size=8,fit_per_model=240,
        total_steps=3840,discard_steps=3840,actor_updates=0,physics=0,limit_bytes=64*2**20,max_seconds=2400)
    assert leases.resource_sample()[0]==set(range(8,16))
    write(AUTH,d);OUT.mkdir()
    print('REGISTERED',fixed.sha(AUTH),len(pins),flush=True)
def raw(until,cold):
    a=read(PRE/'fit/RESULT.json')['train']['rows'];b=read(PRE/'train/RESULT.json')
    assert len(a)==64 and len(b)==256
    both={k:{} for k in NAMES};info={}
    for i,key in enumerate(sorted(a)):
        available(14,until);assert key==f'F{i:02d}';hist=None
        for j in (range(3,-1,-1) if cold else range(4)):
            k=i+j*64;v=b[k];assert v['key']==key and v['arm']==ARMS[j]
            ep=PRE/'train'/f'slot{k%16}'/str(k//16)
            p=ep/'trace.npz';assert fixed.sha(p)==v['hashes']['trace.npz']
            with np.load(p,allow_pickle=False) as f:h=f['states'][:7].copy()
            if hist is None:hist=h
            assert h.tobytes()==hist.tobytes()
        z=ref.features(hist)
        assert z==a[key]['x']
        u,info[key]=rear.features(hist);assert len(u)==14 and u[:9]==z[:9]
        for name,x in zip(NAMES,[z,u]):both[name][key]=dict(x=x,arms=a[key]['arms'])
    return both,info
def scalar(rows,m,res):
    for i,r in enumerate(rows.values()):
        a=[min(4,max(-4,(x-y)/z)) for x,y,z in zip(r['x'][1:],m['mean'],m['sd'],strict=True)]
        for h in (0,2,4):
            a=[math.fsum(x*y for x,y in zip(v,a,strict=True))+b for v,b in zip(m['params'][h],m['params'][h+1],strict=True)]
            if h<4:a=list(map(math.tanh,a))
        for j,arm in enumerate(r['arms'].values()):
            d=(-1,1)[j//2];s=(-1,1)[j%2]*r['x'][0];order=j if r['x'][0]>0 else j^1
            for col,g in enumerate(arm['gap']):
                assert res['truth'][i][order][col]==g
                b=[m['level'][h][col]+a[3*h+col]*m['scale'][h][col] for h in range(4)]
                for key,v in [('conditioned',b[0]+d*b[1]+s*b[2]+s*d*b[3]),('blind',b[0]),('additive',b[0]+d*m['level'][1][col]+s*m['level'][2][col]+s*d*m['level'][3][col])]:
                    assert abs(res['pred'][key][i][order][col]-v)<1.e-11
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
    guard();m=fit(train,guard);guard()
    x,y=arrays(test)
    res=dict(keys=keys,truth=y.tolist(),pred={k:v.tolist() for k,v in ref.predict(x,m).items()},
         gradient=m['gradient'],model_sha=hashlib.sha256(repr(m).encode()).hexdigest())
    assert m['steps']==240 and res['gradient'][0][-1]>0
    if cold:
        scalar(test,m,res)
        assert res==read(OUT/'fit'/f'result{i}.json') and read(OUT/'fit'/f'model{i}.json')==m
    else:write(work/f'model{i}.json',m)
    guard();assert actual()==cpu
    write(work/f'result{i}.json',res)
    write(work/f'end{i}.json',dict(actual=actual(),thread_masks=[sorted(os.sched_getaffinity(int(p.name))) for p in Path('/proc/self/task').iterdir() if p.exists()]))
def fit(rows,guard):
    import torch as torch
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(963)
    X,Y=arrays(rows);assert len(X)==56 and all(k.startswith('F') for k in rows)
    mu=X.mean(0);sd=np.maximum(.015,X.std(0))
    x=torch.tensor(np.clip((X-mu)/sd,-4,4),dtype=torch.float64)
    # Orthogonal transform separates the history level from each action contrast.
    truth=np.einsum('ab,nbc->nac',H.T,Y)/4
    prior=truth.mean(0)
    scale=np.maximum(truth.std(0),.004)
    target=torch.tensor(((truth-prior)/scale).reshape(len(X),12),dtype=torch.float64)
    net=torch.nn.Sequential(torch.nn.Linear(x.shape[1],24),torch.nn.Tanh(),
        torch.nn.Linear(24,16),torch.nn.Tanh(),torch.nn.Linear(16,12)).double()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=.01,foreach=False)
    history=[]
    for k in range(STEPS):
        if k%10==0:guard()
        optimizer.zero_grad(set_to_none=True)
        loss=((net(x)-target)**2).mean()
        loss.backward()
        norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),5.))
        assert math.isfinite(norm) and (norm>0 or k>0)
        if k in (0,STEPS-1):history.append([k+1,float(loss.detach()),norm])
        optimizer.step()
    return dict(mean=mu.tolist(),sd=sd.tolist(),level=prior.tolist(),scale=scale.tolist(),
          params=[a.detach().numpy().tolist() for a in net.parameters()],gradient=history,steps=STEPS)

def score(work,both,cold):
    out={};per={}
    for k,name in enumerate(NAMES):
        vals=[read(work/f'result{i+8*k}.json') for i in range(8)]
        assert sum([r['keys'] for r in vals],[])==sorted(both[name])
        y=np.concatenate([r['truth'] for r in vals])
        assert np.array_equal(y,arrays(both[name])[1])
        truth=ref.contrast(y);positive=truth>=.005;negative=truth<=-.005
        contact=np.array([[bool(v['contacts']) for v in list(r['arms'].values())[::1]] for r in both[name].values()])
        for j,r in enumerate(both[name].values()):
            if r['x'][0]<0:contact[j]=contact[j,[1,0,3,2]]
        results={}
        for variant in ('blind','additive','conditioned'):
            pred=np.concatenate([r['pred'][variant] for r in vals])
            ae=abs(y-pred)*100
            diff=ref.contrast(pred)
            misses=(y[:,:,2]<.05)&(pred[:,:,2]>=.05)
            results[variant]=dict(mae_cm=ae.mean(axis=(0,1)).tolist(),rmse_cm=float(np.mean(ae[:,:,2]**2)**.5),
               missed=int(misses.sum()),missed_contacts=int((contact&misses).sum()),
               false_alarm=int(((y[:,:,2]>=.05)&(pred[:,:,2]<.05)).sum()),
               drive=int((positive&(diff>1e-10)).sum()),brake=int((negative&(diff< -1e-10)).sum()),
               effect_mae_cm=float(np.mean(abs(diff-truth))*100))
            if cold:
                err=[abs(a-b)*100 for p,tg in zip(pred,y) for (a,b) in zip(p[:,1],tg[:,1])]
                assert abs(math.fsum(err)/256-results[variant]['mae_cm'][1])<1.e-9
                assert sum(x[2]<.05<=z[2] for u,v in zip(y,pred) for x,z in zip(u,v))==int(misses.sum())
            if variant=='conditioned':per[name]=ae[:,:,1].mean(1)
        out[name]=results
    gain=per['summary']-per['motion'];fold=gain.reshape(8,8).mean(1)
    idx=np.random.default_rng(964).integers(0,64,(10000,64))
    ci=np.quantile(gain[idx].mean(1),[.025,.975])
    b,m=[out[n]['conditioned'] for n in NAMES]
    checks=dict(rear=m['mae_cm'][1]<=.9*b['mae_cm'][1],interval=ci[0]>0,folds=sum(fold>0)>=6,
       overall=m['rmse_cm']<=.95*b['rmse_cm'],miss=m['missed']<=b['missed'],contact=m['missed_contacts']<=b['missed_contacts'],
       front=m['mae_cm'][0]<=1.05*b['mae_cm'][0],drive=m['drive']>=.65*sum(positive),brake=m['brake']>=.65*sum(negative))
    return dict(metrics=out,checks={k:bool(v) for k,v in checks.items()},gate=all(checks.values()),fold_gain_cm=fold.tolist(),
        drive=int(sum(positive)),brake=int(sum(negative)),ties=int(sum(~(positive|negative))),unsafe=int((y[:,:,2]<.05).sum()),
        contacts=int(contact.sum()),improvement_cm=float(gain.mean()),ci_cm=ci.tolist(),roots=64,branches=256)
def run(role):
    verify()
    if role=='register':return register()
    d=read(AUTH);leases.verify_inputs(d)
    assert d['cpus']==smt.topology()
    if role=='close':
        a=read(OUT/'audit/RESULT.json');assert a['state']=='AUDIT_PASS' and a['summary']==read(OUT/'fit/RESULT.json')['summary']
        for p in OUT.glob('*/start*.json'):
            r=read(p);assert fixed.base.service.startticks(r['pid'])!=r['ticks']
        files=[AUTH,HERE,HERE.with_name('t964_chain.sh'),Path(rear.__file__),base.DOC/'T964_REAR_PROTOCOL.md',base.DOC/'T964_REAR_SOURCES.md',*sorted(f for f in OUT.rglob('*') if f.is_file())]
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
    write(work/'RESULT.json',dict(state='AUDIT_PASS' if cold else 'FIT_PASS',fit_valid=sum(v['fit'] for v in info.values()),summary=summary,physics=0,
        actor_updates=0,steps=3840,discarded=cold,missing=0,seconds=585-(until-time.monotonic())))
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
