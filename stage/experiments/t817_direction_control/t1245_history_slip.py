"""T1245. Six-frame slip-preserving observation correction. Offline TRAIN only."""
from t1178_control import *
from t1240_response import extract,resource,compare,digest,M,summary
import numpy as np, math, multiprocessing as mp
X=R/'t1244a_score_continuation'
A=R/'t1242_remainder'
B=R/'t1236_handoff_feasibility'
P=D/'T1245_HISTORY_SLIP.md'
PRIOR='793d9e5494c47b7e7973c2fdaa083544eb5d4a83b88755b261b4ba53c6ae283c'
CPUS=[8,9,10,11,12,13,15]
def freeze():
    assert sha(P)=='16dd8d3cb9bc4938519ca0f8f9fb5b80cc7e8e3a312e7a81d495be4daa972056'
    ack=X/'RECEIPT.sha256'
    pins={rel(ack):'3f9d5efd0c1ba61eac194e1e1a7d82b0e4e4156a5fed92206cbf95b5854c1dab'}
    for f in (ack,X/'SHA256.txt'):
        verify(pins)
        for s in f.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    verify(pins)
    reg=load(X/'REGISTRATION.json');ids=set(map(tuple,reg['retired']))
    for p in (X/'REGISTRATION.json',X/'CLOSEOUT.json',X/'LOCAL_READBACK.json',*X.glob('*_IDENTITY.json'),*X.glob('*_WORKER_*.json')):
        w=load(p);ids.add((w['pid'],w['ticks']))
    for n in ('t1245_cold.py','t1245_main.py','t1245_score.py'):
        pins[rel(E/n)]=sha(E/n)
    assert rel(E/'t1240_response.py') in pins
    src=reg['source'];assert len(src['pairs'])==448 and len(src['tasks'])==672
    assert all(f+'/decisions.jsonl' in pins for k,f in src['tasks'].values())
    assert all(f+'/ticks.jsonl.gz' in pins for k,f in src['tasks'].values())
    assert rel(E/'t1242_score.py') in pins
    verify(load(A/'SEAL.json')['files'])
    assert time.time()<1798156800
    return pins,ids,src
def project(q,people,cold,model,device=None):
    # Human centers at step j face the pre-integration pose at step j-1.
    n=len(q);length=q.shape[1]-1;table=np.repeat(q[:,:length],2,axis=1).reshape(-1,13)
    if cold:
        import t1179_cold as geo
        pts=np.vstack([np.stack([geo.centers({'people':z},v,i) for i in range(2)],axis=1).reshape(-1,2) for z,v in zip(people,q)])
        d=geo.geometry(table,pts,.22,model)
    else:
        import t1179_main as geo
        p=np.asarray(people);clock=np.arange(1,length+1)[None,:,None,None]*.002
        centers=q[:,0,None,None,:2]+geo.rotate(p[:,None,:,:2]+p[:,None,:,2:]*clock,geo.yaw(q[:,0])[:,None,None])
        d=geo.geometry(device,table,centers.reshape(-1,2),np.full(n*2*length,.22),model)
    assert d.shape==(n*2*length,5) and np.isfinite(d).all()
    return d.reshape(n,length,2,5)*1000
def models(cold):
    if cold:import t1245_cold as engine
    else:import t1245_main as engine
    from t1184_wheel import wheel_contract
    m,lim=engine.vehicle();wheel_contract(m)
    return engine,m,lim,engine.weights()
def fixture():
    import io
    stat=[]
    for k in (5,6):
        seq=np.zeros((6,120),dtype=np.float32)
        seq[:,:48]=1.;seq[:,48]=seq[:,51]=.18;seq[:,50]=1.
        seq[:,112]=1.-np.arange(k-5,k+1)/18
        seq[6-k:,117:119]=[.25,.02]
        cmd=[.25,-.25];h=seq.astype(float).tolist()
        lines=[b'IGNORE\n']*(k-5)+[(json.dumps(dict(frame=dict(packet=r,qpos='poison'),command=dict(a=cmd),
            observation_hash=digest(h),action_hash=digest(cmd)),separators=(',',':'))+'\n').encode() for r in h]
        cases=[]
        for cold in (True,False):
            f=io.BytesIO(b''.join(lines)+b'NEVER_READ\n')
            x,act,ids=extract(f,k,cold);assert f.readline()==b'NEVER_READ\n'
            engine,m,lim,w=models(cold);q,z=engine.predict(x,act,w,m,lim)
            assert q.shape==((18-k)*100+1,13) and len(z['actions'])==18-k and z['calls']==18 and z['steps']==1800
            assert len(z['spins'])==len(z['corrections'])==6
            cases.append([q.tolist(),z['actions'],ids,z['spins']])
        stat.append(compare(*json.loads(json.dumps(cases))))
    return stat
def readout(q,d,cold):
    # Censor both roles at the first predicted contact, including the contact step.
    check=summary(q[:301],d[:300],cold)
    if cold:
        g=d.min(2)
        t=next((i+1 for i,xy in enumerate(g) if min(xy)<=0.),len(g))
        h=[next((i+1 for i,x in enumerate(g[:t,j]) if x<=0.),0) for j in (0,1)]
        f=[next((i+1 for i,x in enumerate(g[:t,j]) if x<50.),0) for j in (0,1)]
        mm=[float(min(g[:t,j])) for j in (0,1)]
        value=max(0.,50.-max(0.,min(mm)))
    else:
        g=np.amin(d,axis=-1)
        ix=np.flatnonzero((g<=0.).any(axis=1))
        t=int(ix[0]+1) if ix.size else len(g)
        def first(mask):
            return np.where(mask.any(0),mask.argmax(0)+1,0).tolist()
        h=first(g[:t]<=0.);f=first(g[:t]<50.)
        mm=g[:t].min(0).tolist()
        value=float(np.clip(50.-np.min(mm),0.,50.))
    return dict(first=f,hit=h,minimum=mm,D=value,stop=t,prefix=check)
def geometry(records,paths,data,cold,model,out,dev=None):
    for L in (1201,1301):
        names=[key for key in records if len(paths[key])==L]
        for i in range(0,len(names),10):
            resource(out)
            sub=names[i:i+10]
            a=np.stack([paths[n] for n in sub])
            v=project(a,[data[n]['people'] for n in sub],cold,model,dev)
            for n,q,d in zip(sub,a,v):
                data[n]['readout']=readout(q,d,cold)
def worker(cpu,jobs,cold,out):
    os.sched_setaffinity(0,{cpu});os.environ['CUDA_VISIBLE_DEVICES']=''
    assert os.sched_getaffinity(0)=={cpu}
    resource(out);me=who()
    engine,m,lim,w=models(cold)
    model=load(M);data={};records=[];paths=[];last=time.monotonic()
    for key,(k,folder) in jobs:
        if time.monotonic()-last>.7:resource(out);last=time.monotonic()
        with (ROOT/folder/'decisions.jsonl').open('rb') as file:seq,act,ids=extract(file,k,cold)
        assert engine.packet_index(seq)==k
        z=data[key]=dict(ids=ids,action=act.tolist(),people=None,subsequent=None,readout=None,steps=0,calls=0)
        people=engine.measure(seq) if cold else engine.observe(seq)
        if not people:continue
        q,info=engine.predict(seq,act,w,m,lim)
        assert len(info['people'])==2 and info['people']==people and q.shape==((18-k)*100+1,13)
        assert info['calls']==18 and info['steps']==1800 and len(info['actions'])==18-k
        assert info['actions'][0]==act.astype('f4').tolist()
        assert len(info['spins'])==len(info['corrections'])==6
        frames=[{a:frame[a] for a in ('before','after','u_before','u_after','slip_before','slip_after')}
                 for frame in info['spins']]
        z.update(spins=frames,innovations=[d[0] for d in info['corrections']],people=people,subsequent=info['actions'][1:],steps=info['steps'],calls=info['calls'])
        records.append(key);paths.append(q)
    byname=dict(zip(records,paths))
    if cold:geometry(records,byname,data,True,model,out)
    return me,data,byname
def child(pipe,core,out,cold,scoring):
    try:
        os.sched_setaffinity(0,{core});os.environ['CUDA_VISIBLE_DEVICES']=''
        pipe.send(('ready',who()))
        jobs=pipe.recv()
        if scoring:
            from t1245_score import sample
            z={}
            for i,job in enumerate(jobs):
                if i%5==0:resource(out)
                z[job[0]]=sample(job,cold)
            result=z
        else:
            result=worker(core,jobs,cold,out)
        pipe.send(('done',result))
    except BaseException:
        try:pipe.send(('error',traceback.format_exc()))
        except BaseException:pass
        raise
    finally:pipe.close()
def parallel(out,role,cold,jobs,scoring=False):
    from multiprocessing.connection import wait
    ctx=mp.get_context('spawn')
    cpus=CPUS+([24,25,26,27,28,29,31] if cold and health()['available_memory']>=10*2**30 else [])
    links=[];children=[];ident=[];outcomes={};deadline=time.monotonic()+125
    try:
        for core in cpus:
            p,c=ctx.Pipe()
            proc=ctx.Process(target=child,args=(c,core,out,cold,scoring))
            proc.start();c.close();links.append(p);children.append(proc)
        for core,proc,link in zip(cpus,children,links):
            assert link.poll(max(0.,deadline-time.monotonic()))
            header,me=link.recv()
            assert header=='ready' and me['cpu']==[core] and me['pid']==proc.pid and me['ticks']==ticks(proc.pid)
            put(out/f'{role}_WORKER_{core:02}.json',me);ident.append(me)
        health()
        for j,link in enumerate(links):link.send(jobs[j::len(links)])
        pending=set(links)
        while pending:
            for link in wait(pending,timeout=1.5):
                tag,data=link.recv()
                if tag!='done':raise RuntimeError(data)
                outcomes[links.index(link)]=data;pending.remove(link)
            if time.monotonic()>deadline:raise TimeoutError('worker deadline')
            if pending:health()
        for proc in children:
            proc.join(6);assert proc.exitcode==0
        retire([(m['pid'],m['ticks']) for m in ident])
        return [outcomes[i] for i in range(len(cpus))]
    finally:
        for pipe in links:pipe.close()
        for proc in children:
            if proc.is_alive():proc.terminate()
        for proc in children:proc.join(1.)
def forecast(src,out,cold,role):
    jobs=list(src['tasks'].items());data={};trajectories={};procs=[]
    for me,z,q in parallel(out,role,cold,jobs):
        procs.append(me)
        assert not data.keys()&z.keys()
        data.update(z);trajectories.update(q)
    retire([(z['pid'],z['ticks']) for z in procs])
    assert len(data)==672 and len(trajectories)==610
    names=sorted(trajectories)
    if not cold:
        from t1179_main import Device
        geometry(names,trajectories,data,False,load(M),out,Device())
    ref=load(A/(role+'.json'));verify(ref['arrays'])
    assert ref['order']==names
    for key,y in data.items():
        prior=ref['predictions'][key]
        assert [y['ids'],y['action']]==[prior['ids'],prior['action']]
        assert bool(y['readout'])==bool(prior['readout'])
        if y['readout'] is not None:compare(json.loads(json.dumps(y['people'])),prior['people'])
    archive=np.zeros((610,1301,13))
    for i,key in enumerate(names):
        q=trajectories[key];archive[i,:len(q)]=q
    assert np.isfinite(archive).all()
    target=out/(role+'.npy')
    with target.open('xb') as f:np.save(f,archive,allow_pickle=False)
    assert np.array_equal(archive,np.load(target,allow_pickle=False))
    counters=dict(steps=sum(v['steps'] for v in data.values()),calls=sum(v['calls'] for v in data.values()))
    assert counters==dict(steps=1098000,calls=10980)
    directions={}
    for n,(a,b) in src['pairs'].items():
        l,r=(data[j]['readout'] for j in (a,b))
        directions[n]=None if not (l and r) else (l['D']-r['D'] if cold else float(np.subtract(l['D'],r['D'])))
    return dict(predictions=data,directions=directions,workers=procs,arrays={rel(target):sha(target)},order=names,
                counters=counters,labels_read=False,reference_inputs_verified=True)
def work(role):
    out=start(role)
    try:
        src=load(out/'REGISTRATION.json')['source']
        if role=='FIXTURE':
            result=fixture()
            finish(out,role,'SYNTHETIC_18_BEAT_CLOCK',comparisons=result,internal_steps=7200,frozen_calls=72)
        elif role in ('FORECAST','MAIN_FORECAST'):
            assert not (out/'INDEPENDENT_START.json').exists()
            z=forecast(src,out,role=='FORECAST',role)
            finish(out,role,'OFFLINE_ONLY_NO_LABELS',**z)
        elif role=='SEAL':
            files=[out/(s+'.json') for s in ('FORECAST','MAIN_FORECAST')]
            a,b=[load(p) for p in files]
            assert a['wall_ns']<load(out/'MAIN_FORECAST_START.json')['wall_ns'] and not (a['labels_read'] or b['labels_read'])
            assert a['order']==b['order'] and a['counters']==b['counters']
            tensors=[]
            for r in (a,b):
                verify(r['arrays']);tensors.append(np.load(ROOT/next(iter(r['arrays'])),allow_pickle=False))
            err=float(abs(tensors[0]-tensors[1]).max())
            assert err<=1e-9
            st=compare(a['predictions'],b['predictions'])
            di=compare(a['directions'],b['directions'])
            finish(out,role,'LOCKED_BEFORE_LABELS',compare=st,direction_check=di,trajectory_max=err,
                files={**{rel(f):sha(f) for f in files},**a['arrays'],**b['arrays']},
                steps_both=2*a['counters']['steps'],frozen_calls_both=2*a['counters']['calls'])
        elif role in ('INDEPENDENT','MAIN'):
            from t1245_score import score
            h=load(out/'SEAL.json');verify(h['files'])
            assert h['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            cold=role=='INDEPENDENT';fc=load(out/('FORECAST.json' if cold else 'MAIN_FORECAST.json'))
            finish(out,role,'TRAIN_ONLY',data=score(src,fc,cold,out,parallel),seal=sha(out/'SEAL.json'))
        else:
            from t1245_score import collect,audit
            assert role=='RESULT'
            a,b=[load(out/(r+'.json')) for r in ('INDEPENDENT','MAIN')]
            assert a['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            st=compare(a['data'],b['data']);summ=collect(b['data']);audit(a['data'],summ)
            finish(out,role,'SUPPLEMENTARY_ONLY',summary=summ,audit=sha(out/'INDEPENDENT.json'),
                primary=sha(out/'MAIN.json'),compare=st,seal=sha(out/'SEAL.json'))
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1245','t1245_history_slip',P,PRIOR,freeze,[[r,Path(__file__).name] for r in
       ('FIXTURE','FORECAST','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],dict(MiB=256,inputs=672,pairs=448,
       internal_step_cap=2196000,offline_query_cap=21960,additional_fixture_steps=7200,additional_fixture_calls=72))
