"""T1240. A fixed three-beat mechanical readout of action-conditioned clearance."""
from t1178_control import *
from t1165_compare import match
import numpy as np, math,itertools,re,collections,concurrent.futures as cf
X=R/'t1239a_anchor_floor'
A=R/'t1238_risk_factors'
B=R/'t1237_risk_direction'
C36=R/'t1236_handoff_feasibility'
W=R/'t1184_wheel_constraint'
M=R/'t1128_factory/ASSEMBLY_CONTRACT.json'
P=D/'T1240_MOTION_RESPONSE.md'
PRIOR='ca54676a4e3ef4aa0ea40e60618b7b4d6c542845607855b6a374fa56276f1669'
CPUS=[8,9,10,11,12,13,15]
Q=1.9238976427636034
def freeze():
    assert sha(P)=='66a78962e219f5fa1730a9b08d76ba4b4c425e570042714613f0d2d96066728f'
    pins={};ids=set()
    for d,key in [(X,'b7aaa16ca70d2cb030e77174e54b26b1f4b7b5aaf52425a37215b6455c0a7d22'),
                  (W,'8eb32a72c1922f63656d1a843ddc56a376f32b40aa4c56642386f98279b8ae54')]:
        ack=d/'RECEIPT.sha256';assert sha(ack)==key
        pins[rel(ack)]=key
        for f in (ack,d/'SHA256.txt'):
            verify(pins)
            for s in f.read_text().splitlines():
                p=ROOT/s[66:]
                use=(p.parent in (d,E) and p.suffix in ('.py','.json') or p in (M,R/'t1097_returns/FIELD_UNIT_MAP.json',
                       R/'t979_policy/fit/RESULT.json',R/'t1128_factory/patched.mjb',R.parent/'t444_paired_retention/geometry.mjb.gz'))
                if f==ack or d==X or use:
                    assert pins.setdefault(s[66:],s[:64])==s[:64],p
        verify(pins)
        ids.update(map(tuple,load(d/'REGISTRATION.json')['retired']))
        for f in [d/'REGISTRATION.json',d/'LOCAL_READBACK.json',d/'CLOSEOUT.json',*d.glob('*_IDENTITY.json')]:
            z=load(f);ids.add((z['pid'],z['ticks']))
    for n in ('t1240_cold.py','t1240_main.py','t1240_score.py'):
        pins[rel(E/n)]=sha(E/n)
    for n in ('t1181_main','t1181_cold','t1184_wheel','t1184_main','t1184_cold','t1179_cold','t1179_main','t1178_engine','t1102_packet','t1093_gru','t965_policy','t1128_guard'):
        assert rel(E/(n+'.py')) in pins,n
    for p in (M,R/'t979_policy/fit/RESULT.json',R/'t1128_factory/patched.mjb',R.parent/'t444_paired_retention/geometry.mjb.gz',
              A/'MAIN.json',A/'INDEPENDENT.json',B/'MAIN_FORECAST.json',C36/'RESULT.json'):assert rel(p) in pins,p
    src=load(A/'REGISTRATION.json')['source']
    assert src['pairs']==load(X/'REGISTRATION.json')['source']['pairs']
    assert collections.Counter(k for k,p in src['tasks'].values())=={5:64,6:608}
    assert all(folder+'/decisions.jsonl' in pins for k,folder in src['tasks'].values())
    assert len(src['pairs'])==448 and len(src['tasks'])==672
    return pins,ids,src
def compare(a,b):
    st=dict(exact=0,numeric=0,max_error=0.)
    match(a,b,st);return st
def digest(a):return hashlib.sha256(json.dumps(a,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def extract(f,k,cold):
    raw=list(itertools.islice(f,k-5,k+1))
    if cold:
        h=[json.loads(re.search(rb'"packet"\s*:\s*(\[[^\]]+\])',line)[1]) for line in raw]
        a=json.loads(re.search(rb'"command"\s*:\s*\{[^}]*?"a"\s*:\s*(\[[^\]]+\])',raw[-1])[1])
    else:
        h=[json.loads(line.split(b'"packet":',1)[1].split(b']',1)[0]+b']') for line in raw]
        a=json.loads(raw[-1].split(b'"command":',1)[1].split(b'"a":',1)[1].split(b']',1)[0]+b']')
    ids=[digest(h),digest(a)]
    assert all(x.encode() in raw[-1] for x in ids)
    seq=np.asarray(h,dtype=float);assert seq.shape==(6,120) and np.isfinite(seq).all()
    assert len(a)==2 and max(map(abs,a))<=1
    return seq,np.array(a),ids
def resource(out):
    assert not (out/'STOP').exists()
    deadline=time.monotonic()+22.
    while True:
        try:isolation.require_available();return
        except RuntimeError as e:
            if str(e)!='Other research line overlaps Stage physical cores' or time.monotonic()>deadline:raise
            time.sleep(.4)
def project(q,people,cold,model,device=None):
    # Human centers at step j face the pre-integration pose at step j-1.
    n=len(q);table=np.repeat(q[:,:300],2,axis=1).reshape(-1,13)
    if cold:
        import t1179_cold as geo
        pts=np.vstack([np.stack([geo.centers({'people':z},v,i) for i in range(2)],axis=1).reshape(-1,2) for z,v in zip(people,q)])
        d=geo.geometry(table,pts,.22,model)
    else:
        import t1179_main as geo
        p=np.asarray(people);clock=np.arange(1,301)[None,:,None,None]*.002
        centers=q[:,0,None,None,:2]+geo.rotate(p[:,None,:,:2]+p[:,None,:,2:]*clock,geo.yaw(q[:,0])[:,None,None])
        d=geo.geometry(device,table,centers.reshape(-1,2),np.full(n*600,.22),model)
    assert d.shape==(n*600,5) and np.isfinite(d).all()
    return d.reshape(n,300,2,5)*1000
def summary(q,dist,cold):
    if cold:
        import t1179_cold as geo
        points=geo.in_plane(q[::100]);theta=geo.ang(q[0])
        movement=[[1000*x.real,1000*x.imag,1000*math.remainder(geo.ang(t)-theta,2*math.pi)] for x,t in zip(points[1:],q[100::100])]
        minima=[];clock=[];hit=[];part=[]
        for j in (0,1):
            v=dist[:,j];step,idx=divmod(int(np.argmin(v)),5)
            minima.append(float(v[step,idx]));clock.append(step+1);part.append(idx)
            hit.append(next((i+1 for i,z in enumerate(v.min(1)) if z<=0),0))
    else:
        import t1179_main as geo
        selected=q[::100];w=geo.yaw(selected)
        loc=geo.rotate(selected[1:,:2]-selected[0,:2],-w[0])
        movement=(1000*np.column_stack((loc,np.unwrap(w)[1:]-w[0]))).tolist()
        v=dist.min(2)
        minima=v.min(0).tolist();index=v.argmin(0);clock=(index+1).tolist()
        part=dist[index,np.arange(2),:].argmin(1).tolist()
        hit=geo.times(v)
    return dict(minimum=minima,clock=clock,part=part,hit=hit,motion=movement)
def models(cold):
    if cold:import t1240_cold as engine
    else:import t1240_main as engine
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
            assert q.shape==(301,13) and len(z['actions'])==3 and z['calls']==k+3 and z['steps']==100*(k+3)
            cases.append([q.tolist(),z['actions'],ids])
        stat.append(compare(*cases))
    return stat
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
        assert len(info['people'])==2 and info['people']==people and q.shape==(301,13)
        assert info['calls']==k+3 and info['steps']==100*(k+3) and len(info['actions'])==3
        assert info['actions'][0]==act.astype('f4').tolist()
        z.update(people=people,subsequent=info['actions'][1:],steps=info['steps'],calls=info['calls'])
        records.append(key);paths.append(q)
    if cold:
        for i in range(0,len(paths),12):
            resource(out);batch=records[i:i+12];qs=np.asarray(paths[i:i+12])
            vals=project(qs,[data[key]['people'] for key in batch],True,model)
            for key,q,d in zip(batch,qs,vals):data[key]['readout']=summary(q,d,True)
    return me,data,dict(zip(records,paths))
def forecast(src,out,cold,role):
    import multiprocessing as mp
    jobs=list(src['tasks'].items());data={};trajectories={};procs=[]
    with cf.ProcessPoolExecutor(len(CPUS),mp_context=mp.get_context('spawn')) as pool:
        fut=[pool.submit(worker,cpu,jobs[j::len(CPUS)],cold,out) for j,cpu in enumerate(CPUS)]
        while True:
            _,remain=cf.wait(fut,timeout=2.)
            if not remain:break
            health()
        for job in fut:
            me,z,q=job.result();procs.append(me)
            assert not data.keys()&z.keys()
            data.update(z);trajectories.update(q)
    retire([(z['pid'],z['ticks']) for z in procs])
    assert len(data)==672 and len(trajectories)==610
    names=sorted(trajectories)
    q=np.stack([trajectories[n] for n in names])
    assert q.shape==(610,301,13) and np.isfinite(q).all()
    if not cold:
        from t1179_main import Device
        device=Device();model=load(M)
        for i in range(0,len(q),32):
            if i%128==0:health()
            batch=names[i:i+32]
            vals=project(q[i:i+32],[data[n]['people'] for n in batch],False,model,device)
            for n,path,d in zip(batch,q[i:i+32],vals):data[n]['readout']=summary(path,d,False)
    p=out/(role+'.npy')
    with p.open('xb') as f:np.save(f,q,allow_pickle=False)
    assert np.array_equal(np.load(p,allow_pickle=False),q)
    counts=dict(steps=sum(z['steps'] for z in data.values()),calls=sum(z['calls'] for z in data.values()))
    assert counts['steps']<=604800 and counts['calls']<=6048
    return dict(predictions=data,workers=procs,arrays={rel(p):sha(p)},counters=counts,order=names,labels_read=False)

def work(role):
    out=start(role)
    try:
        src=load(out/'REGISTRATION.json')['source']
        if role=='FIXTURE':
            result=fixture()
            finish(out,role,'SYNTHETIC_18_BEAT_CLOCK',comparisons=result,internal_steps=3400,frozen_calls=34)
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
            finish(out,role,'LOCKED_BEFORE_LABELS',compare=st,trajectory_max=err,
                files={**{rel(f):sha(f) for f in files},**a['arrays'],**b['arrays']},
                steps_both=2*a['counters']['steps'],frozen_calls_both=2*a['counters']['calls'])
        elif role in ('INDEPENDENT','MAIN'):
            from t1240_score import score
            cold=role=='INDEPENDENT';verify(load(out/'SEAL.json')['files'])
            forecasts=load(out/('FORECAST.json' if cold else 'MAIN_FORECAST.json'))['predictions']
            finish(out,role,'TRAIN_SCORE_ONLY',data=score(src,forecasts,cold),seal=sha(out/'SEAL.json'))
        else:
            from t1240_score import collect,check_totals
            assert role=='RESULT'
            a,b=[load(out/(r+'.json'))['data'] for r in ('INDEPENDENT','MAIN')]
            st=compare(a,b)
            summary=collect(b);check_totals(a,summary)
            finish(out,role,'DIAGNOSTIC_ONLY',summary=summary,audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),
                compare=st,seal=sha(out/'SEAL.json'))
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1240','t1240_motion_response',P,PRIOR,freeze,[[r,Path(__file__).name] for r in
       ('FIXTURE','FORECAST','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],dict(MiB=96,inputs=672,pairs=448,
       internal_step_cap=1209600,offline_query_cap=12096,additional_fixture_steps=3600,additional_fixture_calls=36))
