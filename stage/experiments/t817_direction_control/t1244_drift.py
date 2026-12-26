"""T1244. Sealed per-tick motion decomposition, no new dynamics or policy execution."""
from t1178_control import *
from t1165_compare import match
from t1244_math import cpu,tensor,fixture,segments
import numpy as np, concurrent.futures as cf, multiprocessing as mp
X=R/'t1243_contact_attribution'
A=R/'t1242_remainder'
P=D/'T1244_BEAT_DRIFT.md'
PRIOR='a8a2f6f35ab180ad3ab0342e54d47bb533d662f093b5ac5a5f47fbe7428e8dc3'
CPUS=[8,9,10,11,12,13,15,24,25,26,27,28,29,31]
def freeze():
    assert sha(P)=='46284fad7a16ff8cb681333b645bbe13d369ed62478e3a62ca77b1a699065f62'
    ack=X/'RECEIPT.sha256'
    pins={rel(ack):'b2b807a94f369376f2df82b2a4c25f87b25d5ce57afaac367046210918e8cfeb'}
    for f in (ack,X/'SHA256.txt'):
        verify(pins)
        for s in f.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    verify(pins)
    reg=load(X/'REGISTRATION.json');ids=set(map(tuple,reg['retired']))
    for p in (X/'REGISTRATION.json',X/'CLOSEOUT.json',X/'LOCAL_READBACK.json',*X.glob('*_IDENTITY.json')):
        w=load(p);ids.add((w['pid'],w['ticks']))
    for f in ('FORECAST','MAIN_FORECAST','INDEPENDENT','MAIN'):
        for w in load(X/(f+'.json'))['workers']:ids.add((w['pid'],w['ticks']))
    for n in ('t1244_math.py','t1244_score.py'):pins[rel(E/n)]=sha(E/n)
    for p in (E/'t1184_wheel.py',E/'t1165_compare.py',R/'t1128_factory/ASSEMBLY_CONTRACT.json',A/'SEAL.json',X/'SEAL.json',X/'MAIN.json',X/'INDEPENDENT.json',A/'MAIN.json',A/'INDEPENDENT.json'):
        assert rel(p) in pins,p
    for d in (X,A):verify(load(d/'SEAL.json')['files'])
    m=load(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
    assert m['actuator_ctrlrange'][2:4]==[[-20.,20.],[-20.,20.]]
    assert m['jnt_qposadr'][5:7]==[11,12]
    src=reg['source']
    assert len(src['pairs'])==448 and len(src['tasks'])==672
    assert all(f+'/ticks.jsonl.gz' in pins for k,f in src['tasks'].values())
    return pins,ids,src
def comp(a,b):
    st=dict(exact=0,numeric=0,max_error=0.)
    match(a,b,st);return st
def parallel(fn,out,jobs,cold):
    with cf.ProcessPoolExecutor(len(CPUS),mp_context=mp.get_context('spawn')) as pool:
        fs=[pool.submit(fn,c,out,jobs[i::len(CPUS)],cold) for i,c in enumerate(CPUS)]
        while True:
            _,remain=cf.wait(fs,timeout=1.5)
            if not remain:break
            health()
        ids=[];items=[]
        for f in fs:
            who,rows=f.result();ids.append(who);items.extend(rows)
    retire([(v['pid'],v['ticks']) for v in ids])
    assert len(items)==len(jobs)
    return ids,items
def inputs(job,q):
    i,L,cmd=job
    u=np.repeat(np.asarray(cmd,dtype='f8'),100,axis=0)[:L]
    return q[i,:L+1],u
def worker(cpu_id,out,jobs,cold):
    os.sched_setaffinity(0,{cpu_id});os.environ['CUDA_VISIBLE_DEVICES']=''
    me=who();assert cold and me['cpu']==[cpu_id]
    q=np.load(A/'FORECAST.npy',mmap_mode='r',allow_pickle=False)
    items=[]
    for i,j in enumerate(jobs):
        if not i%10:
            assert not (out/'STOP').exists()
            isolation.require_available()
        items.append((j[0],cpu(*inputs(j,q))[0]))
    return me,items
def predict(out,role,src):
    cold=role=='FORECAST';ref=load(A/(role+'.json'))
    verify(ref['arrays'])
    assert rel(A/(role+'.npy')) in ref['arrays']
    q=np.load(A/(role+'.npy'),allow_pickle=False,mmap_mode='r')
    ids=[];jobs=[];arms={};order=ref['order']
    assert q.shape==(610,1301,13) and len(order)==610 and len(set(order))==610
    for i,name in enumerate(order):
        k=src['tasks'][name][0]
        z=ref['predictions'][name];m=z['readout']
        L=m['stop']-int(any(m['hit']))
        cmd=[np.asarray(z['action'],dtype='f4').tolist(),*z['subsequent']]
        assert len(cmd)==18-k and 0<=L<=(18-k)*100
        assert all(max(map(abs,r))<=1 for r in cmd)
        cmd=cmd[:max(1,(L+99)//100)]
        jobs.append((i,L,cmd));arms[name]=dict(index=i,limit=L,actions=cmd)
    if cold:ids,items=parallel(worker,out,jobs,True)
    else:
        items=[]
        for s in range(0,len(jobs),32):
            isolation.require_available()
            block=jobs[s:s+32]
            for job,(a,ctrl) in zip(block,tensor([inputs(j,q) for j in block],'cuda')):
                items.append((job[0],a))
    a=np.zeros((610,1301,10))
    assert len(set(i for i,x in items))==len(order)
    for i,values in items:
        z=arms[order[i]];L=z['limit']
        assert values.shape==(L+1,10) and np.isfinite(values).all()
        a[i,:L+1]=values
        z['stops']=[j for k,j in segments(L)]
        z['endpoints']=values[z['stops']].tolist()
    path=out/(role+'.npy')
    with path.open('xb') as f:np.save(f,a,allow_pickle=False)
    assert np.array_equal(a,np.load(path,allow_pickle=False))
    return dict(order=order,arms=arms,workers=ids,arrays={rel(path):sha(path)},labels_read=False,
        source_sha=sha(A/(role+'.json')),increments=sum(j[1] for j in jobs))
def work(role):
    out=start(role)
    try:
        src=load(out/'REGISTRATION.json')['source']
        if role=='FIXTURE':
            finish(out,role,'FOUR_CLOCK_BOUNDARIES',errors=fixture())
        elif role in ('FORECAST','MAIN_FORECAST'):
            assert not (out/'INDEPENDENT_START.json').exists()
            finish(out,role,'PREDICTION_ONLY',**predict(out,role,src))
        elif role=='SEAL':
            paths=[out/(n+'.json') for n in ('FORECAST','MAIN_FORECAST')]
            a,b=map(load,paths)
            assert a['wall_ns']<load(out/'MAIN_FORECAST_START.json')['wall_ns'] and a['order']==b['order']
            assert a['increments']==b['increments']<=610*1300 and not (a['labels_read'] or b['labels_read'])
            arrays=[]
            for r in (a,b):
                verify(r['arrays']);arrays.append(np.load(ROOT/next(iter(r['arrays'])),allow_pickle=False))
            err=float(abs(arrays[0]-arrays[1]).max());assert err<=1e-9
            finish(out,role,'NO_LABELS_SEALED',files={**{rel(p):sha(p) for p in paths},**a['arrays'],**b['arrays']},
                   compare=comp(a['arms'],b['arms']),max_error=err)
        elif role in ('INDEPENDENT','MAIN'):
            from t1244_score import assess
            f=out/'SEAL.json';doc=load(f);verify(doc['files'])
            assert doc['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            finish(out,role,'POST_SEAL_NO_FEEDBACK',seal=sha(f),**assess(src,out,role=='INDEPENDENT',parallel))
        else:
            from t1244_score import report
            assert role=='RESULT'
            a,b=[load(out/(r+'.json')) for r in ('INDEPENDENT','MAIN')]
            assert a['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            compare={k:comp(a[k],b[k]) for k in ('arms','pairs')}
            finish(out,role,'OFFLINE_ATTRIBUTION_ONLY',summary=report(a,b),compare=compare,seal=sha(out/'SEAL.json'),
                   audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'))
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1244','t1244_beat_drift',P,PRIOR,freeze,[[r,Path(__file__).name] for r in
       ('FIXTURE','FORECAST','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],dict(MiB=224,inputs=672,pairs=448,
        forecasts=610,synthetic=4,max_steps_per_route=610*1300,max_rows_per_route=610*1800,model_steps=0,calls=0))
