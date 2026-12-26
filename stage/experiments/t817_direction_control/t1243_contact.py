"""T1243. Single bounded contact attribution, no simulation or policy imports."""
from t1178_control import *
import numpy as np, math, concurrent.futures as cf, multiprocessing as mp
from t1165_compare import match
from t1243_geometry import geometry,local,forward,summarize,fixture
X=R/'t1242_remainder'
G=R/'t1236_handoff_feasibility'
MODEL=R/'t1128_factory/ASSEMBLY_CONTRACT.json'
P=D/'T1243_CONTACT_ATTRIBUTION.md'
PRIOR='87b9e60c69f622a06760dcdace2c5de2513c54e9adb7825c054177d9e2733df4'
CPUS=[8,9,10,11,12,13,15,24,25,26,27,28,29,31]
def comp(a,b):
    w=dict(exact=0,numeric=0,max_error=0.)
    match(a,b,w);return w
def freeze():
    assert sha(P)=='1ff4b84964bddb78c7340591cf2efbe3853091ed0439b257fe049dff878dc3e8'
    ack=X/'RECEIPT.sha256'
    pins={rel(ack):'f0a26ccc3a794b478d661cb76a2e71a8e3bdf32f8dc16063a8b1552ae9ccd5a5'}
    for f in (ack,X/'SHA256.txt'):
        verify(pins)
        for s in f.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    verify(pins)
    reg=load(X/'REGISTRATION.json');ids=set(map(tuple,reg['retired']))
    for p in (X/'REGISTRATION.json',X/'CLOSEOUT.json',X/'LOCAL_READBACK.json',*X.glob('*_IDENTITY.json')):
        w=load(p);ids.add((w['pid'],w['ticks']))
    for f in ('FORECAST','MAIN_FORECAST'):
        for w in load(X/(f+'.json'))['workers']:ids.add((w['pid'],w['ticks']))
    for n in ('t1243_geometry.py','t1243_score.py'):pins[rel(E/n)]=sha(E/n)
    for p in (MODEL,E/'t1179_cold.py',E/'t1179_main.py',E/'t1165_compare.py',X/'SEAL.json',X/'MAIN.json',X/'INDEPENDENT.json',
         G/'REGISTRATION.json',R/'t1137_hold/REGISTRATION.json'):assert rel(p) in pins,p
    verify(load(X/'SEAL.json')['files'])
    src=reg['source']
    assert len(src['pairs'])==448 and len(src['tasks'])==672
    assert all(f+'/ticks.jsonl.gz' in pins for k,f in src['tasks'].values())
    return pins,ids,src
def safe(out):
    assert not (out/'STOP').exists()
    isolation.require_available()
def archived(cold):
    path=X/('FORECAST.json' if cold else 'MAIN_FORECAST.json')
    read=load(path)
    base=ROOT/next(iter(read['arrays']))
    q=np.load(base,mmap_mode='r',allow_pickle=False)
    assert len(read['order'])==610 and q.shape==(610,1301,13)
    return read,q
def indices(n,b):
    for i in range(0,len(n),b):yield n[i:i+b]
def scan(batch,paths,fc,model,dev):
    qs=[];people=[]
    for i,name,L in batch:
        q,_=local(paths[i,:L+1],None,dev is None)
        qs.append(q[:-1]);people.append(forward(fc[name]['people'],L,dev is None))
    g=geometry(np.concatenate(qs),np.concatenate(people),model,dev)
    j=0;result={}
    for i,name,L in batch:
        result[i]=g[j:j+L].copy();j+=L
    assert j==len(g)
    return result
def worker(cpu,out,jobs,mode):
    os.sched_setaffinity(0,{cpu});os.environ['CUDA_VISIBLE_DEVICES']=''
    me=who();safe(out)
    assert me['cpu']==[cpu]
    if mode=='read':
        from t1243_score import decode
        items=[]
        for group in indices(jobs,5):
            safe(out);items.extend(decode(j,False) for j in group)
        return me,items
    ref,paths=archived(True);fc=ref['predictions'];model=load(MODEL)
    z={}
    if mode=='score':
        from t1243_score import solve,decode
        pp=np.load(out/'FORECAST.npy',mmap_mode='r',allow_pickle=False)
    for group in indices(jobs,6):
        safe(out)
        if mode=='scan':v=scan(group,paths,fc,model,None)
        else:
            items=[decode(j,True) for j in group]
            v=solve(items,paths,fc,pp,model,None)
        assert not v.keys()&z.keys();z.update(v)
    return me,z
def parallel(out,jobs,mode):
    with cf.ProcessPoolExecutor(len(CPUS),mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(worker,cpu,out,jobs[j::len(CPUS)],mode) for j,cpu in enumerate(CPUS)]
        while True:
            _,remain=cf.wait(futures,timeout=1.5)
            if not remain:break
            health()
        ids=[];data=[] if mode=='read' else {}
        for f in futures:
            me,v=f.result();ids.append(me)
            if mode=='read':data.extend(v)
            else:
                assert not v.keys()&data.keys()
                data.update(v)
    retire([(q['pid'],q['ticks']) for q in ids])
    assert len(data)==len(jobs)
    return ids,data
def forecast(src,out,role):
    cold=role=='FORECAST';ref,poses=archived(cold);fc=ref['predictions']
    jobs=[(i,n,fc[n]['readout']['stop']) for i,n in enumerate(ref['order'])]
    if cold:
        ids,values=parallel(out,jobs,'scan')
    else:
        from t1179_main import Device
        dev=Device();model=load(MODEL);ids=[];values={}
        for block in indices(jobs,24):
            safe(out);values.update(scan(block,poses,fc,model,dev))
    book={};arr=np.zeros((610,1300,2,2))
    for i,n,L in jobs:
        g=values[i];arr[i,:L]=g
        r=book[n]=summarize(g,cold)
        comp(r,{k:fc[n]['readout'][k] for k in r})
    dirs={}
    for n,(a,b) in src['pairs'].items():
        dirs[n]=book[a]['D']-book[b]['D'] if a in book and b in book else None
    diff=comp(dirs,ref['directions'])
    p=out/(role+'.npy')
    with p.open('xb') as f:np.save(f,arr,allow_pickle=False)
    assert np.array_equal(arr,np.load(p,allow_pickle=False))
    return dict(workers=ids,arrays={rel(p):sha(p)},summary=book,order=ref['order'],directions=dirs,
                prior_diff=diff,person_steps=sum(t[2] for t in jobs)*2,labels_read=False)
def score(src,out,cold):
    import t1243_score as audit
    ref,paths=archived(cold);fc=ref['predictions']
    c=audit.cards(src)
    jobs=[(i,n,*src['tasks'][n],c[n],fc[n]['readout']['stop']) for i,n in enumerate(ref['order'])]
    if cold:
        ids,traces=parallel(out,jobs,'score')
    else:
        ids,items=parallel(out,jobs,'read')
        from t1179_main import Device
        dev=Device();model=load(MODEL)
        pp=np.load(out/'MAIN_FORECAST.npy',mmap_mode='r',allow_pickle=False)
        traces={}
        for batch in indices(items,20):
            safe(out)
            traces.update(audit.solve(batch,paths,fc,pp,model,dev))
    assert set(traces)==set(ref['order'])
    old=load(X/('INDEPENDENT.json' if cold else 'MAIN.json'))['data']
    return dict(rows=audit.tags(traces,old),workers=ids)
def work(role):
    out=start(role)
    try:
        src=load(out/'REGISTRATION.json')['source']
        if role=='FIXTURE':
            z=fixture(True);s=comp(z,fixture(False))
            finish(out,role,'SYNTHETIC_CLOCK_AND_SUBSETS',check=s)
        elif role in ('FORECAST','MAIN_FORECAST'):
            assert not (out/'INDEPENDENT_START.json').exists()
            finish(out,role,'PREDICTED_GEOMETRY_ONLY',**forecast(src,out,role))
        elif role=='SEAL':
            f=[out/(r+'.json') for r in ('FORECAST','MAIN_FORECAST')];a,b=map(load,f)
            assert a['wall_ns']<load(out/'MAIN_FORECAST_START.json')['wall_ns']
            assert a['order']==b['order'] and not (a['labels_read'] or b['labels_read'])
            assert a['person_steps']==b['person_steps']<=610*1300*2
            arrays=[]
            for y in (a,b):
                verify(y['arrays']);arrays.append(np.load(ROOT/next(iter(y['arrays'])),allow_pickle=False))
            assert np.array_equal(arrays[0][...,1],arrays[1][...,1])
            err=float(abs(arrays[0][...,0]-arrays[1][...,0]).max());assert err<=1.e-9
            finish(out,role,'GEOMETRY_SEALED',files={**{rel(p):sha(p) for p in f},**a['arrays'],**b['arrays']},
               error=err,check=comp(a['summary'],b['summary']),directions=comp(a['directions'],b['directions']))
        elif role in ('INDEPENDENT','MAIN'):
            sealfile=out/'SEAL.json';z=load(sealfile);verify(z['files'])
            assert z['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            finish(out,role,'COMMON_PREFIX_ONLY',seal=sha(sealfile),**score(src,out,role=='INDEPENDENT'))
        else:
            assert role=='RESULT'
            import t1243_score as audit
            a,b=[load(out/(r+'.json')) for r in ('INDEPENDENT','MAIN')]
            assert a['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            check=comp(a['rows'],b['rows'])
            summary=audit.report(b['rows'],a['rows'],load(X/'INDEPENDENT.json')['data'])
            finish(out,role,'ATTRIBUTION_ONLY',summary=summary,compare=check,seal=sha(out/'SEAL.json'),
                audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'))
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1243','t1243_contact_attribution',P,PRIOR,freeze,[[r,Path(__file__).name] for r in
       ('FIXTURE','FORECAST','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],dict(MiB=112,inputs=672,pairs=448,
        forecasts=610,synthetic_points=2,subset_count=32,max_common=610*1300,max_local=610*4,steps=0,calls=0))
