"""T1284. One continuous joint forecast. Scoring after double seal."""
from t1178_control import *
from t1240_response import compare,resource,M
PRE=R/'t1283_ray_attribution'
PROTO=D/'T1284_LONGITUDINAL_BRIDGE.md'
PRIOR='584fe7914def97a73447de4a4ccc7706b6e0121c9423ef0144c82c3fc9efab32'
def freeze():
    assert sha(PROTO)=='5b53e371e96d4a989f70c70f5d7036284ef669a50a4cb71a3b00649bc67831ef'
    ack=PRE/'RECEIPT.sha256'
    pins={rel(ack):'02795ef4dccb792d69de5f8ee1c5d7885a13485358b42cfde90ed6713627a3f3'}
    for f in (ack,PRE/'SHA256.txt'):
        assert sha(f)==pins[rel(f)]
        for line in f.read_text().splitlines():assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==5167
    verify(pins)
    reg=load(PRE/'REGISTRATION.json')
    ids=set(map(tuple,reg['retired']))
    for p in PRE.glob('*.json'):
        w=load(p) if p.name not in ('INDEPENDENT.json','MAIN.json','RESULT.json','BOUNDARY.json','MAIN_BOUNDARY.json','CHECK_BOUNDARY.json','FORECAST.json','MAIN_FORECAST.json') else None
        if w and 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==2321 and load(PRE/'LOCAL_READBACK.json')['status_after']==PRIOR
    src=reg['source'];assert len(src['tasks'])==672 and len(src['pairs'])==448
    assert all(f+'/ticks.jsonl.gz' in pins for k,f in src['tasks'].values())
    assert all(f+'/decisions.jsonl' in pins for k,f in src['tasks'].values())
    for p in (E/'t1284_bridge.py',E/'t1284_score.py',E/'t1240_response.py',E/'t1165_compare.py',E/'t1178_control.py'):
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    return pins,ids,src
import multiprocessing as mp
CPUS=[8,9,10,11,12,13,15]
def child(pipe,core,out,cold,scoring):
    try:
        os.sched_setaffinity(0,{core});os.environ['CUDA_VISIBLE_DEVICES']=''
        pipe.send(('ready',who()))
        jobs=pipe.recv()
        assert scoring
        from t1284_score import decode
        result=decode(jobs,cold,out)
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


def work(role):
    out=start(role)
    try:
        src=load(out/'REGISTRATION.json')['source']
        if role=='FIXTURE':
            from t1284_bridge import fixture
            finish(out,role,'FOUR_EDGE_TESTS',examples=fixture())
        elif role in ('FORECAST','MAIN_FORECAST'):
            assert not (out/'INDEPENDENT_START.json').exists()
            if role=='MAIN_FORECAST':assert load(out/'FORECAST.json')['wall_ns']<load(out/'MAIN_FORECAST_START.json')['wall_ns']
            from t1284_bridge import pre
            finish(out,role,'CONTINUOUS_ENDPOINT',**pre(src,out,role))
        elif role=='SEAL':
            assert not (out/'INDEPENDENT_START.json').exists()
            files={};values=[]
            import numpy as np
            for tag in ['FORECAST','MAIN_FORECAST']:
                p=out/(tag+'.json');v=load(p)
                assert not v['labels_read'] and len(v['data']['arms'])==610 and v['forecast_steps']==738400
                files[rel(p)]=sha(p);values.append(v['data'])
                files.update(v['inputs']);files.update(v['arrays'])
            verify(files)
            x,y=[np.load(out/(tag+'_BRIDGE.npy'),mmap_mode='r',allow_pickle=False) for tag in ['FORECAST','MAIN_FORECAST']]
            assert x.shape==y.shape==(738400,10)
            diff=np.abs(x-y).max(0).tolist();assert max(diff)<=1e-9
            finish(out,role,'BRIDGE_SEALED',files=files,stats=compare(*values),series_error=diff,labels_read=False)
        elif role in ('INDEPENDENT','MAIN'):
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            seal0=load(out/'SEAL.json');verify(seal0['files'])
            assert not seal0['labels_read'] and seal0['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            from t1284_score import score
            detail=score(out,role,parallel)
            finish(out,role,'TWO_REWARD_SCORE',**detail,seal=sha(out/'SEAL.json'))
        else:
            assert role=='RESULT'
            a,b=[load(out/(t+'.json')) for t in ('INDEPENDENT','MAIN')]
            assert a['seal']==b['seal']==sha(out/'SEAL.json')
            stat=compare(a['data'],b['data']);ss=compare(a['summary'],b['summary'])
            import numpy as np
            x,y=[np.load(out/(tag+'_PARTS.npy'),mmap_mode='r') for tag in ('INDEPENDENT','MAIN')]
            assert x.shape==y.shape==(738400,13)
            dx=np.zeros(13)
            for j in range(0,len(x),30000):
                dx=np.maximum(dx,abs(x[j:j+30000]-y[j:j+30000]).max(0))
            assert max(dx)<=1e-9,dx
            s=b['summary']
            assert not s['actor_authorized']
            assert [s['tables'][k]['n'] for k in ('pairs','registered','squares')]==[170,404,58]
            finish(out,role,'OFFLINE_BRIDGE_ONLY',audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),
                   compare=stat,stepwise=dx.tolist(),summary_compare=ss,summary=s,seal=a['seal'])
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1284','t1284_longitudinal_bridge',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('FIXTURE','FORECAST','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=480,physics_per_route=0,logs_cold=0,logs_main=610,queries=0,synthetic=4,conditional_rays=3,active_steps=547521,
             pairs=640,squares=64,forecast_steps=738400,workers_max=14))
