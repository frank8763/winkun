"""T1285. Frozen position, drive and survival. Scoring after double seal."""
from t1178_control import *
from t1240_response import compare,resource,M
PRE=R/'t1284_longitudinal_bridge'
PROTO=D/'T1285A_COMMON_CLOCK_CONTINUATION.md'
PRIOR='781e2da19bf9937b466b620ccdefff33eb12f3fc6964da8f6639faed6ad7c108'
ORIG=R/'t1285_common_clock'
def freeze():
    assert sha(PROTO)=='bd5ab01b2a681a3ff5e8cf9d01020e03bb7b1c9fad650bf05b9b383e04e872da'
    assert sha(ORIG/'REGISTRATION.json')=='44ab7c8c3ec617e3da470996e5d99b4db2193c511f2475316a7821d550ac13f3'
    assert len(list(ORIG.iterdir()))==9 and bytes_used(ORIG)==61137458
    assert not list(ORIG.glob('MAIN*')) and not (ORIG/'SEAL.json').exists()
    assert sha(ORIG/'FORECAST.json')=='16ecc02eec537dcccc0e5bee21b8a52f987bfbe61e45bffd153d0e37165f9b05'
    assert sha(ORIG/'FIXTURE.json')=='4a781bc4dbfa44142185d954f269644a5230b45d25ee9d613bfc1ebac4f8ad0b'
    assert sha(ORIG/'FAILURE_1798257706592809291.json')=='0e986b7a57a92875a6102d95e4ade57531967dad1233bad2fd4c566a5bf945c3'
    reg=load(ORIG/'REGISTRATION.json');pins=reg['pins'];verify(pins)
    ids=set(map(tuple,reg['retired']))
    for p in ORIG.iterdir():
        pins[rel(p)]=sha(p)
        if p.suffix=='.json':
            w=load(p)
            if 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==2340 and reg['prior_status']==PRIOR
    fc=load(ORIG/'FORECAST.json');assert not fc['labels_read'];verify(fc['arrays']);verify(fc['inputs'])
    ref=(E/'t1285_score.py').read_text();f=E/'t1285a_score.py'
    assert ref.count('out/(tag+')==2 and ref.replace('out/(tag+','((R/"t1285_common_clock") if cold else out)/(tag+')==f.read_text()
    pins[rel(f)]=sha(f)
    return pins,ids,reg['source']
import multiprocessing as mp
CPUS=[8,9,10,11,12,13,15]
def child(pipe,core,out,cold,scoring):
    try:
        os.sched_setaffinity(0,{core});os.environ['CUDA_VISIBLE_DEVICES']=''
        pipe.send(('ready',who()))
        jobs=pipe.recv()
        assert scoring
        from t1285a_score import decode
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
        if role=='MAIN_FORECAST':
            assert not (out/'INDEPENDENT_START.json').exists()
            assert load(ORIG/'FORECAST.json')['wall_ns']<load(out/'MAIN_FORECAST_START.json')['wall_ns']
            from t1285_predict import pre
            finish(out,role,'COMMON_TRAJECTORY',**pre(src,out,role))
        elif role=='SEAL':
            assert not (out/'INDEPENDENT_START.json').exists()
            files={};values=[]
            import numpy as np
            for tag in ['FORECAST','MAIN_FORECAST']:
                p=(ORIG if tag=='FORECAST' else out)/(tag+'.json');v=load(p)
                assert not v['labels_read'] and len(v['data']['arms'])==610 and v['forecast_steps']==738400
                files[rel(p)]=sha(p);values.append(v['data'])
                files.update(v['inputs']);files.update(v['arrays'])
            verify(files)
            x,y=[np.load((ORIG if tag=='FORECAST' else out)/(tag+'_CLOCK.npy'),mmap_mode='r',allow_pickle=False) for tag in ['FORECAST','MAIN_FORECAST']]
            assert x.shape==y.shape==(738400,10)
            diff=np.abs(x-y).max(0).tolist();assert max(diff)<=1e-9
            finish(out,role,'CLOCK_SEALED',files=files,stats=compare(*values),series_error=diff,labels_read=False)
        elif role in ('INDEPENDENT','MAIN'):
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            seal0=load(out/'SEAL.json');verify(seal0['files'])
            assert not seal0['labels_read'] and seal0['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            from t1285a_score import score
            detail=score(out,role,parallel)
            finish(out,role,'THREE_REWARD_SCORE',**detail,seal=sha(out/'SEAL.json'))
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
            finish(out,role,'OFFLINE_CLOCK_ONLY',audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),
                   compare=stat,stepwise=dx.tolist(),summary_compare=ss,summary=s,seal=a['seal'])
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1285A','t1285a_common_clock_continuation',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=420,physics_per_route=0,logs_cold=610,logs_main=610,queries=0,synthetic=0,carried_cold=738400,forecast_terms=3,active_steps=547521,
             pairs=640,squares=64,forecast_steps=738400,workers_max=14))
