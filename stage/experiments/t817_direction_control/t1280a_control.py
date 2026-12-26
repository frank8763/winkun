"""T1280. Single visible-history incremental flow. Scoring after double seal."""
from t1178_control import *
from t1240_response import compare,resource,M
PRE=R/'t1279_carry_contrast'
PROTO=D/'T1280A_RAY_CONTINUATION.md'
PRIOR='0777786d0276abe449fbc1357ffc085f43f7aacccfcd6d731952e25d698c869c'
ORIG=R/'t1280_history_flow'
def freeze():
    assert sha(PROTO)=='78b7881404e0a3c4bfee726b9d9dfbdf408ce2e20028e3a4f80b54b288c79f6a'
    assert sha(ORIG/'REGISTRATION.json')=='314418f8f435a2a4d95b2b0609630efa581a02d0d34d77c54775779304c180c7'
    assert len(list(ORIG.iterdir()))==12 and bytes_used(ORIG)==96983437
    assert sha(ORIG/'FORECAST.json')=='64022e9d58b2e4fb9a5224c816021897aed4450860532b0329383a3da5598430'
    assert sha(ORIG/'MAIN_FORECAST_EXCEPTION.json')=='f2c95ab909962abfe883bccb20b5018daadd34e589c0861e53e02cb55021898d'
    reg=load(ORIG/'REGISTRATION.json');pins=reg['pins'];verify(pins)
    ids=set(map(tuple,reg['retired']))
    for p in ORIG.iterdir():
        pins[rel(p)]=sha(p)
        if p.suffix=='.json':
            w=load(p)
            if 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==2200 and reg['prior_status']==PRIOR
    verify(load(ORIG/'FORECAST.json')['arrays'])
    for ext,a,b in [('flow','centers.reshape(-1,2)','centers.reshape(-1,2,2)'),('score','out/(tag+','((R/"t1280_history_flow") if cold else out)/(tag+')]:
        ref=E/f't1280_{ext}.py';f=E/f't1280a_{ext}.py'
        assert ref.read_text().replace(a,b)==f.read_text() and a in ref.read_text()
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
        from t1280a_score import decode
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
            from t1280a_flow import fixture
            finish(out,role,'FOUR_EDGE_TESTS',examples=fixture())
        elif role in ('FORECAST','MAIN_FORECAST'):
            assert not (out/'INDEPENDENT_START.json').exists()
            if role=='MAIN_FORECAST':assert load(ORIG/'FORECAST.json')['wall_ns']<load(out/'MAIN_FORECAST_START.json')['wall_ns']
            from t1280a_flow import pre
            finish(out,role,'HISTORY_FLOW_BOTH_TERMS',**pre(src,out,role))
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
            x,y=[np.load((ORIG if tag=='FORECAST' else out)/(tag+'_DELTA.npy'),mmap_mode='r',allow_pickle=False) for tag in ['FORECAST','MAIN_FORECAST']]
            assert x.shape==y.shape==(738400,16)
            diff=np.abs(x-y).max(0).tolist();assert max(diff)<=1e-9
            finish(out,role,'FLOW_FORECAST_SEALED',files=files,stats=compare(*values),series_error=diff,labels_read=False)
        elif role in ('INDEPENDENT','MAIN'):
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            seal0=load(out/'SEAL.json');verify(seal0['files'])
            assert not seal0['labels_read'] and seal0['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            from t1280a_score import score
            data,summary=score(out,role,parallel)
            finish(out,role,'FROZEN_TEN_TERM_SCORE',data=data,summary=summary,seal=sha(out/'SEAL.json'))
        else:
            assert role=='RESULT'
            a,b=[load(out/(t+'.json')) for t in ('INDEPENDENT','MAIN')]
            assert a['seal']==b['seal']==sha(out/'SEAL.json')
            stat=compare(a['data'],b['data']);ss=compare(a['summary'],b['summary'])
            s=b['summary']
            assert not s['actor_authorized']
            assert [s['tables'][k]['n'] for k in ('pairs','registered','squares')]==[170,404,58]
            finish(out,role,'OFFLINE_HISTORY_FLOW_ONLY',audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),
                   compare=stat,summary_compare=ss,summary=s,seal=a['seal'])
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1280A','t1280a_ray_continuation',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=161,lost_intermediate_steps_max=14400,continuation_steps=677400,references=1,physics_per_route=0,logs_per_route=610,queries=0,synthetic=0,ray_combinations=1,scoring_combinations=0,history_segments=3050,packets=3660,
             pairs=640,squares=64,forecast_steps=738400,workers_max=14))
