"""T1251. Inside-origin lidar return and exposure time. Frozen TRAIN only."""
from t1178_control import *
from t1240_response import extract,resource,compare,digest,M,summary
import numpy as np, math, multiprocessing as mp
X=R/'t1250_segment_risk'
Z=R/'t1247_rear_rate'
C=R/'t1246_crossed_commands'
B=R/'t1245_history_slip'
A=R/'t1242_remainder'
G=R/'t1243_contact_attribution'
P=D/'T1251_RAY_EXPOSURE.md'
PRIOR='ba86ffac971508b29f83e2dfd0adfbd2aebba95d2a0bbf930dfebcca084fa0f8'
CPUS=[8,9,10,11,12,13,15]
def freeze():
    assert sha(P)=='b7f52411adbe8299168ec980670a6b1c34f41a15cefd359bd35d83bb4125494e'
    ack=X/'RECEIPT.sha256'
    pins={rel(ack):'2ddc184a9dd6d6ff95696df84f17f80bb2f1db6a38c2789349c2344e81be735b'}
    for f in (ack,X/'SHA256.txt'):
        verify(pins)
        for s in f.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    verify(pins)
    reg=load(X/'REGISTRATION.json');ids=set(map(tuple,reg['retired']))
    for p in (X/'REGISTRATION.json',X/'CLOSEOUT.json',X/'LOCAL_READBACK.json',*X.glob('*_IDENTITY.json'),*X.glob('*_WORKER_*.json')):
        w=load(p);ids.add((w['pid'],w['ticks']))
    for n in ('t1251_rays.py','t1251_score.py'):
        pins[rel(E/n)]=sha(E/n)
    assert rel(E/'t1240_response.py') in pins
    src=reg['source'];assert len(src['pairs'])==448 and len(src['tasks'])==672
    assert all(f+'/decisions.jsonl' in pins for k,f in src['tasks'].values())
    assert all(f+'/ticks.jsonl.gz' in pins for k,f in src['tasks'].values())
    assert rel(E/'t1242_score.py') in pins
    for parent in (A,G,B,C,Z,X,R/'t1248_tick_onset'):
        verify(load(parent/'SEAL.json')['files'])
    for f in ['t1246_cross','t1247_state','t1244_math','t1091_r1_cold','t1091_r1_exporter']:
        assert rel(E/(f+'.py')) in pins
    for d in (R/'t1236_handoff_feasibility',R/'t1241_separate_constraint',X):
        for f in ('MAIN.json','INDEPENDENT.json'):assert rel(d/f) in pins
    for f in ('t1243_geometry.py','t1179_cold.py','t1179_main.py'):assert rel(E/f) in pins
    for p in [E/'t1109_fork.py',E/'t1091_r1_native_export.py',
         ROOT/'stage/runtime/mk-mini/training/e2e_phase10_lidar_v1/phase10_scene_e2e_env.py',
         ROOT/'stage/runtime/mk-mini/training/e2e_phase10_lidar_v7_curriculum/phase10_stage1a_dense_env.py']:
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    assert time.time()<1798156800
    return pins,ids,src
def child(pipe,core,out,cold,scoring):
    try:
        os.sched_setaffinity(0,{core});os.environ['CUDA_VISIBLE_DEVICES']=''
        pipe.send(('ready',who()))
        jobs=pipe.recv()
        if scoring:
            from t1251_score import decode
            result=decode(jobs,cold,out)
        else:
            from t1251_rays import worker
            result=worker(jobs,cold,out)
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
            from t1251_rays import fixture
            l=fixture(True);r=fixture(False)
            finish(out,role,'SYNTHETIC_RAYS',stats=compare(l,r),values=l)
        elif role in ('FORECAST','MAIN_FORECAST'):
            from t1251_rays import forecast
            assert not (out/'INDEPENDENT_START.json').exists()
            answer=forecast(src,out,role,parallel)
            finish(out,role,'RETURN_PROXY_NO_LABELS',**answer)
        elif role=='SEAL':
            f,g=[out/(r+'.json') for r in ('FORECAST','MAIN_FORECAST')]
            a,b=load(f),load(g)
            assert a['wall_ns']<load(out/'MAIN_FORECAST_START.json')['wall_ns']
            assert not (a['labels_read'] or b['labels_read'])
            st=compare([a[k] for k in ('records','orders','registered','squares','counts')],[b[k] for k in ('records','orders','registered','squares','counts')])
            files={rel(f):sha(f),rel(g):sha(g),**a['arrays'],**b['arrays']};verify(files)
            x,y=[np.load(out/(t+'_RAYS.npy'),mmap_mode='r',allow_pickle=False) for t in ('FORECAST','MAIN_FORECAST')]
            assert x.shape==y.shape==(610,1300,3)
            err=float(np.max(np.abs(x-y)))
            assert err<=1e-9
            assert len(a['squares'])==64 and len(a['orders'])==192 and len(a['registered'])==448 and len(a['records'])==672
            finish(out,role,'RETURN_LOCKED_BEFORE_SCORING',files=files,compare=st,series_max_error=err,counts=a['counts'],model_steps=0)
        elif role in ('INDEPENDENT','MAIN'):
            h=load(out/'SEAL.json');verify(h['files'])
            assert h['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            from t1251_score import score
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            data=score(src,out,role=='INDEPENDENT',parallel)
            finish(out,role,'TRAIN_CONTRAST',data=data,seal=sha(out/'SEAL.json'))
        else:
            from t1251_score import collect,audit
            assert role=='RESULT'
            a,b=[load(out/(r+'.json')) for r in ('INDEPENDENT','MAIN')]
            st=compare(a['data'],b['data'])
            summ=collect(b['data']);audit(a['data'],summ)
            finish(out,role,'OFFLINE_ATTRIBUTION',summary=summ,audit=sha(out/'INDEPENDENT.json'),
                primary=sha(out/'MAIN.json'),compare=st,seal=sha(out/'SEAL.json'))
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1251','t1251_ray_exposure',P,PRIOR,freeze,[[r,Path(__file__).name] for r in
       ('FIXTURE','FORECAST','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],dict(MiB=160,inputs=672,pairs=448,
       internal_step_cap_both=0,offline_query_cap=0,forecast_cap_each=610*1300,fixture_queries=144,interactions=64,score_rows_each=672*1800,pair_cap=192+448,synthetic_cases=3))
