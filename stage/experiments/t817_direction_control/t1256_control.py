"""T1256. One-shot frozen prefix geometry audit, no simulation or policy calls."""
from t1178_control import *
from t1240_response import extract,resource,compare,digest,M,summary
import numpy as np, math, multiprocessing as mp
X=R/'t1255_tilt_prefix'
Z=R/'t1247_rear_rate'
C=R/'t1246_crossed_commands'
B=R/'t1245_history_slip'
A=R/'t1242_remainder'
G=R/'t1243_contact_attribution'
P=D/'T1256_LATERAL_PREFIX.md'
PRIOR='bda5fd12883f86bf6641d43d3007ce1d640157f1d3078fd19fb05a37edab3e2c'
CPUS=[8,9,10,11,12,13,15]
def freeze():
    assert sha(P)=='7f5a8efb606ddc07022efdfebd432977ab1fdaf2efd8338ab3a4e85d4dd05835'
    ack=X/'RECEIPT.sha256'
    pins={rel(ack):'ac18afaca3af50f99eb938f464c88793d7673c9f1d340bd57a4b3a33e7cba433'}
    for f in (ack,X/'SHA256.txt'):
        verify(pins)
        for s in f.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    verify(pins)
    reg=load(X/'REGISTRATION.json');ids=set(map(tuple,reg['retired']))
    for p in (X/'REGISTRATION.json',X/'CLOSEOUT.json',X/'LOCAL_READBACK.json',*X.glob('*_IDENTITY.json'),*X.glob('*_WORKER_*.json')):
        w=load(p);ids.add((w['pid'],w['ticks']))
    for n in ('t1256_shape.py','t1256_score.py'):
        pins[rel(E/n)]=sha(E/n)
    assert rel(E/'t1240_response.py') in pins
    src=reg['source'];assert len(src['pairs'])==448 and len(src['tasks'])==672
    assert all(f+'/decisions.jsonl' in pins for k,f in src['tasks'].values())
    assert all(f+'/ticks.jsonl.gz' in pins for k,f in src['tasks'].values())
    assert rel(E/'t1242_score.py') in pins
    for parent in (A,G,B,C,Z,X,R/'t1248_tick_onset',R/'t1250_segment_risk'):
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
    for p in (M,E/'t1243_score.py',E/'t1250_clock.py',E/'t1251_rays.py',R/'t979_policy/fit/RESULT.json',R/'t1137_hold/REGISTRATION.json'):
        assert rel(p) in pins
    assert pins[rel(X/'RESULT.json')]=='ebfb385f231926c07401e08a8a15b0791605cbf14a1192b7a387bd11b1d381e1'
    assert pins[rel(X/'REGISTRATION.json')]=='fd235d5c176b08ee82c3ea11164048f37ac651eda0f929f2bc3a1a2e38ad590b'
    assert load(X/'LOCAL_READBACK.json')['status_after']==PRIOR
    assert len(ids)==1507
    for f in ('t1255_score.py','t1254_shape.py','t1253_shape.py','t1177_gpu.py','t1165_compare.py','t1246_cross.py'):
        assert rel(E/f) in pins
    return pins,ids,src
def child(pipe,core,out,cold,scoring):
    try:
        os.sched_setaffinity(0,{core});os.environ['CUDA_VISIBLE_DEVICES']=''
        pipe.send(('ready',who()))
        jobs=pipe.recv()
        if scoring:
            from t1256_score import decode
            result=decode(jobs,cold,out)
        else:
            from t1256_shape import worker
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
def check_series(out,roles,tag,shape):
    x,y=[np.load(out/(r+'_'+tag+'.npy'),allow_pickle=False,mmap_mode='r') for r in roles]
    assert x.shape==y.shape==shape
    maxerr=0.
    for j in range(0,len(x),40000):
        d=float(np.max(abs(x[j:j+40000]-y[j:j+40000])))
        assert d<=1.e-9,(tag,j,d)
        maxerr=max(d,maxerr)
    return maxerr
def work(role):
    out=start(role)
    try:
        src=load(out/'REGISTRATION.json')['source']
        if role=='FIXTURE':
            from t1256_shape import fixture
            l=fixture(True);r=fixture(False)
            finish(out,role,'SYNTHETIC_LATERAL',stats=compare(l,r),values=l)
        elif role in ('FORECAST','MAIN_FORECAST'):
            from t1256_shape import forecast
            assert not (out/'INDEPENDENT_START.json').exists()
            answer=forecast(src,out,role,parallel)
            finish(out,role,'FROZEN_LATERAL_UNSCORED',**answer)
        elif role=='SEAL':
            f,g=[out/(r+'.json') for r in ('FORECAST','MAIN_FORECAST')]
            a,b=load(f),load(g)
            assert a['wall_ns']<load(out/'MAIN_FORECAST_START.json')['wall_ns']
            assert not (a['labels_read'] or b['labels_read'])
            st=compare(a['index'],b['index']);assert a['steps']==b['steps']==547807
            assert len(a['index'])==672 and sum(v['valid'] for v in a['index'].values())==610
            files={rel(f):sha(f),rel(g):sha(g),**a['arrays'],**b['arrays']}
            for parent in (X,B):
                files.update(load(parent/'SEAL.json')['files'])
            verify(files)
            err=check_series(out,['FORECAST','MAIN_FORECAST'],'Y_MM',(a['steps'],1))
            finish(out,role,'LATERAL_PROXY_LOCKED',files=files,compare=st,series_error=err,steps=a['steps'])
        elif role in ('INDEPENDENT','MAIN'):
            h=load(out/'SEAL.json');verify(h['files'])
            assert h['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            from t1256_score import score
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            data,arrays,summ=score(src,out,role=='INDEPENDENT',parallel)
            finish(out,role,'POSTHOC_PREFIX',data=data,arrays=arrays,summary=summ,seal=sha(out/'SEAL.json'))
        else:
            from t1256_score import audit
            assert role=='RESULT'
            a,b=[load(out/(r+'.json')) for r in ('INDEPENDENT','MAIN')]
            st=compare(a['data'],b['data'])
            err=check_series(out,['INDEPENDENT','MAIN'],'LATERAL',(a['data']['steps'],2,5))
            sa=a['summary'];summ=b['summary'];st2=compare(sa,summ)
            audit(a['data'],sa);audit(b['data'],summ)
            finish(out,role,'OFFLINE_ATTRIBUTION',summary=summ,summary_compare=st2,series_error=err,audit=sha(out/'INDEPENDENT.json'),
                primary=sha(out/'MAIN.json'),compare=st,seal=sha(out/'SEAL.json'))
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1256','t1256_lateral_prefix',P,PRIOR,freeze,[[r,Path(__file__).name] for r in
       ('FIXTURE','FORECAST','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],dict(MiB=208,inputs=672,score_arms=610,missing=62,
        steps_each=610*1300,forecast_each=610*1300,score_log_cap_each=610*1800,whole_per_person_per_step=1,
        pinned_points=2036,point_budget_per_route_each=610*9,interactions=64,registered=448,primary=192,synthetic_cases=3,
        policy_queries=0,new_physics_steps=0))
