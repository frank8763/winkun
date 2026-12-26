"""T1261. Frozen P/D audit, seven disjoint return components, no new prediction."""
from t1178_control import *
from t1240_response import compare,resource,M
import numpy as np, multiprocessing as mp
CPUS=[8,9,10,11,12,13,15]
D57=R/'t1260_chord_residual'
O=R/'t1257_steer_transfer'
J=R/'t1254_yaw_joint'
V=R/'t1256_lateral_prefix'
PROTO=D/'T1261_ORDER_COMPATIBILITY.md'
PRIOR='187e68377fd3980f1c7500989b5739c574270c02587f860b31b1a7c24a131dba'
def freeze():
    assert sha(PROTO)=='050b70705c57de0b3e7fed3c918fc83ce45bc6207d508e41bce28364c048928c'
    ack=D57/'RECEIPT.sha256'
    pins={rel(ack):'7aca0bdf0ced8755bf0f3a5c347076cfac1062afb5bf71fcd0dc8087e579b5b7'}
    for f in (ack,D57/'SHA256.txt'):
        assert sha(f)==pins[rel(f)]
        for line in f.read_text().splitlines():assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==4013
    verify(pins)
    reg=load(D57/'REGISTRATION.json')
    ids=set(map(tuple,reg['retired']))
    for p in D57.glob('*.json'):
        w=load(p) if p.name not in ('INDEPENDENT.json','MAIN.json','RESULT.json') else None
        if w and 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==1758 and load(D57/'LOCAL_READBACK.json')['status_after']==PRIOR
    src=reg['source'];assert len(src['tasks'])==672 and len(src['pairs'])==448
    assert all(f+'/ticks.jsonl.gz' in pins for k,f in src['tasks'].values())
    for p in (E/'t1261_factor.py',E/'t1249_score.py',E/'t1250_clock.py',E/'t1240_response.py',E/'t1165_compare.py'):
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    return pins,ids,src
def child(pipe,core,out,cold,scoring):
    try:
        os.sched_setaffinity(0,{core});os.environ['CUDA_VISIBLE_DEVICES']=''
        pipe.send(('ready',who()))
        jobs=pipe.recv()
        assert scoring
        from t1249_score import decode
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
            from t1261_factor import fixtures
            finish(out,role,'THREE_MECHANICAL_CASES',examples=fixtures())
        elif role=='SEAL':
            assert not (out/'INDEPENDENT_START.json').exists()
            from t1261_factor import freeze_forecasts
            finish(out,role,'FROZEN_PD_NO_LABELS',**freeze_forecasts(src))
        elif role in ('INDEPENDENT','MAIN'):
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            h=load(out/'SEAL.json');verify(h['files'])
            assert not h['labels_read'] and h['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            from t1261_factor import score
            d,s=score(src,out,role,parallel)
            finish(out,role,'TRAIN_SCORE_ONLY',data=d,summary=s,seal=sha(out/'SEAL.json'))
        else:
            assert role=='RESULT'
            a,b=[load(out/(t+'.json')) for t in ('INDEPENDENT','MAIN')]
            assert a['seal']==b['seal']==sha(out/'SEAL.json')
            stat=compare(a['data'],b['data']);ss=compare(a['summary'],b['summary'])
            s=b['summary']
            assert s['pairs']['n']==170 and s['registered']['n']==404 and not s['actor_authorized']
            assert s['ticks']<=672*1800 and s['attribution_cells']<=2*640*128
            finish(out,role,'SEALED_COUNTERFACTUAL_ONLY',audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),
                   compare=stat,summary_compare=ss,summary=s,seal=a['seal'])
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1261','t1261_order_compatibility',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('FIXTURE','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=128,logs_per_route=672*1800,physics_per_route=0,attribution_cells=2*640*128,
             synthetic=3,policy_queries=0,worker_seconds=125))
