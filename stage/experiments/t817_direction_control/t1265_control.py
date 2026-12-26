"""T1265. Within-beat and carried displacement in the laser term."""
from t1178_control import *
from t1240_response import compare,resource,M
import numpy as np, multiprocessing as mp
CPUS=[8,9,10,11,12,13,15]
PRE=R/'t1264_motion_return'
PROTO=D/'T1265_CARRY_NEAR.md'
PRIOR='b87e429e144d0bc687436aed282c68f9bfc6b5373c7643d098f941b7e019ac03'
def freeze():
    assert sha(PROTO)=='7a78f6b273478d287cf845145fbe90b864e0c5d1f28052cd36add0d9c3e87a10'
    ack=PRE/'RECEIPT.sha256'
    pins={rel(ack):'5e27d843ae78614fede93feab655af87744cf99a508938fa1f9f7ccca6d0506c'}
    for f in (ack,PRE/'SHA256.txt'):
        assert sha(f)==pins[rel(f)]
        for line in f.read_text().splitlines():assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==4265
    verify(pins)
    reg=load(PRE/'REGISTRATION.json')
    ids=set(map(tuple,reg['retired']))
    for p in PRE.glob('*.json'):
        w=load(p) if p.name not in ('INDEPENDENT.json','MAIN.json','RESULT.json') else None
        if w and 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==1918 and load(PRE/'LOCAL_READBACK.json')['status_after']==PRIOR
    src=reg['source'];assert len(src['tasks'])==672 and len(src['pairs'])==448
    assert all(f+'/ticks.jsonl.gz' in pins for k,f in src['tasks'].values())
    for p in (E/'t1265_near.py',E/'t1265_time.py',E/'t1265_score.py',E/'t1264_attribution.py',E/'t1264_score.py',E/'t1264_flow.py',E/'t1263_joint.py',E/'t1263_score.py',E/'t1262_expect.py',E/'t1240_response.py',E/'t1165_compare.py'):
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    return pins,ids,src
def child(pipe,core,out,cold,scoring):
    try:
        os.sched_setaffinity(0,{core});os.environ['CUDA_VISIBLE_DEVICES']=''
        pipe.send(('ready',who()))
        jobs=pipe.recv()
        if scoring:from t1265_time import decode
        else:from t1265_near import worker as decode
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
            from t1265_near import fixtures
            finish(out,role,'THREE_BEAT_CASES',examples=fixtures())
        elif role in ('FORECAST','MAIN_FORECAST'):
            assert not (out/'INDEPENDENT_START.json').exists()
            from t1265_near import forecast
            finish(out,role,'CARRY_NEAR_ONLY',**forecast(src,out,role,parallel))
        elif role=='SEAL':
            assert not (out/'INDEPENDENT_START.json').exists()
            from t1265_near import P,D0,I,B
            files={}
            for base in (P,D0,I,B,PRE):
                p=base/'SEAL.json'
                files[rel(p)]=sha(p);files.update(load(p)['files'])
            ps=[out/(t+'.json') for t in ('FORECAST','MAIN_FORECAST')]
            a,b=[load(f) for f in ps]
            assert not a['labels_read'] and not b['labels_read'] and a['wall_ns']<load(out/'MAIN_FORECAST_START.json')['wall_ns']
            for p,v in zip(ps,(a,b)):
                files[rel(p)]=sha(p);files.update(v['arrays'])
                assert v['forecast_steps']==738400
            verify(files)
            stats={k:compare(a[k],b[k]) for k in ('arms','groups')}
            x,y=[np.load(out/(t+'_FLOW.npy'),mmap_mode='r',allow_pickle=False) for t in ('FORECAST','MAIN_FORECAST')]
            assert x.shape==y.shape==(738400,5)
            err=float(abs(x-y).max());assert err<=1e-9
            finish(out,role,'FLOW_SEALED',files=files,stats=stats,series_error=err,labels_read=False)
        elif role in ('INDEPENDENT','MAIN'):
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            h=load(out/'SEAL.json');verify(h['files'])
            assert not h['labels_read'] and h['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            from t1265_score import score
            d,s=score(src,out,role,parallel)
            finish(out,role,'TRAIN_SCORE_ONLY',data=d,summary=s,seal=sha(out/'SEAL.json'))
        else:
            assert role=='RESULT'
            a,b=[load(out/(t+'.json')) for t in ('INDEPENDENT','MAIN')]
            assert a['seal']==b['seal']==sha(out/'SEAL.json')
            stat=compare(a['data'],b['data']);ss=compare(a['summary'],b['summary'])
            s=b['summary']
            assert s['tables']['pairs']['n']==170 and s['tables']['registered']['n']==404 and not s['actor_authorized']
            assert s['tables']['squares']['n']==58
            finish(out,role,'OFFLINE_CARRY_NEAR_ONLY',audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),
                   compare=stat,summary_compare=ss,summary=s,seal=a['seal'])
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1265','t1265_carry_near',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('FIXTURE','FORECAST','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=256,logs_per_route=610*1800,physics_per_route=0,ray_combinations=610*1300*32+738400*16,pairs=640,squares=64,forecast_steps=738400,
             synthetic=3,policy_queries=0,worker_seconds=125))
