"""Single internal dynamics forecast. Locked commands, no policy or optimizer updates."""
from t1178_control import *
from t1240_response import compare,resource,M
import numpy as np, multiprocessing as mp
CPUS=[8,9,10,11,12,13,15]
D57=R/'t1258_steer_bound'
O=R/'t1257_steer_transfer'
J=R/'t1254_yaw_joint'
V=R/'t1256_lateral_prefix'
PROTO=D/'T1259_INERTIA_PROJECTION.md'
PRIOR='90a478c89fa590fe4bcba0e8c02d208f6a04362384f2749dbff29e78fd5b7d8e'
def freeze():
    assert sha(PROTO)=='cfbe750f16351db2c0adbf4a657e49a124e2d14ad3b16c5172d528728983999a'
    ack=D57/'RECEIPT.sha256'
    pins={rel(ack):'53449a28f456fc8c92c29500dc251fa162b0f585b4bb4e1cc5c01477f0ef18cc'}
    for f in (ack,D57/'SHA256.txt'):
        assert sha(f)==pins[rel(f)]
        for line in f.read_text().splitlines():assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==3860
    verify(pins)
    reg=load(D57/'REGISTRATION.json')
    ids=set(map(tuple,reg['retired']))
    for p in D57.glob('*.json'):
        w=load(p) if p.name not in ('INDEPENDENT.json','MAIN.json','RESULT.json') else None
        if w and 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==1656 and load(D57/'LOCAL_READBACK.json')['status_after']==PRIOR
    src=reg['source'];assert len(src['tasks'])==672 and len(src['pairs'])==448
    assert all(f+'/ticks.jsonl.gz' in pins for k,f in src['tasks'].values())
    for p in (M,E/'t1259_inertia.py',E/'t1259_score.py',E/'t1245_cold.py',E/'t1245_main.py',E/'t1257_score.py',E/'t1252_score.py',E/'t1252_scan.py',E/'t1254_shape.py',E/'t1253_shape.py',E/'t1243_score.py',
              E/'t1179_cold.py',E/'t1179_main.py',E/'t1255_score.py',E/'t1243_geometry.py',E/'t1246_cross.py'):
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    return pins,ids,src
def child(pipe,core,out,cold,scoring):
    try:
        os.sched_setaffinity(0,{core});os.environ['CUDA_VISIBLE_DEVICES']=''
        pipe.send(('ready',who()))
        jobs=pipe.recv()
        if scoring:from t1259_score import decode
        else:from t1259_inertia import worker as decode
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
            from t1259_inertia import fixtures
            a,b=fixtures(True),fixtures(False)
            finish(out,role,'THREE_CASES_VERIFIED',examples=a,compare=compare(a,b))
        elif role in ('FORECAST','MAIN_FORECAST'):
            assert not (out/'INDEPENDENT_START.json').exists()
            from t1259_inertia import forecast
            v=forecast(src,out,role,parallel)
            finish(out,role,'FROZEN_FORECAST_NO_LABELS',**v)
        elif role=='SEAL':
            assert not (out/'INDEPENDENT_START.json').exists()
            paths=[out/(t+'.json') for t in ('FORECAST','MAIN_FORECAST')]
            a,b=map(load,paths)
            assert not a['labels_read'] and not b['labels_read']
            assert a['wall_ns']<load(out/'MAIN_FORECAST_START.json')['wall_ns']
            stats={k:compare(a[k],b[k]) for k in ('records','orders','registered','squares','columns','steps','forecast_steps','queries','frames')}
            files={rel(p):sha(p) for p in paths}
            for r in (a,b):files.update(r['arrays'])
            for p in (R/'t1252_scan_clock',R/'t1245_history_slip'):
                files.update(load(p/'SEAL.json')['files'])
            verify(files)
            x,y=[np.load(out/(k+'_TRACE.npy'),allow_pickle=False,mmap_mode='r') for k in ('FORECAST','MAIN_FORECAST')]
            assert x.shape==y.shape==(738400,17)
            err=0.
            for j in range(0,len(x),24000):
                v=x[j:j+24000];w=y[j:j+24000]
                err=max(err,float(abs(v-w).max()))
                assert err<=1e-9 and np.array_equal(v[:,15:],w[:,15:])
                assert np.array_equal(v[:,13:15]<=0,w[:,13:15]<=0) and np.array_equal(v[:,13:15]<50,w[:,13:15]<50)
            assert len(a['records'])==672 and sum(v['valid'] for v in a['records'].values())==610
            assert [len(a[k]) for k in ('orders','registered','squares')]==[192,448,64]
            costs=[r for v in a['records'].values() if v['valid'] for r in v['projection']]
            assert len(costs)==3660 and all(r['cost'][1]<=r['cost'][0]+1e-9 for r in costs)
            finish(out,role,'BOTH_ROUTES_LOCKED',files=files,series_error=err,stats=stats,labels_read=False)
        elif role in ('INDEPENDENT','MAIN'):
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            h=load(out/'SEAL.json');verify(h['files'])
            assert not h['labels_read'] and h['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            from t1259_score import score
            d,s=score(src,out,role,parallel)
            finish(out,role,'TRAIN_SCORE_ONLY',data=d,summary=s,seal=sha(out/'SEAL.json'))
        else:
            assert role=='RESULT'
            a,b=[load(out/(t+'.json')) for t in ('INDEPENDENT','MAIN')]
            assert a['seal']==b['seal']==sha(out/'SEAL.json')
            stat=compare(a['data'],b['data']);ss=compare(a['summary'],b['summary'])
            s=b['summary']
            assert s['n']==610 and s['missing']==62 and s['conflict']==46 and s['support']==2
            assert [s['rank'][k]['correct'][0] for k in ('primary','registered','interaction')]==[159,397,52]
            assert s['metrics']['role']['correct'][0]==604 and s['metrics']['exact']['correct'][0]==426
            assert not s['actor_authorized']
            finish(out,role,'OFFLINE_INTERNAL_MODEL_ONLY',audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),
                   compare=stat,summary_compare=ss,summary=s,seal=a['seal'])
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1259','t1259_inertia_projection',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('FIXTURE','FORECAST','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=320,logs_per_route=610*1800,forecast_max_steps=610*1300,physics_per_route=610*1800,
             correction_count=3660,synthetic=3,policy_queries=0,worker_seconds=125))
