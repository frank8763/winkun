"""T1260 one bounded offline readout with a separately sealed post-hoc audit."""
from t1178_control import *
from t1240_response import compare,resource,M
import numpy as np, multiprocessing as mp
CPUS=[8,9,10,11,12,13,15]
D57=R/'t1259_inertia_projection'
O=R/'t1257_steer_transfer'
J=R/'t1254_yaw_joint'
V=R/'t1256_lateral_prefix'
PROTO=D/'T1260_CHORD_RESIDUAL.md'
PRIOR='99da478d285b1b51a9313c043a31ec4263278651f00f97ee5da439e28c2f0577'
def freeze():
    assert sha(PROTO)=='0d13f20a8ea93e09d64843e9c3cb71d0faf5f9b23b358110825c2fac48a3b976'
    ack=D57/'RECEIPT.sha256'
    pins={rel(ack):'f72ae290958c947165ed880bf8d0093e640bbaee35be312be4697eb64dc0a5d0'}
    for f in (ack,D57/'SHA256.txt'):
        assert sha(f)==pins[rel(f)]
        for line in f.read_text().splitlines():assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==3936
    verify(pins)
    reg=load(D57/'REGISTRATION.json')
    ids=set(map(tuple,reg['retired']))
    for p in D57.glob('*.json'):
        w=load(p) if p.name not in ('INDEPENDENT.json','MAIN.json','RESULT.json') else None
        if w and 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==1707 and load(D57/'LOCAL_READBACK.json')['status_after']==PRIOR
    src=reg['source'];assert len(src['tasks'])==672 and len(src['pairs'])==448
    assert all(f+'/ticks.jsonl.gz' in pins for k,f in src['tasks'].values())
    for p in (M,E/'t1260_chord.py',E/'t1260_decompose.py',E/'t1260_score.py',E/'t1259_inertia.py',E/'t1259_score.py',E/'t1245_cold.py',E/'t1245_main.py',E/'t1257_score.py',E/'t1252_score.py',E/'t1252_scan.py',E/'t1254_shape.py',E/'t1253_shape.py',E/'t1243_score.py',
              E/'t1179_cold.py',E/'t1179_main.py',E/'t1255_score.py',E/'t1243_geometry.py',E/'t1246_cross.py'):
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    return pins,ids,src
def child(pipe,core,out,cold,scoring):
    try:
        os.sched_setaffinity(0,{core});os.environ['CUDA_VISIBLE_DEVICES']=''
        pipe.send(('ready',who()))
        jobs=pipe.recv()
        if scoring:from t1260_decompose import decode
        else:from t1260_chord import worker as decode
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
            from t1260_chord import fixtures
            a,b=fixtures(True),fixtures(False)
            finish(out,role,'THREE_CASES_VERIFIED',examples=a,compare=compare(a,b))
        elif role in ('FORECAST','MAIN_FORECAST'):
            assert not (out/'INDEPENDENT_START.json').exists()
            from t1260_chord import forecast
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
            for p in (R/'t1252_scan_clock',R/'t1245_history_slip',D57):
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
            errors=[u for v in a['records'].values() if v['valid'] for u in v['end_error']]
            assert len(errors)==1220 and max(errors)<=1e-9 and a['frames']==7384
            finish(out,role,'BOTH_ROUTES_LOCKED',files=files,series_error=err,stats=stats,labels_read=False)
        elif role in ('INDEPENDENT','MAIN'):
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            h=load(out/'SEAL.json');verify(h['files'])
            assert not h['labels_read'] and h['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            from t1260_score import score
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
            assert not s['actor_authorized'] and s['common_PIR']==544408
            assert s['combinations']<=610*2*3*256 and s['vs_I']['risk']['loss']['correct'][0]==3
            finish(out,role,'OFFLINE_CHORD_AND_ATTRIBUTION',audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),
                   compare=stat,summary_compare=ss,summary=s,seal=a['seal'])
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1260','t1260_chord_residual',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('FIXTURE','FORECAST','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=384,logs_per_route=610*1800,forecast_steps=738400,physics_per_route=0,
             max_attribution_poses_per_route=610*2*3*256,synthetic=3,policy_queries=0,worker_seconds=125))
