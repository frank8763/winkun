"""Score-only continuation. Never invokes original launch or forecasts."""
from t1178_control import *
from t1240_response import compare,resource
import numpy as np, multiprocessing as mp
CPUS=[8,9,10,11,12,13,15]
O=R/'t1257_steer_transfer'
PROTO=D/'T1257A_SCORE_CONTINUATION.md'
PRIOR='b67f257cd7deb1dcedc8624ec99f43a7331e08d24aedb5bf86fc4498e11ada7d'
def freeze():
    assert sha(PROTO)=='1c48ccd536663aabd0101ccbff274a3567c4fcffe60441d0c56199389d80de1b'
    known={'REGISTRATION.json':'90d4b35e5b77eab6ff25f2491069267d98be0c7c08d0e78db843781449e08bb2',
        'INDEPENDENT_EXCEPTION.json':'ec08f63754d97c93708584a30c7f6884b9d15c7d3c826c64e0965ef4ba8cafa3',
        'FAILURE_1798164157343242261.json':'39b9281c27560006f9064c8e51c339bf472ba8d3639e72e74f1b229839ec1a93',
        'FORECAST.json':'ff44c95c6664e868b7d5e43ded16af362b1cd6be5a0e05848fa59307ae7c683c',
        'MAIN_FORECAST.json':'be352972a66fd518b58245197590afed3a90864cd1b0d6ee88308c7b65473ae5',
        'SEAL.json':'c64d9c622e06517c1b3374df092d18618d50637a6df4f22fbb344cf12574e578'}
    for f,h in known.items():assert sha(O/f)==h
    reg=load(O/'REGISTRATION.json');pins=reg['pins'].copy();assert len(pins)==3704
    verify(pins);seal=load(O/'SEAL.json');verify(seal['files'])
    assert seal['wall_ns']<load(O/'INDEPENDENT_START.json')['wall_ns'] and reg['prior_status']==PRIOR
    assert all(not load(O/(r+'.json'))['labels_read'] for r in ('FORECAST','MAIN_FORECAST'))
    assert len(list(O.iterdir()))==54 and bytes_used(O)==73597734
    assert not any((O/x).exists() for x in ['STOP','MAIN_START.json','INDEPENDENT.json','RESULT.json','CLOSEOUT.json'])
    ids=set(map(tuple,reg['retired']))
    for p in O.iterdir():
        assert p.is_file()
        pins[rel(p)]=sha(p)
        if p.suffix=='.json':
            v=load(p)
            if 'pid' in v:ids.add((v['pid'],v['ticks']))
    assert len(ids)==1599
    pins[rel(E/'t1257a_score.py')]=sha(E/'t1257a_score.py')
    assert rel(R/'t1253_drift_onset/INDEPENDENT_SERIES.npy') in pins
    return pins,ids,reg['source']
def child(pipe,core,out,cold,scoring):
    try:
        os.sched_setaffinity(0,{core});os.environ['CUDA_VISIBLE_DEVICES']=''
        pipe.send(('ready',who()))
        jobs=pipe.recv()
        from t1257a_score import decode
        assert scoring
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
        import t1257a_score as s
        h=load(O/'SEAL.json');verify(h['files'])
        key=sha(O/'SEAL.json')
        if role=='CHECK_INTERFACE':
            finish(out,role,'NAMED_INPUTS',checked=s.fixture(),seal=key)
        elif role in ('INDEPENDENT','MAIN'):
            assert load(out/'CHECK_INTERFACE.json')['checked']
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            src=load(out/'REGISTRATION.json')['source']
            d,arr,summary,counts=s.score(src,out,role=='INDEPENDENT',parallel)
            finish(out,role,'SCORED_ORIGINAL_IMMUTABLE_FORECASTS',data=d,arrays=arr,summary=summary,counts=counts,seal=key)
        else:
            assert role=='RESULT'
            a,b=[load(out/(k+'.json')) for k in ('INDEPENDENT','MAIN')]
            st=compare(a['data'],b['data']);st2=compare(a['summary'],b['summary'])
            for v in (a,b):s.audit(v['data'],v['summary'])
            x,y=[s.mmap(out/(k+'_MEASURED.npy')) for k in ('INDEPENDENT','MAIN')]
            assert x.shape==y.shape==(a['data']['steps'],6)
            err=0.;count=0
            for j in range(0,len(x),40000):
                u=x[j:j+40000];v=y[j:j+40000]
                d=float(abs(u[:,[0,1,4,5]]-v[:,[0,1,4,5]]).max())
                assert d<=1e-9
                err=max(err,d)
                mask=u[:,2:4]>=0
                assert np.array_equal(u[:,2:4][mask],v[:,2:4][mask])
                count+=int(mask.sum())
            cnt=a['counts']
            assert count==2*(cnt['tail']+cnt['probes']) and cnt['from_archive']==545173
            assert cnt['probes']<=610*6 and cnt['tail']<=610*1300-545173
            assert cnt['tail']+cnt['from_archive']==len(x)
            assert bytes_used(O)+bytes_used(out)<224*2**20
            finish(out,role,'OFFLINE_SCORE_ONLY',summary=b['summary'],summary_compare=st2,series_error=err,counts=cnt,
                part_checks=count,audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),compare=st,seal=key)
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1257A','t1257a_score_continuation',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('CHECK_INTERFACE','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=136,prior_bytes=73597734,old_worker_logs=907121,forecast_attempts=0,interfaces=1,
        max_log_ticks=610*1800,independent_tail=610*1300-545173,probes=610*6,main_steps=610*1300,
        new_physics_steps=0,policy_queries=0))