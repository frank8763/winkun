"""Score-only continuation. Never invokes original launch or forecasts."""
from t1178_control import *
from t1240_response import compare,resource
import numpy as np, multiprocessing as mp
CPUS=[8,9,10,11,12,13,15]
O=R/'t1257_steer_transfer'
PROTO=D/'T1257B_ARRAY_ACCEPTANCE.md'
PRIOR='b67f257cd7deb1dcedc8624ec99f43a7331e08d24aedb5bf86fc4498e11ada7d'
Z=R/'t1257a_score_continuation'
def freeze():
    assert sha(PROTO)=='54da132d8a7888be660a3840c8689739a0eb429d62788fbada71ccdbb151af01'
    known={'REGISTRATION.json':'cbfd4028b80e2494f32554463a79ca62de72b9b35e3582e4fb4e5ba98811ecf4',
      'INDEPENDENT_EXCEPTION.json':'b9c36b6144471721d2874b51c96b222c570310b03fc5480fccf175943db48a05',
      'FAILURE_1798164420161316985.json':'5fed231a9c7424a826f94f88a3b16d93f600372a54374899f68d3cb6930bbf93',
      'INDEPENDENT_MEASURED.npy':'eda05ff98d08274b2e7811140515b010470fc940b3c62ef007a11b026fe0b7b3'}
    for f,h in known.items():assert sha(Z/f)==h
    reg=load(Z/'REGISTRATION.json');pins=reg['pins'].copy();assert len(pins)==3761
    verify(pins);verify(load(O/'SEAL.json')['files'])
    assert len(list(Z.iterdir()))==23 and bytes_used(Z)==27207695 and bytes_used(O)==73597734
    assert not any((Z/x).exists() for x in ['STOP','MAIN_START.json','INDEPENDENT.json','RESULT.json','CLOSEOUT.json'])
    ids=set(map(tuple,reg['retired']))
    for p in Z.iterdir():
        assert p.is_file()
        pins[rel(p)]=sha(p)
        if p.suffix=='.json':
            v=load(p)
            if 'pid' in v:ids.add((v['pid'],v['ticks']))
    assert len(ids)==1616
    pins[rel(E/'t1257b_score.py')]=sha(E/'t1257b_score.py')
    return pins,ids,reg['source']
def child(pipe,core,out,cold,scoring):
    try:
        os.sched_setaffinity(0,{core});os.environ['CUDA_VISIBLE_DEVICES']=''
        pipe.send(('ready',who()))
        jobs=pipe.recv()
        from t1257b_score import decode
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
        import t1257b_score as s
        h=load(O/'SEAL.json');verify(h['files'])
        key=sha(O/'SEAL.json')
        if role in ('INDEPENDENT','MAIN'):
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            src=load(out/'REGISTRATION.json')['source']
            d,arr,summary,counts=s.score(src,out,role=='INDEPENDENT',parallel)
            finish(out,role,'SCORED_ORIGINAL_IMMUTABLE_FORECASTS',data=d,arrays=arr,summary=summary,counts=counts,seal=key)
        else:
            assert role=='RESULT'
            a,b=[load(out/(k+'.json')) for k in ('INDEPENDENT','MAIN')]
            st=compare(a['data'],b['data']);st2=compare(a['summary'],b['summary'])
            for v in (a,b):s.audit(v['data'],v['summary'])
            x,y=s.mmap(Z/'INDEPENDENT_MEASURED.npy'),s.mmap(out/'MAIN_MEASURED.npy')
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
            assert bytes_used(O)+bytes_used(Z)+bytes_used(out)<224*2**20
            finish(out,role,'OFFLINE_SCORE_ONLY',summary=b['summary'],summary_compare=st2,series_error=err,counts=cnt,
                part_checks=count,audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),compare=st,seal=key)
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1257B','t1257b_array_acceptance',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('INDEPENDENT','MAIN','RESULT')],
        dict(MiB=96,prior_bytes=100805429,forecast_attempts=0,readback=547521,main_max_log=610*1800,
        independent_log=0,independent_projection=0,main_steps=610*1300,new_physics_steps=0,policy_queries=0))
