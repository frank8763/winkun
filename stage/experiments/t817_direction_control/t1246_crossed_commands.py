"""T1246. Two missing off-diagonal state-command combinations, no policy call."""
from t1178_control import *
from t1240_response import extract,resource,compare,digest,M,summary
import numpy as np, math, multiprocessing as mp
X=R/'t1245_history_slip'
A=R/'t1242_remainder'
G=R/'t1243_contact_attribution'
P=D/'T1246_CROSSED_COMMANDS.md'
PRIOR='c52eb8c868790d38c6402719a35feb9c2ce2b34a1b8e590c2252bb5db4c99892'
CPUS=[8,9,10,11,12,13,15]
def freeze():
    assert sha(P)=='7c0764d9d0b862357b272f0d7ad0a6108aaadfa2a53247f92d75ae6b7b24874d'
    ack=X/'RECEIPT.sha256'
    pins={rel(ack):'18e880d83b0dc9ff27335f7ec722a066ebfbf0c214403cd123ea80ca180e9668'}
    for f in (ack,X/'SHA256.txt'):
        verify(pins)
        for s in f.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    verify(pins)
    reg=load(X/'REGISTRATION.json');ids=set(map(tuple,reg['retired']))
    for p in (X/'REGISTRATION.json',X/'CLOSEOUT.json',X/'LOCAL_READBACK.json',*X.glob('*_IDENTITY.json'),*X.glob('*_WORKER_*.json')):
        w=load(p);ids.add((w['pid'],w['ticks']))
    for n in ('t1246_cross.py','t1246_partition.py'):
        pins[rel(E/n)]=sha(E/n)
    assert rel(E/'t1240_response.py') in pins
    src=reg['source'];assert len(src['pairs'])==448 and len(src['tasks'])==672
    assert all(f+'/decisions.jsonl' in pins for k,f in src['tasks'].values())
    assert all(f+'/ticks.jsonl.gz' in pins for k,f in src['tasks'].values())
    assert rel(E/'t1242_score.py') in pins
    for parent in (A,G,X):
        verify(load(parent/'SEAL.json')['files'])
    for f in ['t1243_geometry','t1184_cold','t1184_main','t1179_cold','t1179_main']:
        assert rel(E/(f+'.py')) in pins
    assert time.time()<1798156800
    return pins,ids,src
def child(pipe,core,out,cold,scoring):
    try:
        os.sched_setaffinity(0,{core});os.environ['CUDA_VISIBLE_DEVICES']=''
        pipe.send(('ready',who()))
        jobs=pipe.recv()
        if scoring:
            from t1246_partition import profiles
            result=profiles(jobs,True,out)
        else:
            from t1246_cross import worker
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
            from t1246_partition import fixture
            l=fixture(True);r=fixture(False)
            finish(out,role,'SYNTHETIC_FACTORS',stats=compare(l,r),values=l)
        elif role in ('FORECAST','MAIN_FORECAST'):
            from t1246_cross import forecast
            assert not (out/'INDEPENDENT_START.json').exists()
            answer=forecast(src,out,role,parallel)
            finish(out,role,'CROSSED_OFFLINE_ONLY',**answer)
        elif role=='SEAL':
            f,g=[out/(r+'.json') for r in ('FORECAST','MAIN_FORECAST')]
            a,b=load(f),load(g)
            assert a['wall_ns']<load(out/'MAIN_FORECAST_START.json')['wall_ns']
            assert not (a['labels_read'] or b['labels_read'])
            for k in ('model_steps','reused_pairs','missing','projections'):assert a[k]==b[k]
            st=compare(a['records'],b['records'])
            files={rel(f):sha(f),rel(g):sha(g),**a['arrays'],**b['arrays']};verify(files)
            checks={}
            for name in ('CROSS','GAP'):
                x,y=[np.load(out/(t+'_'+name+'.npy'),mmap_mode='r',allow_pickle=False)
                     for t in ('FORECAST','MAIN_FORECAST')]
                assert x.shape==y.shape and x.shape[0]==610
                err=max(float(np.max(np.abs(x[j:j+25]-y[j:j+25]))) for j in range(0,610,25))
                assert err<=1e-9
                checks[name]=err
            finish(out,role,'CROSS_LOCKED_BEFORE_SCORING',files=files,compare=st,errors=checks,
                   steps_both=2*a['model_steps'],projections_both=2*a['projections'],skipped_each=a['reused_pairs'])
        elif role in ('INDEPENDENT','MAIN'):
            h=load(out/'SEAL.json');verify(h['files'])
            assert h['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            from t1246_partition import score
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            data=score(src,out,role=='INDEPENDENT',parallel)
            finish(out,role,'TRAIN_CONTRAST',data=data,seal=sha(out/'SEAL.json'))
        else:
            from t1246_partition import collect,audit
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
    else:launch('T1246','t1246_crossed_commands',P,PRIOR,freeze,[[r,Path(__file__).name] for r in
       ('FIXTURE','FORECAST','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],dict(MiB=600,inputs=672,pairs=448,
       internal_step_cap_both=4392000,offline_query_cap=0,extra_projection_cap_both=2*610*(1300*6+6*32*2),synthetic_points=2))
