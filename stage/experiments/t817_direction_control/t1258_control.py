"""Single post-seal geometric audit. No model update or dynamics integration."""
from t1178_control import *
from t1240_response import compare,resource,M
import numpy as np, multiprocessing as mp
CPUS=[8,9,10,11,12,13,15]
D57=R/'t1257b_array_acceptance'
O=R/'t1257_steer_transfer'
J=R/'t1254_yaw_joint'
V=R/'t1256_lateral_prefix'
PROTO=D/'T1258_STEER_BOUND.md'
PRIOR='42bbb8ecef2f050341f3b29a0c406a4903fe04392d6d093eef6c037254c177fd'
def freeze():
    assert sha(PROTO)=='49c9911fc1cfbe5d855a05fb493cefaae339279b28a8d296430673875d9c85b2'
    ack=D57/'RECEIPT.sha256'
    pins={rel(ack):'3047a06b617d1eed85f4eeef7ddacc2991fe1c6d98d4cddc8fddf4836fe1b65f'}
    for f in (ack,D57/'SHA256.txt'):
        assert sha(f)==pins[rel(f)]
        for line in f.read_text().splitlines():assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==3811
    verify(pins)
    reg=load(D57/'REGISTRATION.json')
    ids=set(map(tuple,reg['retired']))
    for p in D57.glob('*.json'):
        w=load(p) if p.name not in ('INDEPENDENT.json','MAIN.json','RESULT.json') else None
        if w and 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==1628 and load(D57/'LOCAL_READBACK.json')['status_after']==PRIOR
    src=reg['source'];assert len(src['tasks'])==672 and len(src['pairs'])==448
    assert all(f+'/ticks.jsonl.gz' in pins for k,f in src['tasks'].values())
    for p in (M,E/'t1258_bound.py',E/'t1258_score.py',E/'t1254_shape.py',E/'t1253_shape.py',E/'t1243_score.py',
              E/'t1179_cold.py',E/'t1179_main.py',E/'t1255_score.py',E/'t1243_geometry.py',E/'t1246_cross.py'):
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    return pins,ids,src
def child(pipe,core,out,cold,scoring):
    try:
        os.sched_setaffinity(0,{core});os.environ['CUDA_VISIBLE_DEVICES']=''
        pipe.send(('ready',who()))
        jobs=pipe.recv()
        from t1258_bound import decode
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


def preseal(src):
    from t1243_geometry import hit,first
    from t1253_shape import mmap
    files={};views=[]
    for parent in (O,V,J,R/'t1253_drift_onset',R/'t1252_scan_clock'):
        p=parent/'SEAL.json';files[rel(p)]=sha(p)
        files.update(load(p)['files'])
    verify(files)
    for tag in ('FORECAST','MAIN_FORECAST'):
        cold=tag=='FORECAST'
        a,b=[load(z/(tag+'.json')) for z in (J,O)]
        assert not a['labels_read'] and not b['labels_read']
        x=mmap(J/(tag+'_FIVE.npy'));y=mmap(O/(tag+'_TRACE.npy'))
        assert x.shape==(547807,2,5) and y.shape==(738400,6)
        hx=hy=0;valid=0;seen={}
        for n,(k,_) in sorted(src['tasks'].items()):
            v,h=a['index'][n],b['index'][n]
            assert v['valid']==h['valid'] and k==v['k']==h['k'] and v['ids']==h['ids']
            if not v['valid']:continue
            assert hx==v['start'] and hy==h['start'] and valid==v['i']==h['i'] and v['index']==h['index']
            T=v['T'];U=h['length'];assert T==h['case']['stop'] and 0<T<=U==(18-k)*100
            p=x[hx:hx+T].min(2);g=y[hy:hy+T,:2]
            assert hit(p,cold)==v['event']==hit(g,cold)
            assert first(p<50.,cold)==v['first50']==first(g<50.,cold)==h['case']['first50']
            seen[n]=[valid,k,T,U,hx,hy];valid+=1;hx+=T;hy+=U
        assert valid==610 and hx==547807 and hy==738400
        views.append(seen)
    assert views[0]==views[1]
    return dict(index=views[0],files=files,labels_read=False,missing=sorted(set(src['tasks'])-set(views[0])))
def work(role):
    out=start(role)
    try:
        src=load(out/'REGISTRATION.json')['source']
        if role=='FIXTURE':
            from t1258_bound import fixture
            a,b=fixture(True),fixture(False)
            finish(out,role,'THREE_CASES_CHECKED',test=a,compare=compare(a,b))
        elif role=='SEAL':
            assert not (out/'INDEPENDENT_START.json').exists()
            finish(out,role,'FROZEN_P_H_ONLY',**preseal(src))
        elif role in ('INDEPENDENT','MAIN'):
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            h=load(out/'SEAL.json');verify(h['files'])
            assert not h['labels_read'] and h['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            from t1258_score import score
            data,summary,arrays=score(src,out,role,parallel,h)
            finish(out,role,'ATTRIBUTION_ONLY',data=data,summary=summary,arrays=arrays,seal=sha(out/'SEAL.json'))
        else:
            assert role=='RESULT'
            names=('INDEPENDENT','MAIN')
            a,b=[load(out/(t+'.json')) for t in names]
            assert a['seal']==b['seal']==sha(out/'SEAL.json')
            cmp=compare(a['data'],b['data']);st=compare(a['summary'],b['summary'])
            x,y=[np.load(out/(t+'_SC.npy'),allow_pickle=False,mmap_mode='r') for t in names]
            assert x.shape==y.shape==(545173,2,2)
            error=max(float(np.max(abs(x[i:i+30000]-y[i:i+30000]))) for i in range(0,len(x),30000))
            assert error<=1e-9 and np.array_equal(x<=0,y<=0) and np.array_equal(x<50,y<50)
            finish(out,role,'OFFLINE_ATTRIBUTION_ONLY',audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),
                   compare=cmp,summary_compare=st,series_error=error,summary=b['summary'],seal=a['seal'])
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1258','t1258_steer_bound',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('FIXTURE','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=192,logs_per_route=610*1800,forecast_p_steps=547807,common=545173,substitutions_per_route=2*545173,
             midpoint_cap=610*4*32,synthetic=3,new_forecast=0,new_physics_steps=0,policy_queries=0,worker_seconds=125))
