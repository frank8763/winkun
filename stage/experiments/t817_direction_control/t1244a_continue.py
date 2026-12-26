"""T1244A: score the locked T1244 arrays only. No old runner is imported."""
from t1178_control import *
from t1165_compare import match
from t1244_math import cpu,tensor
from t1244_score import decode,compare_arm,report
import numpy as np, multiprocessing as mp
from multiprocessing.connection import wait
X=R/'t1244_beat_drift'
B=R/'t1243_contact_attribution'
A=R/'t1242_remainder'
P=D/'T1244A_SCORE_CONTINUATION.md'
PRIOR='0f273987fb96c620d92ebbe1b0fa5b35dae54e7dd004bb6ed3c21218e44e663e'
LOCKED='0ca7d69986493ab17903eb86a2a1dd6d6a4f6a3145457bede437d781ba64c021'
CPUS=[8,9,10,11,12,13,15,24,25,26,27,28,29,31]
def confirm():
    assert sha(X/'SEAL.json')==LOCKED
    z=load(X/'SEAL.json');verify(z['files'])
    assert z['max_error']<=1e-9 and z['wall_ns']<load(X/'INDEPENDENT_START.json')['wall_ns']
    assert all(not (X/f).exists() for f in ('INDEPENDENT.json','MAIN_START.json','MAIN.json','RESULT.json','CLOSEOUT.json'))
    for f in ('FORECAST','MAIN_FORECAST'):
        assert all(rel(X/(f+ext)) in z['files'] for ext in ('.json','.npy'))
def freeze():
    assert sha(P)=='54fed74204506d80ee98e7fbb3dd741b4e34bb5e8420055a8d8464c3d7663f09'
    ack=X/'RECEIPT.sha256'
    pins={rel(ack):'0ac5c4b76d65287f6caced2e14ac1af94563bbe4c8556bcce40da1636bb21596'}
    for f in (ack,X/'SHA256.txt'):
        verify(pins)
        for line in f.read_text().splitlines():assert pins.setdefault(line[66:],line[:64])==line[:64]
    verify(pins);confirm()
    assert sha(X/'REGISTRATION.json')=='e28250fe96b71586d97ea01b6dc96247171edcdd01e21af4b4b00007c91c07c6'
    assert load(X/'FAILURE_1798129333747620443.json')['phase']=='INDEPENDENT'
    assert 'Other research line overlaps Stage physical cores' in load(X/'INDEPENDENT_EXCEPTION.json')['trace']
    assert len(load(X/'FIXTURE.json')['errors'])==4 and max(load(X/'FIXTURE.json')['errors'])<=1e-9
    assert bytes_used(X)+90*2**20<224*2**20
    ids=set(map(tuple,load(X/'FAILURE_READBACK.json')['retired_known']))
    for f in ('FAILURE_READBACK.json','LOCAL_READBACK.json'):
        v=load(X/f);ids.add((v['pid'],v['ticks']))
    for p in (E/'t1244_math.py',E/'t1244_score.py',E/'t1165_compare.py',A/'MAIN.json',A/'INDEPENDENT.json',B/'MAIN.json',B/'INDEPENDENT.json'):
        assert rel(p) in pins,p
    src=load(X/'REGISTRATION.json')['source']
    assert len(src['pairs'])==448 and len(src['tasks'])==672
    assert all(f+'/ticks.jsonl.gz' in pins for k,f in src['tasks'].values())
    x,y=[load(X/(f+'.json')) for f in ('FORECAST','MAIN_FORECAST')]
    assert x['order']==y['order'] and len(set(x['order']))==610
    assert not x['labels_read'] and not y['labels_read'] and x['increments']==y['increments']==544335
    return pins,ids,src
def available(out,deadline):
    begin=None
    while True:
        assert not (out/'STOP').exists()
        now=time.monotonic()
        if now>deadline:raise TimeoutError('scoring deadline')
        if not isolation.snapshot()['overlap']:return 0. if begin is None else now-begin
        if begin is None:begin=now
        if now-begin>25:raise TimeoutError('Stage yielding, overlap persists')
        time.sleep(.4)
def process(conn,core,out,cold,deadline):
    try:
        os.sched_setaffinity(0,{core});os.environ['CUDA_VISIBLE_DEVICES']=''
        conn.send(('ready',who()))
        while True:
            jobs=conn.recv()
            if jobs is None:break
            data=[];stalled=0.
            for job in jobs:
                stalled+=available(out,deadline)
                n,q,u,ctrl=decode(job,cold)
                data.append((n,cpu(q,u) if cold else q,u,ctrl))
            conn.send(('done',data,stalled))
    except BaseException:
        try:conn.send(('error',traceback.format_exc()))
        except BaseException:pass
        raise
    finally:conn.close()
def compact(out,name,data):
    p=out/name
    put(p,json.dumps(data,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n')
    return rel(p),sha(p)
def receive(conn,tag,deadline):
    if not conn.poll(max(0.,deadline-time.monotonic())):raise TimeoutError(tag)
    msg=conn.recv()
    if msg[0]=='error':raise RuntimeError(msg[1])
    assert msg[0]==tag
    return msg
def assess(out,role,src):
    cold=role=='INDEPENDENT'
    deadline=time.monotonic()+128
    confirm()
    if not cold:
        x=load(out/'INDEPENDENT.json')
        assert x['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
        verify(x['shards'])
    f='FORECAST' if cold else 'MAIN_FORECAST'
    meta=load(X/(f+'.json'));p=meta['arms']
    predicted=np.load(X/(f+'.npy'),allow_pickle=False,mmap_mode='r')
    assert predicted.shape==(610,1301,10)
    prior=load(B/(role+'.json'))['rows']
    orig=load(A/(role+'.json'))['data']
    jobs=[];length={};cuts={}
    for n in meta['order']:
        ref=prior[n];act=p[n]['actions']
        L=min(p[n]['limit'],ref['native'][1]-int(ref['native'][0]!='none'))
        assert L==ref['L']-int(ref['native'][0]!='none' or ref['pred_event']!='none')
        length[n]=L;cuts[n]={0,min(L,100),L}
        jobs.append((n,*src['tasks'][n],L,act[0]))
    for a,b in src['pairs'].values():
        if a in length and b in length:
            j=min(length[a],length[b])
            for n in (a,b):cuts[n].update((min(j,100),j))
    ctx=mp.get_context('spawn')
    links=[];children=[];ident=[];shards={};arms={};err={};paused=[]
    try:
        for core in CPUS:
            parent,child=ctx.Pipe()
            pr=ctx.Process(target=process,args=(child,core,out,cold,deadline))
            pr.start();child.close();children.append(pr);links.append(parent)
        for core,pr,link in zip(CPUS,children,links):
            me=receive(link,'ready',deadline)[1]
            assert me['pid']==pr.pid and me['cpu']==[core] and me['ticks']==ticks(pr.pid)
            ident.append(me)
            name,h=compact(out,f'{role}_WORKER_{core:02}.json',me);shards[name]=h
        verify(shards)
        for i in range(0,len(jobs),56):
            block=jobs[i:i+56];pending=[];items=[]
            paused.append(available(out,deadline))
            for j,link in enumerate(links):
                shard=block[j::len(links)]
                if shard:link.send(shard);pending.append(link)
            while pending:
                for link in wait(pending,timeout=.3):
                    _,v,delay=receive(link,'done',deadline)
                    pending.remove(link);items.extend(v);paused.append(delay)
                if time.monotonic()>deadline:raise TimeoutError('worker deadline')
            assert sorted(x[0] for x in items)==sorted(x[0] for x in block)
            items.sort(key=lambda v:p[v[0]]['index'])
            paused.append(available(out,deadline))
            if not cold:health()
            vals=[v for _,v,_,_ in items] if cold else tensor([(q,u) for _,q,u,_ in items],'cuda')
            group={}
            for j,(n,_,u,ctrl) in enumerate(items):
                z=p[n]
                rec,err3=compare_arm(n,predicted[z['index'],:len(u)+1],z['actions'],vals[j],u,ctrl,prior[n],cold)
                assert n not in arms
                arms[n]=rec
                err[n]={t:err3[t] for t in cuts[n]}
                group[n]=dict(score=rec,cutpoints={str(t):v.tolist() for t,v in err[n].items()})
            name,h=compact(out,f'{role}_PART_{i//56:02}.json',dict(registration=os.environ['STAGE_REG_HASH'],seal=LOCKED,block=group))
            shards[name]=h
            assert bytes_used(out)<86*2**20
        for link in links:link.send(None)
        for pr in children:
            pr.join(timeout=4.)
            assert pr.exitcode==0
    finally:
        for link in links:link.close()
        for pr in children:
            if pr.is_alive():pr.terminate()
        for pr in children:pr.join(timeout=2.)
    retire([(me['pid'],me['ticks']) for me in ident])
    assert len(arms)==610
    verify(shards)
    pairs={}
    for key,(a,b) in src['pairs'].items():
        old=orig['pairs'][key];valid=a in arms and b in arms
        assert valid==old['valid']
        rec=pairs[key]=dict(valid=valid,kind=old['kind'],s=old['s'],support=old['supported'],correct=old.get('correct'),tie=old.get('tie'))
        if not valid:continue
        N=min(length[a],length[b]);h=min(N,100)
        if cold:
            x=err[b][N]-err[a][N];first=err[b][h]-err[a][h];tail=x-first
        else:
            first=np.subtract(err[b][h],err[a][h]);tail=(err[b][N]-err[b][h])-(err[a][N]-err[a][h])
            x=first+tail
        rec.update(L=N,head=first.tolist(),tail=tail.tolist(),total=x.tolist())
    return dict(arms=arms,pairs=pairs,workers=ident,shards=shards,seal=LOCKED,source_sha=sha(X/(f+'.json')),
          waits=sum(v>0 for v in paused),max_wait=max(paused),main_scoring_read=False if cold else None)
def check(a,b):
    stat=dict(exact=0,numeric=0,max_error=0.)
    match(a,b,stat);return stat
def work(role):
    out=start(role)
    try:
        src=load(out/'REGISTRATION.json')['source']
        if role in ('INDEPENDENT','MAIN'):
            finish(out,role,'SCORE_CONTINUATION_ONLY',**assess(out,role,src))
        else:
            assert role=='RESULT'
            a,b=[load(out/(r+'.json')) for r in ('INDEPENDENT','MAIN')]
            assert a['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            for v in (a,b):
                assert len(v['shards'])==25 and v['seal']==LOCKED
                verify(v['shards'])
                retire([(w['pid'],w['ticks']) for w in v['workers']])
            compare={k:check(a[k],b[k]) for k in ('arms','pairs')}
            sm=report(a,b)
            assert len(a['arms'])==610 and len(b['pairs'])==448
            assert sm['common_steps']<=610*1300
            finish(out,role,'POST_SEAL_DIAGNOSTIC_ONLY',summary=sm,compare=compare,seal=LOCKED,
                   audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'))
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1244A','t1244a_score_continuation',P,PRIOR,freeze,[[r,Path(__file__).name] for r in
       ('INDEPENDENT','MAIN','RESULT')],dict(MiB=90,source_arms=672,valid=610,pairs=448,max_rows=610*1800,
         max_increments=610*1300,old_label_exposure_possible=True,old_original_bytes=133151258,repredictions=0))
