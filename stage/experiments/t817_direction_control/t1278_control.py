"""T1278. Frozen same pose proximity. Scoring after double seal."""
from t1178_control import *
from t1240_response import compare,resource,M
PRE=R/'t1277_front_constraint'
PROTO=D/'T1278_SAME_POSE_NEAR.md'
PRIOR='8eec29612a41cb4e06d6c47be2c79c3f82bbf622407fccc1e5c66853c67d4151'
def freeze():
    assert sha(PROTO)=='f803d72d165e34b0844db1b9c384de8a8df07e90202d648843de3cfdbf5056e8'
    ack=PRE/'RECEIPT.sha256'
    pins={rel(ack):'e5994076280b27e72c80a1b79d5dce8feb8fe3b4cf6e886f8ae49feed8e19dd4'}
    for f in (ack,PRE/'SHA256.txt'):
        assert sha(f)==pins[rel(f)]
        for line in f.read_text().splitlines():assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==4815
    verify(pins)
    reg=load(PRE/'REGISTRATION.json')
    ids=set(map(tuple,reg['retired']))
    for p in PRE.glob('*.json'):
        w=load(p) if p.name not in ('INDEPENDENT.json','MAIN.json','RESULT.json') else None
        if w and 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==2136 and load(PRE/'LOCAL_READBACK.json')['status_after']==PRIOR
    src=reg['source'];assert len(src['tasks'])==672 and len(src['pairs'])==448
    assert all(f+'/ticks.jsonl.gz' in pins for k,f in src['tasks'].values())
    for p in (E/'t1278_near.py',E/'t1278_score.py',E/'t1240_response.py',E/'t1165_compare.py',E/'t1178_control.py'):
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    return pins,ids,src
def work(role):
    out=start(role)
    try:
        src=load(out/'REGISTRATION.json')['source']
        if role=='FIXTURE':
            from t1278_near import fixture
            finish(out,role,'FOUR_EDGE_TESTS',examples=fixture())
        elif role in ('FORECAST','MAIN_FORECAST'):
            assert not (out/'INDEPENDENT_START.json').exists()
            if role=='MAIN_FORECAST':assert load(out/'FORECAST.json')['wall_ns']<load(out/'MAIN_FORECAST_START.json')['wall_ns']
            from t1278_near import pre
            finish(out,role,'SAME_POSE_NEAR_AND_PROGRESS',**pre(src,out,role))
        elif role=='SEAL':
            assert not (out/'INDEPENDENT_START.json').exists()
            files={};values=[]
            import numpy as np
            for tag in ['FORECAST','MAIN_FORECAST']:
                p=out/(tag+'.json');v=load(p)
                assert not v['labels_read'] and len(v['data']['arms'])==610 and v['forecast_steps']==738400
                files[rel(p)]=sha(p);values.append(v['data'])
                files.update(v['inputs']);files.update(v['arrays'])
            verify(files)
            x,y=[np.load(out/(tag+'_DELTA.npy'),mmap_mode='r',allow_pickle=False) for tag in ['FORECAST','MAIN_FORECAST']]
            assert x.shape==y.shape==(738400,9)
            diff=np.abs(x-y).max(0).tolist();assert max(diff)<=1e-9
            finish(out,role,'CONTRAST_FORECAST_SEALED',files=files,stats=compare(*values),series_error=diff,labels_read=False)
        elif role in ('INDEPENDENT','MAIN'):
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            seal0=load(out/'SEAL.json');verify(seal0['files'])
            assert not seal0['labels_read'] and seal0['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            from t1278_score import score
            data,summary=score(out,role)
            finish(out,role,'FROZEN_TEN_TERM_SCORE',data=data,summary=summary,seal=sha(out/'SEAL.json'))
        else:
            assert role=='RESULT'
            a,b=[load(out/(t+'.json')) for t in ('INDEPENDENT','MAIN')]
            assert a['seal']==b['seal']==sha(out/'SEAL.json')
            stat=compare(a['data'],b['data']);ss=compare(a['summary'],b['summary'])
            s=b['summary']
            assert not s['actor_authorized']
            assert [s['tables'][k]['n'] for k in ('pairs','registered','squares')]==[170,404,58]
            finish(out,role,'OFFLINE_NEAR_ONLY',audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),
                   compare=stat,summary_compare=ss,summary=s,seal=a['seal'])
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1278','t1278_same_pose_near',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('FIXTURE','FORECAST','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=256,continuation_steps=677400,references=1,physics_per_route=0,logs_per_route=610,queries=0,synthetic=4,ray_combinations=8,
             pairs=640,squares=64,forecast_steps=738400,workers_max=14))
