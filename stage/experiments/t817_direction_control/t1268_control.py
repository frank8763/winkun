"""T1268. Continuous progress and relative motion. Scoring after double seal."""
from t1178_control import *
from t1240_response import compare,resource,M
PRE=R/'t1267_coherent_reward'
PROTO=D/'T1268_RELATIVE_PROGRESS.md'
PRIOR='5ca2688d357b9b1842b25445b3d9632bc6d2603e01bf7e8afb136d6ee1be2b05'
def freeze():
    assert sha(PROTO)=='356b778909c3ac39367ca119251d9e217946f809525bffc8a59928d96e275e32'
    ack=PRE/'RECEIPT.sha256'
    pins={rel(ack):'81811c72584a98ece9bfa43ef7760f49f6d8b4bc30e941b530b1e80e596fd577'}
    for f in (ack,PRE/'SHA256.txt'):
        assert sha(f)==pins[rel(f)]
        for line in f.read_text().splitlines():assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==4406
    verify(pins)
    reg=load(PRE/'REGISTRATION.json')
    ids=set(map(tuple,reg['retired']))
    for p in PRE.glob('*.json'):
        w=load(p) if p.name not in ('INDEPENDENT.json','MAIN.json','RESULT.json') else None
        if w and 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==1981 and load(PRE/'LOCAL_READBACK.json')['status_after']==PRIOR
    src=reg['source'];assert len(src['tasks'])==672 and len(src['pairs'])==448
    assert all(f+'/ticks.jsonl.gz' in pins for k,f in src['tasks'].values())
    for p in (E/'t1268_track.py',E/'t1268_relative.py',E/'t1240_response.py',E/'t1165_compare.py',E/'t1178_control.py'):
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    return pins,ids,src
def work(role):
    out=start(role)
    try:
        src=load(out/'REGISTRATION.json')['source']
        if role=='FIXTURE':
            from t1268_track import fixture
            finish(out,role,'THREE_EDGE_TESTS',examples=fixture())
        elif role in ('FORECAST','MAIN_FORECAST'):
            assert not (out/'INDEPENDENT_START.json').exists()
            if role=='MAIN_FORECAST':assert load(out/'FORECAST.json')['wall_ns']<load(out/'MAIN_FORECAST_START.json')['wall_ns']
            from t1268_track import pre
            finish(out,role,'CONTINUOUS_PROGRESS_K',**pre(src,out,role))
        elif role=='SEAL':
            assert not (out/'INDEPENDENT_START.json').exists()
            files={};values=[]
            import numpy as np
            for tag in ['FORECAST','MAIN_FORECAST']:
                p=out/(tag+'.json');v=load(p)
                assert not v['labels_read'] and len(v['data']['arms'])==610 and v['forecast_steps']==738400
                files[rel(p)]=sha(p);values.append(v['data'])
                files.update(v['inputs'])
            verify(files)
            finish(out,role,'CONTINUOUS_ENDPOINTS_SEALED',files=files,stats=compare(*values),labels_read=False)
        elif role in ('INDEPENDENT','MAIN'):
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            seal0=load(out/'SEAL.json');verify(seal0['files'])
            assert not seal0['labels_read'] and seal0['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            from t1268_relative import score
            data,summary=score(out,role)
            finish(out,role,'POSTSEAL_RELATIVE_MOTION',data=data,summary=summary,seal=sha(out/'SEAL.json'))
        else:
            assert role=='RESULT'
            a,b=[load(out/(t+'.json')) for t in ('INDEPENDENT','MAIN')]
            assert a['seal']==b['seal']==sha(out/'SEAL.json')
            stat=compare(a['data'],b['data']);ss=compare(a['summary'],b['summary'])
            s=b['summary']
            assert not s['actor_authorized']
            assert [s['tables'][k]['n'] for k in ('pairs','registered','squares')]==[170,404,58]
            finish(out,role,'OFFLINE_MOTION_DIAGNOSTIC',audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),
                   compare=stat,summary_compare=ss,summary=s,seal=a['seal'])
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1268','t1268_relative_progress',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('FIXTURE','FORECAST','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=192,physics_per_route=0,logs_per_route=0,queries=0,synthetic=3,ray_combinations=0,
             pairs=640,squares=64,forecast_steps=738400,endpoint_cap=7930,workers_max=14))
