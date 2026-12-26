"""T1266. Fork endpoints reconstructed only after the forecast seal."""
from t1178_control import *
from t1240_response import compare,resource,M
PRE=R/'t1265a_sealed_score'
PROTO=D/'T1266_FORK_ENDPOINTS.md'
PRIOR='682dd01cc5a76bc247eedc7c70a5b5b0ffceeb696026c1515f9b418f779ce1cb'
def freeze():
    assert sha(PROTO)=='7dd4b28a5fb16b16684da4b87ccf49f418d3c1cbf9ed85f28f39f4fe04b4f9b5'
    ack=PRE/'RECEIPT.sha256'
    pins={rel(ack):'a53edd90a60cab2fa26bdfc2054c098dab6d0d6114326c9000cece74688731ca'}
    for f in (ack,PRE/'SHA256.txt'):
        assert sha(f)==pins[rel(f)]
        for line in f.read_text().splitlines():assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==4343
    verify(pins)
    reg=load(PRE/'REGISTRATION.json')
    ids=set(map(tuple,reg['retired']))
    for p in PRE.glob('*.json'):
        w=load(p) if p.name not in ('INDEPENDENT.json','MAIN.json','RESULT.json') else None
        if w and 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==1964 and load(PRE/'LOCAL_READBACK.json')['status_after']==PRIOR
    src=reg['source'];assert len(src['tasks'])==672 and len(src['pairs'])==448
    assert all(f+'/ticks.jsonl.gz' in pins for k,f in src['tasks'].values())
    for p in (E/'t1266_predict.py',E/'t1266_receipts.py',E/'t1240_response.py',E/'t1165_compare.py',E/'t1178_control.py'):
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    return pins,ids,src
def work(role):
    out=start(role)
    try:
        src=load(out/'REGISTRATION.json')['source']
        if role in ('FORECAST','MAIN_FORECAST'):
            assert not (out/'INDEPENDENT_START.json').exists()
            if role=='MAIN_FORECAST':assert load(out/'FORECAST.json')['wall_ns']<load(out/'MAIN_FORECAST_START.json')['wall_ns']
            from t1266_predict import pre
            finish(out,role,'FROZEN_BOUNDARIES',labels_read=False,data=pre(src,role))
        elif role=='SEAL':
            assert not (out/'INDEPENDENT_START.json').exists()
            files={};values=[]
            from t1266_predict import DR,IR,F,H
            for tag in ['FORECAST','MAIN_FORECAST']:
                for base in [DR,IR,F,H]:
                    p=base/(tag+'.json');files[rel(p)]=sha(p);files.update(load(p)['arrays'])
                p=out/(tag+'.json');v=load(p)
                assert not v['labels_read'] and len(v['data']['arms'])==610
                files[rel(p)]=sha(p);values.append(v['data'])
            verify(files)
            finish(out,role,'ENDPOINT_SEAL',files=files,stats=compare(*values),labels_read=False)
        elif role in ('INDEPENDENT','MAIN'):
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            seal0=load(out/'SEAL.json');verify(seal0['files'])
            assert not seal0['labels_read'] and seal0['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            from t1266_receipts import score
            data,summary=score(out,role)
            finish(out,role,'COMMON_ENDPOINTS_ONLY',data=data,summary=summary,seal=sha(out/'SEAL.json'))
        else:
            assert role=='RESULT'
            a,b=[load(out/(t+'.json')) for t in ('INDEPENDENT','MAIN')]
            assert a['seal']==b['seal']==sha(out/'SEAL.json')
            stat=compare(a['data'],b['data']);ss=compare(a['summary'],b['summary'])
            s=b['summary']
            assert s['arms']==610 and s['endpoints']<=610*13 and not s['actor_authorized']
            assert [s['stats'][k]['complete'] for k in ('pairs','registered','squares')]==[170,404,58]
            finish(out,role,'ENDPOINT_DIAGNOSTIC_ONLY',audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),
                   compare=stat,summary_compare=ss,summary=s,seal=a['seal'])
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1266','t1266_fork_endpoints',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('FORECAST','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=192,physics_per_route=0,logs_per_route=0,queries=0,max_knots=8540,ray_combinations=0,
             pairs=640,squares=64,forecast_steps=738400,crosscheck_bound=1220,workers_max=14))
