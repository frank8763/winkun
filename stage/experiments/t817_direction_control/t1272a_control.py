"""T1272. Crossed readout attribution. Scoring after double seal."""
from t1178_control import *
from t1240_response import compare,resource,M
O=R/'t1272_state_readout'
PROTO=D/'T1272A_INPUT_CONTINUATION.md'
PRIOR='4882aa0ca2df6d9d30a211c4e341526a21f635b457c1505a656b8043ec80ea2f'
def freeze():
    assert sha(PROTO)=='f380cc25abe34e1ec9aa871d8419b217d03c157cad8e948acbc2b6c9c12eb3c2'
    assert sha(O/'REGISTRATION.json')=='4db421a37ad66feb8e66441552d2d9f37a0541ba7a7dd27711e3785081b3dacc'
    assert sha(O/'FORECAST_EXCEPTION.json')=='855d113863a4565d6f17efcd126aa1d486ec6a2662f836169368ea51273ef050'
    assert sha(O/'FAILURE_1798249291113198143.json')=='d3926dc3b16a937c32025c440dfd7ba550d9c61d7d815b7e7dba4c4285a55096'
    assert sha(O/'FIXTURE.json')=='4c591df80a78bbfdd3fcc0dac8300ef58b57479f860fedc357b1f887f24c3e8f'
    assert len(list(O.iterdir()))==8 and bytes_used(O)==1068507
    r=load(O/'REGISTRATION.json');pins=r['pins'].copy();ids=set(map(tuple,r['retired']))
    assert len(pins)==4586 and sha(S)==r['prior_status']
    assert not any((O/n).exists() for n in ['FORECAST.json','MAIN_FORECAST_START.json','SEAL.json','INDEPENDENT_START.json','STOP'])
    for p in O.iterdir():
        pins[rel(p)]=sha(p)
        w=load(p)
        if 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==2062
    changed=(E/'t1272_cross.py').read_text().replace('d,i,e,f,k,v,w=meta','d,inertia,e,f,k,v,w=meta').replace("i['records']","inertia['records']")
    dest=E/'t1272a_cross.py'
    assert dest.read_text()==changed
    pins[rel(dest)]=sha(dest)
    return pins,ids,r['source']
def work(role):
    out=start(role)
    try:
        src=load(out/'REGISTRATION.json')['source']
        if role in ('FORECAST','MAIN_FORECAST'):
            assert not (out/'INDEPENDENT_START.json').exists()
            if role=='MAIN_FORECAST':assert load(out/'FORECAST.json')['wall_ns']<load(out/'MAIN_FORECAST_START.json')['wall_ns']
            from t1272a_cross import pre
            finish(out,role,'TWO_MISSING_CELLS',**pre(src,out,role))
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
            assert x.shape==y.shape==(738400,6)
            diff=np.abs(x-y).max(0).tolist();assert max(diff)<=1e-9
            finish(out,role,'CROSSED_PREDICTIONS_SEALED',files=files,stats=compare(*values),series_error=diff,labels_read=False)
        elif role in ('INDEPENDENT','MAIN'):
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            seal0=load(out/'SEAL.json');verify(seal0['files'])
            assert not seal0['labels_read'] and seal0['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            from t1272_score import score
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
            finish(out,role,'OFFLINE_ATTRIBUTION_ONLY',audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),
                   compare=stat,summary_compare=ss,summary=s,seal=a['seal'])
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1272A','t1272a_state_readout',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('FORECAST','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=190,missing_cells=2,physics_per_route=0,logs_per_route=0,queries=0,synthetic=0,original_fixture_reused=True,ray_combinations=0,
             pairs=640,squares=64,forecast_steps=738400,workers_max=14))
