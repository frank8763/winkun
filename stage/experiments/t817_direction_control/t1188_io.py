"""Common file boundaries only. No score or residual calculation here."""
from t1178_control import *
import numpy as np
SOURCE=R/'t1184_wheel_constraint'
OLD=R/'t1187_segment_geometry'
def produce(route,calculation):
    role=os.environ['STAGE_ROLE'];k=int(role[-1])
    assert k in (5,6) and role==route+str(k)
    out=start(role)
    assert not (out/'INDEPENDENT_START.json').exists()
    if route=='COLD':assert not (out/f'MAIN{k}_START.json').exists()
    if k==6:assert all((out/(x+'5.json')).is_file() for x in ('COLD','MAIN'))
    src=load(SOURCE/(role+'.json'));verify(src['arrays'])
    ds=src['findings'];ns=sorted(ds)
    # No predicted controls or state beyond the first known-action interval are passed.
    q=np.load(SOURCE/(role+'.npy'),mmap_mode='r',allow_pickle=False)[:,:101,:].copy()
    assert q.shape==(572,101,13) and len(ns)==len(q) and np.isfinite(q).all()
    observed={};speed=[];delta=[]
    for j,n in enumerate(ns):
        a=ds[n];assert len(a['corrections'])==6 and len(a['actions'])==9-k
        assert np.array_equal(q[j,0],a['wheel']['q'])
        assert int(hashlib.sha256(('T1091-R1-layout-split-v1|'+n.split('-V')[0]).encode()).hexdigest(),16)%100<60
        assert max(a['corrections'][-1][2])<=1e-9
        observed[n]=[a['input'],a['actions'][0],a['corrections'][-1][1]]
        speed.append(a['wheel']['v'][:2]);delta.append(a['corrections'][-1][0][:5])
    del ds,src
    result=calculation(q,np.asarray(speed),np.asarray(delta))
    assert result.shape==(572,100,6) and result.dtype==np.float64 and np.isfinite(result).all()
    p=out/(role+'.npy')
    with p.open('xb') as f:
        np.save(f,result,allow_pickle=False)
        f.flush();os.fsync(f.fileno())
    assert np.array_equal(np.load(p,allow_pickle=False),result)
    finish(out,role,'ONE_BEAT_SEALED',arrays={rel(p):sha(p)},findings=observed,steps=57200,
           source_hash=sha(SOURCE/(role+'.json')),labels_read=False,read_other=False,physics=0,policy_queries=0)
def inputs(out,route):
    assert all((out/(x+s)).is_file() for x in ('COLD5','MAIN5','COLD6','MAIN6') for s in ('.json','.npy'))
    data=[];meta=[]
    for k in (5,6):
        tag=route+str(k)
        x=load(out/(tag+'.json'))
        assert x['status']=='ONE_BEAT_SEALED' and not x['labels_read']
        verify(x['arrays'])
        data.append(np.load(out/(tag+'.npy'),allow_pickle=False))
        meta.append(x['findings'])
    assert sorted(meta[0])==sorted(meta[1]) and len(meta[0])==572
    return data,meta
