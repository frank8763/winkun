"""Read-only archive boundaries. No label-bearing document is opened until CHECK."""
from t1178_control import *
from t1196_sources import inputs, SIDES, ORIG
from t1195_sources import pure
import math,cmath,itertools,gzip
import numpy as np
PREV=R/'t1196_remainder_event'
PART=[23,29,31,25,27]
FACT=['longitudinal','lateral','yaw','tilt','steer','spin','person_position','person_velocity']
def source(out,tag):
    ns,blocks,m,obs,q,e,ref=inputs(out,tag)
    prev=load(PREV/(tag+'.json'));gate=load(PREV/'CHECK.json')
    assert not prev['labels_read'] and not gate['labels_read']
    assert sha(PREV/(tag+'.json'))==gate['snapshot'][tag+'.json']
    assert blocks==gate['blocks']
    f=prev['predictions']
    gap=np.load(ORIG/(tag+'.npy'),allow_pickle=False)
    assert gap.shape==(572,400,2) and np.isfinite(gap).all()
    for i,n in enumerate(ns):
        r=m[n];w=f['arms'][n]
        assert all(w[k]==v for k,v in r.items())
        assert r['last']==gap[i,-1].tolist() and r['minimum']==gap[i].min(0).tolist()
        r.update(people=obs[n]['people'],Q=w['scores'][3])
    return ns,blocks,m,q[:,:400].copy(),e[:,:399],f
def array(out,tag,x):
    assert np.isfinite(x).all() and x.dtype==np.float64
    dest=out/(tag+'.npy')
    with dest.open('xb') as fp:np.save(fp,x,allow_pickle=False);fp.flush();os.fsync(fp.fileno())
    assert np.array_equal(x,np.load(dest,allow_pickle=False))
    return {rel(dest):sha(dest)}
def save(out,tag,ns,meta,q,pairs,ref,dev):
    assert q.shape==(572,400,13) and len(pairs)==858
    assert all(abs(v-ref['pairs'][k][9])<=1e-9 for k,v in pairs.items())
    finish(out,tag,'K5_ENDPOINT_INPUTS_SEALED',arrays=array(out,tag,q),labels_read=False,read_other=False,
        device=dev,frames=3432,arms=meta,pairs=pairs,order=ns)
def evidence(out,role):
    gate=load(out/'CHECK.json');tag='COLD5' if role=='INDEPENDENT' else 'MAIN5'
    assert gate['status']=='ENDPOINT_PREDICTIONS_LOCKED' and not gate['labels_read']
    verify(gate['snapshot'])
    if role=='INDEPENDENT':assert not (out/'MAIN_START.json').exists()
    else:assert role=='MAIN' and (out/'INDEPENDENT.json').exists()
    f=load(out/(tag+'.json'))
    assert not f['labels_read'] and f['wall_ns']<gate['wall_ns']<load(out/(role+'_START.json'))['wall_ns']
    pred=np.load(out/(tag+'.npy'),allow_pickle=False)
    d=np.load(ORIG/(tag+'.npy'),allow_pickle=False)
    model=load(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
    paths={p.parent.name:p for p in (C/'physical').glob('slot*/*/ticks.jsonl.gz')}
    assert sorted(paths)==f['order']
    # All actual states, timing, events and cards below are for post-seal audit only.
    cards=load(C/'REGISTRATION.json')['cards']
    ref=load(PREV/(role+'.json'))['findings']
    return f,pred,d,model,paths,cards,ref
def done(out,role,rows,gaps,ranking,count):
    assert gaps.shape==(572,2,256) and len(rows)==572 and count==482808
    assert all(v['total']==1895 for v in ranking.values())
    finish(out,role,'ENDPOINT_CONTRIBUTIONS_VERIFIED',gate=sha(out/'CHECK.json'),
        read_main=False,arrays=array(out,role,gaps),ticks_read=count,
        findings=dict(arms=rows,rank=ranking))
