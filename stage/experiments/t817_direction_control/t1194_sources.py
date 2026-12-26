"""Immutable I/O and pre-label checks. Neither scorer shares numerical code."""
from t1178_control import *
import numpy as np
OLD=R/'t1184_wheel_constraint'
ALT=R/'t1192s_missing_terms'
PARENT=R/'t1193_steering_interaction'
def inputs(out,tag):
    assert not (out/'CHECK_START.json').exists()
    if tag=='COLD5':assert not (out/'MAIN5_START.json').exists()
    else:assert tag=='MAIN5' and (out/'COLD5.json').exists()
    split=load(out/'REGISTRATION.json')['source']['fold']
    raw=load(OLD/(tag+'.json'));corr=load(ALT/(tag+'.json'))
    assert not corr['labels_read']
    verify(raw['arrays']);verify(corr['arrays'])
    names=sorted(split);info=corr['data'];meta=raw['findings']
    assert names==sorted(info)==sorted(meta) and len(names)==572
    hist={};fam={};rec={}
    for n in names:
        p=info[n];a=meta[n];j=split[n]
        assert p['input']==a['input'] and p['goal']==a['goal'] and 100<p['stop']<=400
        assert p['fold']==j==hist.setdefault(p['input'][0],j)==fam.setdefault(n.split('-V')[0],j)
        rec[n]={k:p[k] for k in ('goal','input','stop','fold','old','new')}
    assert len(hist)==72 and len(fam)==32
    q,e=[np.load(f/(tag+'.npy'),allow_pickle=False) for f in (OLD,ALT)]
    assert q.shape==(572,401,13) and e.shape==(572,400,2)
    assert all(x.dtype==np.float64 and np.isfinite(x).all() for x in (q,e))
    return names,rec,q,e[:,:,1]
def snapshot(out,tag,data,z,dev):
    assert z.shape==(572,400,2) and z.dtype==np.float64 and np.isfinite(z).all()
    p=out/(tag+'.npy')
    with p.open('xb') as fp:
        np.save(fp,z,allow_pickle=False);fp.flush();os.fsync(fp.fileno())
    assert np.array_equal(np.load(p,allow_pickle=False),z)
    finish(out,tag,'TWO_PROGRESS_PROFILES_SEALED',arrays={rel(p):sha(p)},data=data,device=dev,
           labels_read=False,read_other=False,from_step=501,positions_per_arm=401)
def labels(out,role):
    c=load(out/'CHECK.json')
    assert c['status']=='PRE_LABEL_MATCH' and not c['labels_read']
    if role=='INDEPENDENT':assert not (out/'MAIN_START.json').exists()
    else:assert role=='MAIN' and (out/'INDEPENDENT.json').exists()
    tag='COLD5' if role=='INDEPENDENT' else 'MAIN5'
    assert sha(out/(tag+'.json'))==c['snapshots'][tag]
    f=load(out/(tag+'.json'));verify(f['arrays']);assert not f['labels_read']
    paths={p.parent.name:p for p in (C/'physical').glob('slot*/*/ticks.jsonl.gz')}
    assert sorted(paths)==sorted(f['data'])
    refs=[load(R/sub/(role+'.json'))['findings'] for sub in
          ('t1170_steer_boundary','t1185_wheel_score','t1191_cross_beat_progress','t1193_steering_interaction')]
    return f['data'],np.load(out/(tag+'.npy'),allow_pickle=False),paths,c['blocks'],*refs
