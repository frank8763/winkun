"""Membership and sealed sources only. Route-specific arithmetic is separate."""
from t1178_control import *
import numpy as np
T85=R/'t1185_wheel_score'
T87=R/'t1187_segment_geometry'
T88=R/'t1188_one_beat'
T89=R/'t1189_half_wheel_pose'

def inputs(out,role):
    assert role in ('INDEPENDENT','MAIN')
    for tag in ('COLD_TAIL','MAIN_TAIL'):
        assert (out/(tag+'.json')).is_file() and (out/(tag+'.npy')).is_file()
    tag='COLD_TAIL' if role=='INDEPENDENT' else 'MAIN_TAIL'
    snap=load(out/(tag+'.json'))
    verify(snap['arrays'])
    assert not snap['labels_read'] and not snap['read_other']
    ns=snap['names']
    q=np.load(out/(tag+'.npy'),allow_pickle=False)
    assert q.shape==(572,201,13) and sorted(snap['commands'])==ns
    filename=role+'.json'
    members=load(T88/filename)['findings']['members']
    prev=load(T89/filename)['findings']['records']['6']['arms']
    geo=load(T87/filename)['findings']
    score=load(T85/filename)['findings']['rows']
    files={f.parent.name:f for f in (C/'physical').glob('slot*/*/ticks.jsonl.gz')}
    cards=load(C/'REGISTRATION.json')['cards']
    assert ns==sorted(files)==sorted(prev)==sorted(score)==sorted(geo['arms'])==sorted(members['arms'])
    assert all(cards[n.split('-B')[0]]['split']=='TRAIN' and members['arms'][n]==[n] for n in ns)
    assert len(ns)==572 and len(members['pairs'])==286 and len(members['inter'])==143
    assert sorted(n for v in members['pairs'].values() for n in v)==ns
    for k,v in members['pairs'].items():assert v==geo['pairs'][k][0]
    for k,v in members['inter'].items():assert v==members['pairs'][k+':01']+members['pairs'][k+':23']
    return ns,files,q,snap['commands'],members,prev,geo['arms'],score
