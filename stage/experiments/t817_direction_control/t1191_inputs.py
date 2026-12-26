"""Only access control, sources and key alignment are shared across routes."""
from t1178_control import *
import numpy as np
T85=R/'t1185_wheel_score'
T86=R/'t1186_wheel_tail'
T87=R/'t1187_segment_geometry'
T89=R/'t1189_half_wheel_pose'
T90=R/'t1190_tail_wheel_action'

def read(out,role):
    assert all((out/(tag+'.json')).exists() for tag in ['COLD5','MAIN5'])
    tag='COLD5' if role=='INDEPENDENT' else 'MAIN5'
    p=load(out/(tag+'.json'))
    assert not p['labels_read'] and sha(ROOT/p['trajectory'])==p['trajectory_sha']
    assert sha(ROOT/p['value_file'])==p['value_sha']
    bank=np.load(ROOT/p['trajectory'],allow_pickle=False)
    data=p['data'];ns=sorted(data)
    assert len(ns)==572 and bank.shape==(572,401,13)
    files={f.parent.name:f for f in (C/'physical').glob('slot*/*/ticks.jsonl.gz')}
    cards=load(C/'REGISTRATION.json')['cards']
    assert sorted(files)==ns and all(cards[n.split('-B')[0]]['split']=='TRAIN' for n in ns)
    filename=role+'.json'
    score=load(T85/filename)
    assert score['forecast']==p['value_sha']
    hist=load(T86/filename)['findings']
    geo=load(T87/filename)['findings']['arms']
    old=load(T89/filename)['findings']['pair_Q']
    assert sorted(hist['arms'])==ns==sorted(geo)
    assert all(data[n]['hist']==hist['arms'][n]['hist']==geo[n]['hist'] for n in ns)
    assert sorted(old)==sorted(hist['pairs']) and len(old)==286 and len(hist['inter'])==143
    assert sorted(n for k,v in hist['pairs'].items() for n in v['arms'])==ns
    return ns,bank,data,files,cards,score['findings']['pairs'],hist,geo,old
