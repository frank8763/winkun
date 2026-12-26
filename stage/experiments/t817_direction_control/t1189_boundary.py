"""File and membership boundaries. All numerical implementations are route-local."""
from t1178_control import *
import numpy as np
T84=R/'t1184_wheel_constraint'
T86=R/'t1186_wheel_tail'
T87=R/'t1187_segment_geometry'
T88=R/'t1188_one_beat'
def inputs(out,role):
    assert all((out/(tag+ext)).is_file() for tag in ('COLD5','MAIN5','COLD6','MAIN6') for ext in ('.json','.npy'))
    label='COLD' if role=='INDEPENDENT' else 'MAIN'
    bank={};meta={}
    for k in ('5','6'):
        info=load(out/(label+k+'.json'));assert not info['labels_read']
        verify(info['arrays'])
        bank[k]=np.load(out/(label+k+'.npy'),allow_pickle=False)
        meta[k]=load(T84/(label+k+'.json'))['findings']
        assert info['names']==sorted(meta[k])==sorted(meta['5'])
    ref=load(T88/(role+'.json'))['findings']
    history=load(T86/(role+'.json'))['findings']
    groups=load(T88/'RESULT.json')['groups']
    ns=sorted(meta['5']);members=ref['members']
    assert ns==sorted(members['arms']) and len(ns)==572 and len({meta['5'][n]['input'][0] for n in ns})==72
    assert len(members['pairs'])==286 and len(members['inter'])==143
    assert sorted(n for v in members['pairs'].values() for n in v)==ns
    for key,v in members['pairs'].items():assert v==history['pairs'][key]['arms']
    for key,v in members['inter'].items():assert v==members['pairs'][key+':01']+members['pairs'][key+':23']
    cards=load(C/'REGISTRATION.json')['cards']
    files={f.parent.name:f for f in (C/'physical').glob('slot*/T1097*-B*/ticks.jsonl.gz')}
    assert sorted(files)==ns and all(cards[n.split('-B')[0]]['split']=='TRAIN' for n in ns)
    assert [len(groups[k]) for k in ['current_wrong','focus','focus_persistent','lost','fixed']]==[48,19,9,29,20]
    return bank,meta,ns,members,history,ref['records'],cards,files
