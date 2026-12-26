"""Frozen TRAIN lineage, sealed arrays and post-seal evidence access."""
from t1178_control import *
from t1197_sources import array,pure,SIDES
from t1196_sources import visible,fingerprint
import gzip,math,cmath,itertools
import numpy as np
P=R/'t1197_endpoint_order'
Q=R/'t1196_remainder_event'
CLOCK=R/'t1194_four_arm_clock'
def forecast(out,tag):
    assert not (out/'CHECK_START.json').exists()
    if tag=='COLD5':assert not (out/'MAIN5_START.json').exists()
    else:assert tag=='MAIN5' and (out/'COLD5.json').exists()
    r=load(out/'REGISTRATION.json');fold=r['source']['fold']
    f=load(P/(tag+'.json'));gate=load(P/'CHECK.json')
    assert not f['labels_read'] and not gate['labels_read']
    names=f['order'];assert names==sorted(fold)
    for p in (P/(tag+'.json'),P/(tag+'.npy')):
        assert sha(p)==gate['snapshot'][rel(p)]
    prev=load(CLOCK/(tag+'.json'));w=load(Q/(tag+'.json'))
    assert not prev['labels_read'] and not w['labels_read']
    verify(prev['arrays'])
    files={p.parent.name:p for p in (C/'physical').glob('slot*/*/decisions.jsonl')}
    q=np.load(P/(tag+'.npy'),allow_pickle=False)
    progress=np.load(CLOCK/(tag+'.npy'),allow_pickle=False)[:,:,1]
    assert q.shape==(572,400,13) and progress.shape==(572,400)
    fam={};hist={}
    for i,n in enumerate(names):
        x=f['arms'][n];v,a=visible(files[n])
        assert x['input']==[fingerprint(v),fingerprint(a)]==prev['data'][n]['input']
        assert x['a']==a and x['fold']==fold[n]==hist.setdefault(x['input'][0],fold[n])==fam.setdefault(n.split('-V')[0],fold[n])
        assert x['L']==prev['data'][n]['stop'] and x['Q']==w['predictions']['arms'][n]['scores'][3]
        assert abs(math.fsum(progress[i,:x['L']])-x['P'])<=1e-9
    assert len(hist)==72 and len(fam)==32 and len(f['pairs'])==858
    return names,q,progress,f
def save(out,tag,z,f,dev):
    assert z.shape==(572,400,8) and np.isfinite(z).all()
    pins={rel(d/(tag+s)):sha(d/(tag+s)) for d in [P,CLOCK] for s in ['.json','.npy']}
    pins[rel(Q/(tag+'.json'))]=sha(Q/(tag+'.json'))
    finish(out,tag,'BEAT_INPUTS_SEALED',device=dev,labels_read=False,read_other=False,
        arrays=array(out,tag,z),sources=pins,arms=f['arms'],pairs=f['pairs'],order=f['order'],
        columns=['W_left','W_right','S_left','S_right','yaw','roll','pitch','progress_step'])
def evidence(out,role):
    tag='COLD5' if role=='INDEPENDENT' else 'MAIN5'
    gate=load(out/'CHECK.json');assert gate['status']=='ALL_FORECASTS_LOCKED' and not gate['labels_read']
    verify(gate['snapshot'])
    if role=='INDEPENDENT':assert not (out/'MAIN_START.json').exists()
    else:assert role=='MAIN' and (out/'INDEPENDENT.json').exists()
    f=load(out/(tag+'.json'))
    assert not f['labels_read'] and f['wall_ns']<gate['wall_ns']<load(out/(role+'_START.json'))['wall_ns']
    z,poses=[np.load(d/(tag+'.npy'),allow_pickle=False) for d in [out,P]]
    model=load(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
    paths={p.parent.name:p for p in (C/'physical').glob('slot*/*/ticks.jsonl.gz')}
    assert sorted(paths)==f['order']
    # Only scoring may open these archives.
    cards=load(C/'REGISTRATION.json')['cards']
    end=load(P/(role+'.json'))['findings']['arms']
    G=np.load(P/(role+'.npy'),allow_pickle=False)
    scores=load(Q/(role+'.json'))['findings']
    return f,z,poses,model,paths,cards,end,G,scores,gate['blocks']
def done(out,role,raw,rows,pairs,inter,count):
    assert raw.shape==(572,2,14,128) and len(rows)==572 and len(pairs)==858 and len(inter)==143
    assert count==482808 and sum(v['T'] for v in rows.values())==196808
    n=sum(2*128*(4*len(v['beats'])-2) for v in rows.values())
    assert n<=2050048
    finish(out,role,'BEAT_DECOMPOSITION',read_main=False,arrays=array(out,role,raw),gate=sha(out/'CHECK.json'),
        ticks_read=count,projections=n,findings=dict(arms=rows,pairs=pairs,inter=inter))
