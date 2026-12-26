"""Only frozen inputs, provenance, shape checks and post-CHECK access."""
from t1178_control import *
from t1196_sources import visible,fingerprint,SIDES
from t1197_sources import pure,array
import math,cmath,itertools
import numpy as np
P=R/'t1198_beat_attitude'
Q=R/'t1196_remainder_event'
A=R/'t1192s_missing_terms'
J=R/'t1195_heading_collision'
Z=R/'t1197_endpoint_order'
PATHS=[R/f for f in ('t1178_ego','t1181_visible_state','t1184_wheel_constraint')]
def inputs(out,role):
    assert not (out/'CHECK_START.json').exists()
    assert (out/'COLD5.json').exists()==(role=='MAIN5')
    fn=role+'.json';bn=role+'.npy'
    reg=load(out/'REGISTRATION.json');fold=reg['source']['fold'];names=sorted(fold)
    paths={p.parent.name:p for p in (C/'physical').glob('slot*/*/decisions.jsonl')}
    refs=[];banks=[]
    for path in PATHS:
        doc=load(path/fn);verify(doc['arrays']);assert doc['status']=='PREDICTED'
        table=doc['findings'];assert sorted(table)==names
        refs.append(table)
        mat=np.load(path/bn,allow_pickle=False)
        assert mat.shape==(572,401,13) and np.isfinite(mat).all()
        banks.append(mat)
    prev=load(P/fn);verify(prev['arrays']);verify(prev['sources'])
    clock=load(Q/fn);parent=load(Z/fn);alt=load(A/fn)
    assert all(not x['labels_read'] for x in (prev,clock,parent,alt))
    assert prev['order']==parent['order']==sorted(paths)==names
    assert prev['arms']==parent['arms']
    blocks=load(P/'CHECK.json')['blocks'];assert len(blocks)==143
    base=clock['predictions']['arms'];offset=np.load(A/bn,allow_pickle=False)[:,:,1]
    old=np.load(J/bn,allow_pickle=False)
    assert old.shape==(572,400,2) and offset.shape==(572,400)
    assert np.isfinite(old).all() and np.isfinite(offset).all()
    seen={};families={}
    for i,n in enumerate(names):
        v,act=visible(paths[n]);h=[fingerprint(v),fingerprint(act)]
        z=prev['arms'][n];x=base[n]
        assert h==z['input']==x['input']==alt['data'][n]['input']
        for u in refs:
            assert h==u[n]['input'] and u[n]['goal']==[10*t for t in v[-1][51:53]]
            assert u[n]['actions'][0]==np.asarray(act,dtype='f4').tolist()
        assert refs[-1][n]['people']==z['people'] and x['a']==act==z['a']
        assert z['Q']==x['scores'][3] and z['L']==x['L']==alt['data'][n]['stop']
        assert z['step']==x['step'] and z['event']==x['event']
        assert x['minimum']==old[i].min(0).tolist() and x['last']==old[i,-1].tolist()
        assert x['fold']==z['fold']==fold[n]==seen.setdefault(h[0],fold[n])==families.setdefault(n.split('-V')[0],fold[n])
    assert len(seen)==72 and len(families)==32
    assert sorted(n for ns in blocks.values() for n in ns)==names
    for ns in blocks.values():assert len({(base[n]['input'][0],fold[n]) for n in ns})==1
    return names,banks,refs[-1],offset,old,base,blocks,load(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
def save(out,role,z,rows,pairs,inter,device):
    assert z.shape==(572,401,10) and not z[:,:201,:8].any() and not z[:,0,8:].any()
    assert len(rows)==572 and len(pairs)==858 and len(inter)==143
    finish(out,role,'TAIL_CORRECTION_SEALED',arrays=array(out,role,z),read_other=False,labels_read=False,
        frames=3432,projections=228800,device=device,order=sorted(rows),arms=rows,pairs=pairs,inter=inter,
        columns=['D78','yaw78','D81','yaw81','D84','yaw84','correction_D','correction_yaw','front_gap','rear_gap'],
        terms=['P','A','R1','B','Q'])
def evidence(out,role):
    gate=load(out/'CHECK.json')
    assert gate['status']=='LOCKED_BEFORE_LABELS' and not gate['labels_read']
    verify(gate['snapshot'])
    if role=='INDEPENDENT':assert not (out/'MAIN_START.json').exists()
    else:assert role=='MAIN' and (out/'INDEPENDENT.json').exists()
    tag='COLD5' if role=='INDEPENDENT' else 'MAIN5'
    f=load(out/(tag+'.json'));assert not f['labels_read']
    assert f['wall_ns']<gate['wall_ns']<load(out/(role+'_START.json'))['wall_ns']
    z=np.load(out/(tag+'.npy'),allow_pickle=False)
    motion=load(P/(role+'.json'))['findings']
    labels=load(Q/(role+'.json'))['findings']
    return f,z,gate['blocks'],motion,labels
def done(out,role,arms,pairs,inter,rank):
    assert len(arms)==572 and len(pairs)==858 and len(inter)==143 and len(rank)==2
    finish(out,role,'SCORED',gate=sha(out/'CHECK.json'),read_main=False,
        findings=dict(arms=arms,pairs=pairs,inter=inter,rank=rank))
