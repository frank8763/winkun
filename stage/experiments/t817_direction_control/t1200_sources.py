"""T1200 frozen forecast firewall. No legacy dispatch or score decoding in preflight."""
from t1178_control import *
from t1196_sources import visible,fingerprint,SIDES
from t1197_sources import pure,array
import math,cmath,itertools
import numpy as np
P=R/'t1199_tail_yaw'
J=R/'t1195_heading_collision'
Z=R/'t1197_endpoint_order'
Q=R/'t1196_remainder_event'
N=572
FIELDS=['last_front','last_rear','min_front','min_rear','collision']
CHANNELS=['position','yaw','spin']
def inputs(out,tag):
    assert not (out/'CHECK_START.json').exists()
    if tag=='COLD5':assert not (out/'MAIN5_START.json').exists()
    else:assert tag=='MAIN5' and (out/'COLD5.json').is_file()
    gate=load(P/'CHECK.json');check=load(Z/'CHECK.json')
    assert not gate['labels_read'] and not check['labels_read']
    fn=tag+'.json';bn=tag+'.npy'
    pins={}
    for p in [Z/fn,Z/bn,J/bn,P/fn,P/bn]:
        pins[rel(p)]=(gate if p.parent==P else check)['snapshot'][rel(p)]
    verify(pins)
    z,f=load(Z/fn),load(P/fn)
    assert not z['labels_read'] and not f['labels_read']
    assert f['columns'][6:]==['correction_D','correction_yaw','front_gap','rear_gap']
    assert f['terms']==['P','A','R1','B','Q']
    fold=load(out/'REGISTRATION.json')['source']['fold']
    files={p.parent.name:p for p in (C/'physical').glob('slot*/*/decisions.jsonl')}
    ns=f['order'];blocks=gate['blocks'];assert ns==z['order']==sorted(fold)==sorted(files)
    base,original,delta=[np.load(p/bn,allow_pickle=False) for p in (Z,J,P)]
    assert (base.shape,original.shape,delta.shape)==((N,400,13),(N,400,2),(N,401,10))
    assert all(np.isfinite(v).all() and v.dtype==np.float64 for v in [base,original,delta])
    assert not delta[:,:201,6:8].any() and np.array_equal(delta[:,1:201,8:],original[:,:200])
    hist={};fam={};tracks=[]
    for i,n in enumerate(ns):
        v,act=visible(files[n]);old=z['arms'][n];r=f['arms'][n]
        assert [fingerprint(v),fingerprint(act)]==r['input']==old['input'] and act==old['a']
        assert fold[n]==r['fold']==old['fold']==hist.setdefault(r['input'][0],fold[n])==fam.setdefault(n.split('-V')[0],fold[n])
        assert old['Q']==r['old'][4] and old['L']==r['L']
        assert old['last']==original[i,-1].tolist() and old['minimum']==original[i].min(0).tolist()
        assert r['minimum']==delta[i,1:,8:].min(0).tolist()
        tracks.append(old['people'])
    assert len(hist)==72 and len(fam)==32 and len(blocks)==143
    assert sorted(n for ns0 in blocks.values() for n in ns0)==ns
    for names in blocks.values():assert len({(fold[k],f['arms'][k]['input'][0]) for k in names})==1
    model=load(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
    for i in [29,31]:
        assert model['geom_type'][i]==5 and model['vehicle_geom_size'][i-22]==[.12,.035,0.]
        assert model['vehicle_geom_pos'][i-22]==[0.,0.,0.]
        w,x,y,b=model['geom_quat'][i]
        assert y==b==0 and abs(w*w+x*x-1)<1e-12
    return ns,f,base,original,delta,np.array(tracks),model,pins
def save(out,tag,raw,rows,src,device):
    assert len(rows)==N and raw.shape==(N,200,2,7)
    finish(out,tag,'CHANNELS_LOCKED',labels_read=False,read_other=False,device=device,
       frames=3432,projections=N*199*2*6,bounds=N*200*2,order=sorted(rows),arms=rows,
       fields=FIELDS,channels=CHANNELS,columns=['1','2','3','4','5','6','lower'],
       sources=src,arrays=array(out,tag,raw))
def evidence(out,role):
    gate=load(out/'CHECK.json');assert gate['status']=='SEALED_BEFORE_LABELS' and not gate['labels_read']
    verify(gate['snapshot'])
    if role=='INDEPENDENT':assert not (out/'MAIN_START.json').exists()
    else:assert role=='MAIN' and (out/'INDEPENDENT.json').is_file()
    tag='COLD5' if role=='INDEPENDENT' else 'MAIN5'
    f=load(out/(tag+'.json'));assert not f['labels_read']
    assert f['wall_ns']<gate['wall_ns']<load(out/(role+'_START.json'))['wall_ns']
    raw=np.load(out/(tag+'.npy'),allow_pickle=False)
    old=np.load(J/(tag+'.npy'),allow_pickle=False)
    new=np.load(P/(tag+'.npy'),allow_pickle=False)[:,1:,8:]
    labels=load(P/(role+'.json'))['findings']
    return f,raw,old,new,gate['blocks'],labels
def done(out,role,arms,pairs,inter):
    assert (len(arms),len(pairs),len(inter))==(572,858,143)
    finish(out,role,'ATTRIBUTION_CHECKED',gate=sha(out/'CHECK.json'),read_main=False,
        findings=dict(arms=arms,pairs=pairs,inter=inter))

from t1178_control import *
from t1196_sources import visible,fingerprint,SIDES
from t1197_sources import pure,array
import math,cmath,itertools,hashlib,json,os
import numpy as np
N=572
FIELDS=['last_front','last_rear','min_front','min_rear','collision']
CHANNELS=['position','yaw','spin']
P=R/'t1199_tail_yaw'
J=R/'t1195_heading_collision'
Z=R/'t1197_endpoint_order'
Q=R/'t1196_remainder_event'
