"""Membership, file firewall, and I/O only. Units are shared. Formulae are route-local."""
from t1178_control import *
import numpy as np
PARENT=R/'t1192s_missing_terms'
WHEEL=R/'t1189_half_wheel_pose'
V=R/'t1185_wheel_score'
def fingerprint(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def windows(out,tag):
    assert not (out/'CHECK_START.json').exists()
    if tag=='COLD5':assert not (out/'MAIN5_START.json').exists()
    else:assert tag=='MAIN5' and (out/'COLD5.json').exists()
    part=load(out/'REGISTRATION.json')['source']['fold']
    inputs=load(R/'t1184_wheel_constraint'/(tag+'.json'))['findings']
    files={p.parent.name:p for p in (C/'physical').glob('slot*/*/decisions.jsonl')}
    assert sorted(part)==sorted(inputs)==sorted(files) and len(part)==572
    ctrl=load(R/'t1128_factory/ASSEMBLY_CONTRACT.json')['actuator_ctrlrange'][:4]
    assert ctrl==[[-.5235987756,.5235987756]]*2+[[-20.,20.]]*2
    seen={};fam={};refs={};data=[]
    for n in sorted(part):
        with files[n].open('rb') as f:
            obs=[]
            for j in range(6):
                row=json.loads(next(f));assert row['k']==j
                obs.append(row['frame']['packet'])
            a=row['command']['a']
            key=[fingerprint(obs),fingerprint(a)]
            assert key==inputs[n]['input']==[row['observation_hash'],row['action_hash']]
        assert len(a)==2 and max(map(abs,a))<=1 and np.asarray(obs).shape==(6,120)
        assert seen.setdefault(key[0],part[n])==fam.setdefault(n.split('-V')[0],part[n])==part[n]
        raw=obs[4][53:56]+obs[5][53:56]+obs[5][113:117]
        limits=[2]*6+[3]*4
        assert all(abs(v)<=bound for v,bound in zip(raw,limits))
        sat=any(abs(v)==bound for v,bound in zip(raw,limits))
        feats=[float(x*scale) for x,scale in zip(raw,[1.,1.,2.]*2+[.5,.5,3.,3.])]+list(map(float,a))
        refs[n]=dict(input=key,fold=part[n],sat=sat,x=feats)
        data.append(feats)
    assert (len(seen),len(fam))==(72,32)
    return refs,data
def save(out,role,refs,values,device):
    assert len(refs)==len(values)==572
    for row,v in zip(refs.values(),values,strict=True):
        assert len(v)==9 and np.isfinite(v).all()
        assert abs(sum(v[:2])-v[4])<1e-12 and abs(sum(v[2:4])-v[4])<1e-12
        row['signal']=v
    finish(out,role,'SIGNAL_SEALED',data=refs,frames=3432,synthetic=6,device=device,
           labels_read=False,read_other=False,physics=0,policy_queries=0)
def scoring(out,role):
    chk=load(out/'CHECK.json');assert chk['status']=='PRE_LABEL_MATCH'
    if role=='INDEPENDENT':assert not (out/'MAIN_START.json').exists()
    else:assert role=='MAIN' and (out/'INDEPENDENT.json').exists()
    tag='COLD5' if role=='INDEPENDENT' else 'MAIN5'
    fp=out/(tag+'.json');assert sha(fp)==chk['forecasts'][tag]
    p=load(fp);assert not p['labels_read']
    data=p['data']
    a=load(PARENT/(role+'.json'))['findings']
    w=load(WHEEL/(role+'.json'))['findings']['records']['5']
    assert sorted(a['arms'])==sorted(w['arms'])==sorted(data)
    assert len(a['pairs'])==858 and len(w['pairs'])==286 and len(w['inter'])==143
    assert all(v['fold']==a['arms'][n]['fold'] for n,v in data.items())
    return data,a,w
