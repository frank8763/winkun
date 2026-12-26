"""Independent I/O, schema and provenance only. No labels, scores or outcome decoding."""
from t1178_control import *
import hashlib,json,math
import numpy as np
from t1201_register import T,A,W,C

def synthetic():
    raw={'event':list(range(8)),'values':[[j-i for i in range(8)] for j in (5,4,3,-1)]}
    slim={'edge':[[0,0,4,-1],[7,7,-3,-8]]}
    assert [[raw['values'][1][i],raw['values'][3][i]] for i in (0,7)]==[r[2:4] for r in slim['edge']]
    assert [raw['event'][i] for i in (0,7)]==[r[0] for r in slim['edge']]
    old={1,3}; new={1,4}; universe=set(range(6))
    assert universe-old=={0,2,4,5} and universe-old!=universe-new
    assert (sum([]) if [] else None) is None
    assert dict(BASE,fixture=True)['actor_gate']=='NO-GO'

def digest(z):
    return hashlib.sha256(json.dumps(z,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()).hexdigest()

def schema():
    from t1091_r1_cold import check_units
    lo,hi=check_units(load(T/'FIELD_UNIT_MAP.json'))
    split=load(T/'split_manifest.json')
    assert {s:len(z) for s,z in split.items()}=={'TRAIN':32,'CALIBRATION':20,'DEVELOPMENT':12,'HOLDOUT':8}
    assert len(set(sum(split.values(),[])))==72
    for group,names in split.items():
        for name in names:
            q=int(hashlib.sha256(('T1091-R1-layout-split-v1|'+name).encode()).hexdigest(),16)%100
            assert group==('TRAIN' if q<60 else 'CALIBRATION' if q<75 else 'DEVELOPMENT' if q<85 else 'HOLDOUT')
    assert load(A/'INDEPENDENT.json')['status']=='PASS'
    assert load(A/'RESULT.json')['status']=='PASS_DATA_ONLY'
    for n in ['duplicate_aliases','conflict_quarantine','unresolved_quarantine']: assert load(A/(n+'.json'))==[]
    lab=load(A/'label_contract.json')
    assert (lab['clock_Hz'],lab['horizon_steps'],lab['interval'],lab['clearance_unit'])==(500,300,'(t,t+0.6]','mm')
    w=load(W/'FREEZE.json')
    assert w['certificate'] and w['radius']==.059487946491457305
    # Parse only the frozen action-cloud member, never a label array.
    raw=(W/'TRAIN.json').read_bytes()
    start=raw.index(b'"cloud":')+len(b'"cloud":')
    buf=raw[start:]
    end=buf.index(b'\n    ]')+len(b'\n    ]')
    cloud=json.JSONDecoder().raw_decode(buf[:end].decode())[0]
    assert len(cloud)==2105 and all(f in split['TRAIN'] for f,k,d,s in cloud)
    return lo,hi,split,cloud

def input_paths(split):
    pins=load(T/'cold/AUTH.json')['pins']
    names=[]
    for p in sorted((T/'physical').glob('slot*/T1097-*/decisions.jsonl')):
        if p.parent.name.split('-V')[0] in split['TRAIN']: names.append(p)
    c_pins=load(C/'physical_PINS.json')
    for p in sorted((C/'physical').glob('slot*/T1097-*/decisions.jsonl')):
        # T1167 is fixed TRAIN reflection and source pins cover all 572 files.
        if p.name=='decisions.jsonl': names.append(p)
    assert len(names)==1220
    return names,pins,c_pins

def read_inputs(split,lo,hi):
    names,pins,c_pins=input_paths(split)
    rows=[]; seen=set(); train_count=0; grid_count=0
    for p in names:
        source=pins if p.is_relative_to(T) else c_pins
        assert rel(p) in source and sha(p)==source[rel(p)]
        fam=p.parent.name.split('-V')[0]
        assert fam in split['TRAIN']
        hist=[]
        with p.open('rb') as fp:
            for k,line in enumerate(fp):
                obj=json.loads(line); fr=obj['frame']
                assert obj['k']==k and fr['step']==100*k and abs(fr['time']-.2*k)<1e-10
                z=fr['packet']; assert len(z)==120 and np.isfinite(z).all()
                az=np.asarray(z,dtype=float)
                assert (az>=lo).all() and (az<=hi).all()
                hist=(hist+[z])[-6:]
                if k<5: continue
                act=obj['command']['a']; key=(obj['observation_hash'],obj['action_hash'])
                assert key==(digest(hist),digest(act)) and key not in seen
                assert len(act)==2 and max(map(abs,act))<=1
                seen.add(key)
                rec=dict(key=f"{p.parent.name}:{k}",family=fam,history=[list(x) for x in hist],
                         action=[float(x) for x in act],source=rel(p))
                rows.append(rec)
                if p.is_relative_to(T): train_count+=1
                else: grid_count+=1
    assert len(rows)==4266 and train_count==2214 and grid_count==2052 and len(seen)==4266
    return rows

def output(out,role,rows,gradient):
    assert len(rows)==4266 and all(np.isfinite(np.asarray(v['metric'])).all() for v in rows.values())
    finish(out,role,'INPUT_AUDIT',rows=len(rows),findings=rows,gradient=gradient,labels_decoded=0)
