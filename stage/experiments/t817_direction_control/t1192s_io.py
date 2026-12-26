"""Only I/O, firewall and integrity gates. No numerical method shared."""
from t1178_control import *
import numpy as np
V=R/'t1185_wheel_score'
OLD=R/'t1192_longitudinal_forecast'
B=R/'t1191_cross_beat_progress'
def fingerprint(value):
    raw=json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()
def inputs(out,role):
    assert not (out/'CHECK_START.json').exists()
    if role=='COLD5':assert not (out/'MAIN5_START.json').exists()
    else:assert role=='MAIN5' and (out/'COLD5.json').exists()
    src=load(out/'REGISTRATION.json')['source'];ns=sorted(src['fold'])
    arrays=[];meta=[]
    for folder in ['t1178_ego','t1181_visible_state','t1184_wheel_constraint']:
        root=R/folder;f=load(root/(role+'.json'))
        verify(f['arrays'])
        table=f['findings'];assert sorted(table)==ns
        ar=np.load(root/(role+'.npy'),allow_pickle=False)
        assert ar.shape==(572,401,13) and ar.dtype==np.float64 and np.isfinite(ar).all()
        arrays.append(ar);meta.append(table)
    files={p.parent.name:p for p in (C/'physical').glob('slot*/*/decisions.jsonl')}
    val=V/('COLD_VALUE.json' if role=='COLD5' else 'CUDA_VALUE.json')
    plans=load(val); assert sorted(files)==ns==sorted(plans)
    A=np.load(OLD/(role+'.npy'),allow_pickle=False)
    assert A.shape==(572,400) and sha(OLD/(role+'.npy'))=='198664014a920ce941622736c32b58380d86ceb4fa67ac28a0aaef26178400c3'
    cache={}; seen={};groups={}
    for n in ns:
        with files[n].open('rb') as f:
            hist=[]
            for i in range(6):
                row=json.loads(next(f));assert row['k']==i
                hist.append(row['frame']['packet'])
            act=row['command']['a'];pair=[fingerprint(hist),fingerprint(act)]
            assert pair==[row['observation_hash'],row['action_hash']]
        x=np.asarray(hist);assert x.shape==(6,120) and np.isfinite(x).all()
        goal=(10*x[-1,51:53]).tolist()
        for f in meta:
            assert f[n]['input']==pair and f[n]['goal']==goal
            assert f[n]['actions'][0]==np.asarray(act,dtype='f4').tolist()
        L,h,t,H=plans[n];assert L==min([u for u in h if u]+[400]) and 100<L<=400
        j=src['fold'][n]
        assert seen.setdefault(pair[0],j)==groups.setdefault(n.split('-V')[0],j)==j
        cache[n]=dict(input=pair,goal=goal,stop=L,ref=[float(H),float(t[0])],fold=j)
    assert len(seen)==72 and len(groups)==src['families']
    return ns,arrays,A,cache,sha(val)
def record(out,role,meta,arr,val,device):
    target=out/(role+'.npy')
    assert arr.shape==(572,400,2) and np.isfinite(arr).all() and arr.dtype==np.float64
    with target.open('xb') as f:np.save(f,arr,allow_pickle=False)
    assert np.array_equal(np.load(target,allow_pickle=False),arr)
    finish(out,role,'MISSING_TERMS_SEALED',arrays={rel(target):sha(target)},data=meta,value_sha=val,
           engine=device,labels_read=False,frames=3432,physics=0,policy_queries=0)
def scoring(out,role):
    check=load(out/'CHECK.json');assert check['status']=='SEALED_BEFORE_LABELS'
    if role=='INDEPENDENT':assert not (out/'MAIN_START.json').exists()
    else:assert (out/'INDEPENDENT.json').exists() and role=='MAIN'
    tag='COLD5' if role=='INDEPENDENT' else 'MAIN5'
    source=out/(tag+'.json');assert sha(source)==check['snapshot'][tag]
    doc=load(source);verify(doc['arrays']); data=doc['data'];ns=sorted(data)
    z=np.load(out/(tag+'.npy'),allow_pickle=False)
    f=load(V/(role+'.json'));assert f['forecast']==doc['value_sha']
    files={p.parent.name:p for p in (C/'physical').glob('slot*/*/ticks.jsonl.gz')}
    assert sorted(files)==ns and not doc['labels_read']
    return ns,data,z,f['findings'],files
