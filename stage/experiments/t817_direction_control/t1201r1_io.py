"""Shared I/O, schema and provenance only. No score or label path."""
from t1178_control import *
import numpy as np
from t1201_register import T,A,W
def fixtures():
    def summary(o,view):
        if view:return [o['edge'][i][2:4] for i in (0,1)]
        return [[o['values'][1][i],o['values'][3][i]] for i in (0,7)]
    raw={'event':list(range(8)),'values':[[j-i for i in range(8)] for j in (5,4,3,-1)]}
    slim={'edge':[[0,0,4,-1],[7,7,-3,-8]]}
    assert summary(raw,False)==summary(slim,True)==[[4,-1],[-3,-8]]
    assert [raw['event'][i] for i in (0,7)]==[r[0] for r in slim['edge']]
    old={1,3}; new={1,4}; universe=set(range(6))
    assert universe-old=={0,2,4,5} and universe-old!=universe-new
    def rate(items):return sum(items)/len(items) if items else None
    assert rate([]) is None and rate([0,1])==.5
    for k in ['actor_gate','remote']:assert k in BASE
    a,b=({'source':s,'rows':[1,2]} for s in ['independent','main'])
    assert a!=b and a['rows']==b['rows']
    json.dumps(dict(BASE,**{'fixture':True}),allow_nan=False)
def streams(out,route):
    from t1091_r1_cold import check_units
    lo,hi=check_units(load(T/'FIELD_UNIT_MAP.json'))
    split=load(T/'split_manifest.json')
    assert {s:len(z) for s,z in split.items()}==dict(TRAIN=32,CALIBRATION=20,DEVELOPMENT=12,HOLDOUT=8)
    assert len(set(sum(split.values(),[])))==72
    for group,names in split.items():
        for name in names:
            x=int(hashlib.sha256(('T1091-R1-layout-split-v1|'+name).encode()).hexdigest(),16)%100
            assert group==('TRAIN' if x<60 else 'CALIBRATION' if x<75 else 'DEVELOPMENT' if x<85 else 'HOLDOUT')
    assert load(A/'INDEPENDENT.json')['status']=='PASS' and load(A/'RESULT.json')['status']=='PASS_DATA_ONLY'
    for n in ['duplicate_aliases','conflict_quarantine','unresolved_quarantine']:assert load(A/(n+'.json'))==[]
    lab=load(A/'label_contract.json')
    assert (lab['clock_Hz'],lab['horizon_steps'],lab['interval'],lab['clearance_unit'])==(500,300,'(t,t+0.6]','mm')
    w=load(W/'FREEZE.json')
    assert w['certificate'] and w['radius']==.059487946491457305
    path=W/('INDEPENDENT.json' if route=='INDEPENDENT' else 'TRAIN.json')
    # Decode just the frozen action-cloud member, never the adjacent row objects.
    buf=path.read_bytes().split(b'"cloud": ',1)[1]
    cloud=json.loads(buf[:buf.index(b'\n    ]')+6])
    assert len(cloud)==2105 and all(f in split['TRAIN'] for f,k,d,s in cloud)
    reg=load(out/'REGISTRATION.json')
    paths=sorted(ROOT/n for n in reg['pins'] if n.endswith('/decisions.jsonl'))
    assert len(paths)==1220
    def digest(z):return hashlib.sha256(json.dumps(z,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()).hexdigest()
    def reader():
        seen=set();n=0
        for j,p in enumerate(paths):
            if j%160==0:health()
            name=p.parent.name
            assert name.split('-V')[0] in split['TRAIN']
            hist=[]
            with p.open('rb') as f:
                for k,line in enumerate(f):
                    n+=1
                    assert n<=10980 and k<=8
                    v=json.loads(line);r=v['frame']
                    assert v['k']==k and r['step']==100*k and abs(r['time']-k/5)<1e-10
                    z=r['packet']
                    assert len(z)==120 and (np.asarray(z)>=lo).all() and (np.asarray(z)<=hi).all()
                    hist=(hist+[z])[-6:]
                    if k<5:continue
                    a=v['command']['a']
                    key=(v['observation_hash'],v['action_hash'])
                    assert key==(digest(hist),digest(a)) and key not in seen
                    assert len(a)==2 and max(map(abs,a))<=1 and len(seen)<4266
                    seen.add(key)
                    yield name+':'+str(k),list(key),np.asarray(hist),a
        assert len(seen)==4266
    return reader(),np.array([v[2:] for v in cloud]),ninputs(paths)
def ninputs(paths):
    assert sum(T in p.parents for p in paths)==648 and sum(C in p.parents for p in paths)==572
    return len(paths)
def output(out,role,rows,grad):
    assert len(rows)==4266 and sum(int(k.split('-B')[1].split(':')[0])<9 for k in rows)==2214
    finish(out,role,'INPUT_AUDIT',rows=rows,gradient=grad,labels_decoded=0)
