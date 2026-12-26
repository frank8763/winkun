"""Read-only pre-action firewall, pinned forecast inputs and evidence I/O."""
from t1178_control import *
import re,ast,math,cmath,itertools
import numpy as np
OLD=R/'t1184_wheel_constraint'
ALT=R/'t1192s_missing_terms'
CLOCK=R/'t1194_four_arm_clock'
PARENT=R/'t1195s_column_recovery'
ORIG=R/'t1195_heading_collision'
PARTS=['distance','step','success','proximity','smoothness','near_goal_speed','stalled']
SIDES=['01','02','03','12','13','23']
CELLS=['00','10','01','11']
def fingerprint(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def visible(path):
    def field(line,pattern):
        m=re.findall(pattern,line);assert len(m)==1
        return json.loads(m[0])
    history=[]
    with path.open('rb') as f:
        for j in range(6):
            line=next(f)
            history.append(field(line,rb'"packet"\s*:\s*(\[[^\]]+\])'))
        action=field(line,rb'"command"\s*:\s*\{[^}]*?"a"\s*:\s*(\[[^\]]+\])')
    assert np.shape(history)==(6,120) and np.isfinite(history).all()
    assert len(action)==2 and max(map(abs,action))<=1
    assert np.max(abs(np.array(history)[:,112]-(1-np.arange(6)/9)))<3e-7
    return history,action
def inputs(out,tag):
    assert not (out/'CHECK_START.json').exists() and not (out/'INDEPENDENT_START.json').exists()
    if tag=='COLD5':assert not (out/'MAIN5_START.json').exists()
    else:assert tag=='MAIN5' and (out/'COLD5.json').is_file()
    reg=load(out/'REGISTRATION.json')
    fold=reg['source']['fold']
    src=load(OLD/(tag+'.json'));alt=load(ALT/(tag+'.json'))
    assert not alt['labels_read'] and src['status']=='PREDICTED'
    verify(src['arrays']);verify(alt['arrays'])
    obs=src['findings'];eq=alt['data']
    q,e=[np.load(d/(tag+'.npy'),allow_pickle=False) for d in (OLD,ALT)]
    assert q.shape==(572,401,13) and e.shape==(572,400,2)
    assert all(x.dtype==np.float64 and np.isfinite(x).all() for x in (q,e))
    files={p.parent.name:p for p in (C/'physical').glob('slot*/*/decisions.jsonl')}
    names=sorted(fold)
    assert sorted(obs)==sorted(eq)==names==sorted(files)
    hist={};fam={};meta={};blocks=load(PARENT/'CHECK.json')['blocks']
    for n in names:
        v,a=visible(files[n]);r=obs[n];p=eq[n]
        h=[fingerprint(v),fingerprint(a)]
        assert h==r['input']==p['input'] and p['goal']==r['goal']==[10*y for y in v[-1][51:53]]
        assert np.asarray(a,dtype='f4').tolist()==r['actions'][0] and len(r['actions'])==4
        assert p['fold']==fold[n]==hist.setdefault(h[0],fold[n])==fam.setdefault(n.split('-V')[0],fold[n])
        assert 100<p['stop']<=400 and len(r['people'])==2
        meta[n]=dict(input=h,fold=fold[n],L=p['stop'],P=p['new'][2],a=a)
    assert len(hist)==72 and len(fam)==32 and len(blocks)==143
    assert sorted(n for ns in blocks.values() for n in ns)==names
    file=ORIG/'COLD5.json' if tag=='COLD5' else PARENT/'MAIN_COLUMN.json'
    prior=load(file);check=load(PARENT/'CHECK.json')
    assert not prior['labels_read'] and not check['labels_read'] and sha(file)==check['snapshot'][rel(file)]
    ref=prior['predictions']['arms']
    for n,m in meta.items():
        r=ref[n]
        assert all(m[k]==r[k] for k in m)
        for key in ['event','first','step','minimum','last']:m[key]=r[key]
        assert (r['step']>0)==(min(r['minimum'])<=0)
        assert len(r['terms'])==6
    return names,blocks,meta,obs,q,e[:,:,1],ref
def save(out,tag,rows,pairs,inter,device):
    assert len(rows)==572 and len(pairs)==858 and len(inter)==143
    finish(out,tag,'FOUR_CELLS_SEALED',labels_read=False,read_other=False,
           device=device,frames=3432,predictions=dict(arms=rows,pairs=pairs,inter=inter))
def labels(out,role):
    gate=load(out/'CHECK.json')
    assert gate['status']=='ALL_PREDICTIONS_LOCKED' and not gate['labels_read']
    if role=='INDEPENDENT':assert not (out/'MAIN_START.json').exists()
    else:assert role=='MAIN' and (out/'INDEPENDENT.json').exists()
    for k,h in gate['snapshot'].items():assert sha(out/k)==h
    tag='COLD5' if role=='INDEPENDENT' else 'MAIN5'
    f=load(out/(tag+'.json'))
    assert not f['labels_read'] and f['wall_ns']<gate['wall_ns']<load(out/(role+'_START.json'))['wall_ns']
    # Outcome-bearing documents are loaded only below this line.
    clock,prior=[load(p/(role+'.json'))['findings'] for p in (CLOCK,PARENT)]
    return f['predictions'],gate['blocks'],clock,prior
