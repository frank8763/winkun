"""Fixed-time matched motion contrasts under a single frozen continuation."""
from pathlib import Path
import numpy as np
import t988_pairs as codec
from t988_pairs import balanced,centers,perturb,load,loc,row,store,view,counts,STATE,SCALE,N,BINS,LOC
from t952_trial import fixed,read,guard
import t990_confirm as check
OUT=codec.OUT=fixed.RUNS/'t990_timing'
AXES=('drive',)
def when(i):return 'early'

def schedule(d,cold=False):
    forks={};items=[];matched=[]
    for family in range(48):
        pair=[]
        for i in (family*2,family*2+1):
            guard()
            key=f'L{i:02d}';card=d['cards'][key]
            assert card['family']==family and card['layout']==('rear' if i%2 else 'front')
            z,a,g=load(loc('center',i))
            k=5 if (len(a)>500 if cold else len(z['states'])>=6) else None
            forks[key]={'drive':k}
            if k is None:continue
            for sign,suffix in ((-1,'a'),(1,'b')):
                items.append([key,'drive_'+suffix,dict(seed=None,axis='drive',sign=sign,sha=STATE,fork=k)])
            pair.append((z['states'][:6].astype(float),a[499,7:13]))
        rec=dict(family=family,near=False,history_different=False)
        if len(pair)==2:
            (x,u),(y,v)=pair
            assert np.array_equal(x[0],y[0])
            np.testing.assert_allclose(u,v,rtol=0.,atol=1e-12)
            gap=abs(x[:,:48]-y[:,:48])
            rec.update(near=bool(gap[5].mean()<=.01),history_different=bool(gap[1:5].max()>=.001),
                       current_mae=float(gap[5].mean()),history_max=float(gap[1:5].max()))
        matched.append(rec)
    assert 16<=len(items)<=192
    return dict(forks=forks,items=items,bins=balanced(len(items))[0],matched=matched,center_sha=fixed.sha(OUT/'center/RESULT.json'))

configure=codec.configure
def summary(table,matched,cold):
    if cold:
        signs=[]
        for rec in table:
            d=rec['drive']
            if d is None or d['prefix_min']<.05:signs.append(0);continue
            delta=d['cost'][0]-d['cost'][1]
            signs.append(0 if abs(delta)<.01 else (1 if delta>0 else -1))
        both=[i for i in range(48) if all(signs[2*i:2*i+2])]
        reverse=[i for i in both if sum(signs[2*i:2*i+2])==0]
    else:
        def value(d):
            if d is None or d['prefix_min']<.05:return 0.
            return d['cost'][0]-d['cost'][1]
        vals=np.array([value(t['drive']) for t in table]).reshape(48,2)
        s=(vals>=.01).astype(int)-(vals<=-.01)
        signs=s.ravel().tolist()
        both=np.flatnonzero(s.all(1)).tolist()
        reverse=np.flatnonzero(s.prod(axis=1)==-1).tolist()
    informative=[i for i in reverse if matched[i]['near'] and matched[i]['history_different']]
    expected=[i for i in reverse if signs[2*i]<0]
    observed=sum(r['drive'] is not None for r in table)
    valid=sum(r['drive'] is not None and r['drive']['prefix_min']>=.05 for r in table)
    gate=dict(coverage=observed==valid==96,reverse=len(reverse)>=8,informative=len(informative)>=8)
    return dict(signs=signs,active=sum(map(abs,signs)),valid=valid,observed=observed,both=both,
                reverse=reverse,expected=expected,informative=informative,gate=gate,passed=all(gate.values()))
def analyze(rows,q,cold):
    table=[];offset=N
    for i,(key,_,_) in enumerate(centers()):
        c=rows[i]
        assert (c['key'],c['arm'])==(key,'center')
        rec=dict(key=key,family=i//2,time='early',side='rear' if i%2 else 'front',center=c['clear'],drive=None)
        if q['forks'][key]['drive'] is not None:
            a,b=rows[offset:offset+2]
            assert a['key']==b['key']==key and (a['arm'],b['arm'])==('drive_a','drive_b')
            assert a['k']==b['k']==5 and a['prefix']==b['prefix']==c['prefix']['drive']
            assert a['prefix_min']==b['prefix_min'] and a['reference']==b['reference'] and a['mu']==b['mu']
            assert a['action'][0]<a['reference'][0]<b['action'][0]
            assert a['action'][1]==a['reference'][1]==b['action'][1]
            rec['drive']=dict(k=5,prefix_min=a['prefix_min'],cost=[a['cost'],b['cost']],clear=[a['clear'],b['clear']],first=offset)
            offset+=2
        table.append(rec)
    assert offset==len(rows)
    info=summary(table,q['matched'],cold)
    tot=counts(rows)
    info['eligible']=info['passed'] and not tot['boundary']
    return dict(support=info,table=table,totals=tot,by_arm={a:counts([r for r in rows if r['arm']==a])
            for a in ('center','drive_a','drive_b')})
def synthetic():
    table=[dict(drive=dict(prefix_min=.05,cost=[0,.01] if not i%2 else [.01,0.])) for i in range(96)]
    matched=[dict(near=True,history_different=True) for _ in range(48)]
    for n in (48,8,7,0):
        for i in range(n,48):table[2*i]['drive']['cost']=[.03,.03]
        a=summary(table,matched,True)
        assert a==summary(table,matched,False) and len(a['reverse'])==n and a['passed']==(n>=8)
    return True
