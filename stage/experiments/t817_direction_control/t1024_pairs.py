"""Factorial distance by speed, one varied pedestrian per layout. All 4 observations stay in the same fold."""
import numpy as np
import t988_pairs as codec
from t988_pairs import balanced,centers,perturb,load,loc,row,store,view,counts,STATE,SCALE,BINS,LOC
from t952_trial import fixed,guard
import t1024_confirm as check
OUT=codec.OUT=fixed.RUNS/'t1024_timing'
N=codec.N=192
BINS['center'],LOC['center']=balanced(N)
AXES=('drive',)
GROUPS=('FS','FF','NS','NF')
EDGES=((0,2),(1,3),(0,1),(2,3))
configure=codec.configure

ALT='379cfb85e47e5ecf3d074302b096f8dee7044bcdefe806f5ebead58791b600e1'
def policy(i):return (STATE,ALT)[(i//8)%2]
def centers():
    return [(f'L{i:02d}','center',dict(seed=None,sha=policy(i),fork=None)) for i in range(N)]
def when(i):return 'early'

def schedule(d,cold=False):
    forks={};items=[];matched=[]
    for family in range(48):
        obs={}
        for j,label in enumerate(GROUPS):
            guard()
            i=family*4+j
            key=f'L{i:02d}';card=d['cards'][key]
            assert card['family']==family and card['layout']==label
            z,a,g=load(loc('center',i))
            k=5 if (len(a)>500 if cold else len(z['states'])>=6) else None
            forks[key]={'drive':k}
            if k is None:continue
            for sign,suffix in ((-1,'a'),(1,'b')):
                items.append([key,'drive_'+suffix,dict(seed=None,axis='drive',sign=sign,sha=policy(i),fork=k)])
            obs[j]=(z['states'][:6].astype(float),a[499,7:13])
        for e,(a,b) in enumerate(EDGES):
            rec=dict(family=family,edge=4*family+e,near=False,history_different=False)
            if a in obs and b in obs:
                (x,u),(y,v)=obs[a],obs[b]
                delta=(u-v).reshape(3,2)
                expected=np.zeros((3,2));j=family%2
                side=(-1)**(family//6)
                if e<2:expected[j,1]=side*(.05 if j==0 else -.07)
                np.testing.assert_allclose(delta,expected,rtol=0.,atol=1e-12)
                gap=abs(x[:,:48]-y[:,:48])
                rec.update(near=bool(gap[5].mean()<=.01),history_different=bool(gap[1:5].max()>=.001),
                           current_mae=float(gap[5].mean()),history_max=float(gap[1:5].max()))
            matched.append(rec)
    assert 16<=len(items)<=384
    return dict(forks=forks,items=items,bins=balanced(len(items))[0],matched=matched,center_sha=fixed.sha(OUT/'center/RESULT.json'))

def summary(table,matched,cold):
    assert len(table)==len(matched)==N
    if cold:
        signs=[];both=[];same=[];reverse=[]
        for rec in table:
            d=rec['drive']
            if d is None or d['prefix_min']<.05:signs.append(0);continue
            delta=d['cost'][0]-d['cost'][1]
            signs.append(int(delta>=.01)-int(delta<=-.01))
        for j in range(48):
            ss,sf,fs,ff=signs[4*j:4*j+4]
            for k,(a,b) in enumerate([(ss,fs),(sf,ff),(ss,sf),(fs,ff)]):
                if a and b:
                    both.append(4*j+k)
                    (same if a==b else reverse).append(4*j+k)
    else:
        def value(d):
            if d is None or d['prefix_min']<.05:return 0.
            return d['cost'][0]-d['cost'][1]
        vals=np.array([value(t['drive']) for t in table]).reshape(48,4)
        s=(vals>=.01).astype(int)-(vals<=-.01)
        signs=s.ravel().tolist()
        prod=np.prod(s[:,np.asarray(EDGES)],axis=2).ravel()
        both=np.flatnonzero(prod).tolist()
        reverse=np.flatnonzero(prod<0).tolist()
        same=np.flatnonzero(prod>0).tolist()
    informative=[i for i in reverse if matched[i]['near'] and matched[i]['history_different']]
    observed=sum(r['drive'] is not None for r in table)
    valid=sum(r['drive'] is not None and r['drive']['prefix_min']>=.05 for r in table)
    families=lambda ids:sorted({i//4 for i in ids})
    gate=dict(coverage=observed==valid==N,reverse=len(families(reverse))>=8,
              same=len(families(same))>=8)
    return dict(signs=signs,active=sum(map(abs,signs)),valid=valid,observed=observed,both=both,same=same,
                reverse=reverse,informative=informative,gate=gate,passed=all(gate.values()))
def analyze(rows,q,cold):
    table=[];offset=N
    for i,(key,_,_) in enumerate(centers()):
        c=rows[i]
        assert (c['key'],c['arm'])==(key,'center')
        rec=dict(key=key,family=i//4,time='early',side=GROUPS[i%4],center=c['clear'],drive=None)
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
    table=[dict(drive=dict(prefix_min=.05,cost=[0,.01] if i%4<2 else [.01,0.])) for i in range(N)]
    matched=[dict(near=True,history_different=True) for _ in range(N)]
    for n in (48,8,7,0):
        for i in range(n*4,N):table[i]['drive']['cost']=[.03,.03]
        a=summary(table,matched,True)
        assert a==summary(table,matched,False) and len(a['reverse'])==len(a['same'])==2*n and a['passed']==(n>=8)
    table[0]['drive']=None
    assert summary(table,matched,True)==summary(table,matched,False)
    return True

