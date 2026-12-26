"""Post hoc, two arithmetic paths on independently verified pair rows."""
import math,sys
from collections import Counter
from t1137_io import x,D,E,O,A,get,old,run
P=D/'T1137_PAIRED_NOTE.md'
def plan(g,stack):
    assert x.sha(A/'CASES.json')=='264d907e07bf3d74e7e6cf0482c4036c8976ae83ebf6080c369c93d4f438328b'
    assert x.sha(A/'INDEPENDENT.json')=='e1b46e4c2d3bb229c8476e1e83b629586e0be549467b5bbbdcf364c5ceef0c8a'
    old(get('analysis/INDEPENDENT'))
    x.write(A/'PAIRED_PLAN.json',dict(note=x.sha(P),source=x.sha(E/'t1137_paired.py'),cases=x.sha(A/'CASES.json'),limit=128,posthoc=True,**x.identity(),**x.BASE))
def compute(g,stack):
    v=get('analysis/PAIRED_PLAN');old(v)
    assert x.sha(P)==v['note'] and x.sha(E/'t1137_paired.py')==v['source'] and x.sha(A/'CASES.json')==v['cases']
    rows=get('analysis/CASES');assert len(rows)==v['limit']
    matrix=Counter();flips={};added={};err=0.
    for key,r in rows.items():
        h=r['hold'];b=r['original'];d=r['delta']
        def label(z):return 'breach' if z['first'][1]!=None else 'censored' if z['steps']<1800 else 'clear'
        matrix[label(b)+'-'+label(h)]+=1
        if h['complete_clean'] and b['complete_clean'] and h['full']!=b['full']:
            direction=1 if h['full'] else -1
            terms=[a*direction for a in d['common_terms']]
            loser=b if h['full'] else h
            flips[key]=dict(gained=h['full'],safe_minus_unsafe=d['G']*direction,terms=terms,unsafe_roles=[i for i,j in enumerate(loser['first']) if j],
                natural_end=r['natural']['end'],width=r['width'])
        if not b['contact'] and h['contact']:
            added[key]=[d['G'],d['common'],d['tail'],d['tail_terms'][6]]
    def state(z):return ['clear','censored','breach'][2 if z['mm'][1]<50 else int(z['end']=='front')]
    audit={a+'-'+b:sum(state(r['original'])==a and state(r['hold'])==b for r in rows.values()) for a in ('clear','censored','breach') for b in ('clear','censored','breach')}
    assert dict(matrix)=={k:v for k,v in audit.items() if v}
    for k,r in rows.items():
        h,b=r['hold'],r['original']
        assert (k in added)==(h['end']=='front' and b['end']=='timeout')
        assert (k in flips)==(h['end']==b['end']=='timeout' and (min(h['mm'])<50)!=(min(b['mm'])<50))
        if k in flips:
            good,bad=sorted([h,b],key=lambda a:min(a['mm']),reverse=True)
            values=[a-b for a,b in zip(good['terms'],bad['terms'])]
            q=flips[k];assert q['unsafe_roles']==[i for i in range(2) if bad['mm'][i]<50] and q['gained']==(good==h)
            err=max(err,abs(math.fsum(values)-q['safe_minus_unsafe']),*(abs(a-b) for a,b in zip(values,q['terms'])))
        if k in added:
            a,c,t,u=added[k];err=max(err,abs(a-(h['G']-b['G'])),abs(c-math.fsum(r['delta']['common_terms'])),abs(t-(a-c)),abs(u-(h['terms'][6]-b['terms'][6]-r['delta']['common_terms'][6])))
    assert err<=1e-8 and len(flips)==6 and len(added)==9 and sum(audit.values())==128
    x.write(A/'PAIRED.json',dict(plan=x.sha(A/'PAIRED_PLAN.json'),matrix=audit,flips=flips,added=added,max_error=err,
        order=get('REGISTRATION')['reward_terms'],status='PASS_PAIRED_ARITHMETIC',resources=g.stats(),**x.identity(),**x.BASE))
    print(audit,err)
    for k,z in flips.items():print(k,z['unsafe_roles'],z['natural_end'],z['gained'],round(z['safe_minus_unsafe'],6),[round(a,5) for a in z['terms']])
    for k,z in added.items():print(k,[round(a,4) for a in z])
if __name__=='__main__':run(dict(plan=plan,compute=compute)[sys.argv[1]])
