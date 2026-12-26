"""Two finite-order feasibility checks. No optimization or parameter sweep."""
import sys,math,itertools
from t1138_io import x,R,D,E,O,H,get,rel,verify,retired,run,BASE
def plan(g,stack):
    retired(get('INDEPENDENT'))
    assert x.sha(O/'CASES.json')=='d748569c67d2bbb083ac77558875394865fe10385064af21e2732d6cf27fe30d'
    assert x.sha(O/'INDEPENDENT.json')=='628a0f5a3cc29f8e1eaf7a08b25c80890d730623278e4d3c3897e4a1fcbb9609'
    files=[D/'T1138_BOUND_NOTE.md',E/'t1138_bound.py',E/'t1138_bound_audit.py',D/'T1121_TERM_ATTRIBUTION_REPORT.md',
        H/'analysis/PAIRED.json',H/'analysis/CASES.json',O/'CASES.json',O/'INDEPENDENT.json',O/'RESULT.json']
    x.write(O/'BOUND_PLAN.json',dict(pins={rel(f):x.sha(f) for f in files},posthoc=True,rows=128,terms=6,orders=15,comparisons=44,
        error=1e-8,cap=2**20,seconds=60,**x.identity(),**BASE))
def bounds(g,stack):
    v=get('BOUND_PLAN');retired(v);verify(v['pins'],g);eps=v['error']
    table=get('CASES');prior=x.read(H/'analysis/PAIRED.json');assert len(table)==128
    terms={};abc={};low={};high={};gain=[];harm=[]
    for k,r in table.items():
        if not r['full_change'] and not r['contact_avoided']:continue
        assert r['m']>900
        a,b,c=[r['spans'][w]['G'] for w in ('pulse','feedback','late')]
        c+=r['tail'];assert abs(a+b+c-r['G'])<eps
        abc[k]=[a,b,c]
        (gain if r['full_change']==1 else harm).append(k)
        if not r['full_change']:continue
        z=prior['flips'][k];vals=z['terms']
        p=vals[6];s=math.fsum(vals[:6]+vals[7:])
        assert abs(s+p-z['safe_minus_unsafe'])<eps and abs(p)>eps
        # Most permissive common multiplier for nonnegative weights.
        ratio=-s/p;outer=-(s+eps)/(p+eps)
        (low if p>0 else high)[k]=outer
        terms[k]=dict(other=s,prox=p,limit=ratio,outer=outer,kind='lower' if p>0 else 'upper')
    assert len(gain)==4 and len(harm)==11 and len(terms)==6
    conflicts=[[i,j] for i in sorted(low) for j in sorted(high) if low[i]>=high[j]]
    def ratios(n,d):
        return [min((n+u)/(d+w) for u in (-eps,eps) for w in (-eps,eps)),max((n+u)/(d+w) for u in (-eps,eps) for w in (-eps,eps))]
    comparisons=[];witness=[]
    for i,j in itertools.product(sorted(gain),sorted(harm)):
        a,b,c=abc[i];d,e,f=abc[j]
        robust=a>eps and d>eps and ratios(b,a)[1]<=ratios(e,d)[0] and ratios(c,a)[1]<=ratios(f,d)[0]
        comparisons.append(dict(i=i,j=j,proved=robust))
        if robust:witness.append([i,j])
    assert len(comparisons)==44
    x.write(O/'BOUNDS.json',dict(terms=terms,phases=abc,conflicts=conflicts,dominance=witness,checks=comparisons,
        coefficient='IMPOSSIBLE' if conflicts else 'UNRESOLVED',temporal='IMPOSSIBLE' if witness else 'UNRESOLVED',
        plan=x.sha(O/'BOUND_PLAN.json'),resources=g.stats(),**x.identity(),**BASE))
    print('constraints',conflicts,'phase certificates',len(witness))
if __name__=='__main__':run({'plan':plan,'compute':bounds}[sys.argv[1]])
