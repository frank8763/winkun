"""Secondary T1139 audit index. Computed exclusively from the checked first-hit table."""
from t1139_io import x,O,E,D,T,H,rel,verify,get,retired,run,BASE,check
from collections import Counter
import sys
def plan(g,stack):
    retired(get('INDEPENDENT'))
    assert x.sha(O/'INDEPENDENT.json')=='fb358258d28e503902eb3cc9150e36a89651e367e9ae75b19d2ad9c3f858aad7'
    assert x.sha(O/'CASES.json')==get('RESULT')['cases']=='dd64645fcd55ec48c00ba4f5a73234aa33568fe25d95f6c846bb8bf36ebe5548'
    files=[E/'t1139_suffix.py',E/'t1139_suffix_audit.py',D/'T1139_SUFFIX_NOTE.md',O/'INDEPENDENT.json',O/'RESULT.json',O/'CASES.json']
    books={v[66:]:v[:64] for root in [T,H] for v in (root/'SHA256.txt').read_text().splitlines()}
    for name in ('t1109_fork','t1130_turn','t1137_hold'):
        p=E/(name+'.py');assert x.sha(p)==books[rel(p)];files.append(p)
    x.write(O/'SUFFIX_PLAN.json',dict(pins={rel(p):x.sha(p) for p in files},seconds=120,max_rows=3328,seen_only=True,
        first_k={'B':5,'H':6},**x.identity(),**BASE))
def index(g,stack):
    p=get('SUFFIX_PLAN');retired(p);verify(p['pins'],g)
    x.write(O/'SUFFIX_START.json',dict(plan=x.sha(O/'SUFFIX_PLAN.json'),**x.identity(),**BASE))
    rows={};stats={};columns=['k','frozen_after','at_risk','complete','joint','cause','lead_steps','collision']
    for key,w in get('CASES')['trajectories'].items():
        check(g);side=key[-1];earliest=p['first_k'][side];rows[key]=[]
        f,r,j,c=w['first'];cause='both' if f==r and j else 'front' if j and f==j else 'rear' if j else 'absent'
        for k,m in enumerate(w['marks'],1):
            if k<5:continue
            rows[key].append([k,k>=earliest,m[2]!='P',w['n']>=100*(k+3),m[2],cause if m[2]=='1' else None,
                              j-k*100 if m[2]=='1' else None,m[3]])
        for name,lo in [('common',6),('mixed',5),('target',earliest)]:
            for lab in [name,name+side]:
                a=stats.setdefault(lab,Counter());a['n']+=1;a[cause]+=1
                accepted=[v for v in rows[key] if v[0]>=lo and v[2]]
                a['risk_rows']+=len(accepted)
                for v in accepted:
                    a['J'+v[4]]+=1;a['C'+v[7]]+=1
                    if v[3]:a['complete_rows']+=1
                if not j:continue
                timely=[v for v in accepted if v[4]=='1' and v[6]>=100]
                state='late' if not timely else 'full' if any(v[3] for v in timely) else 'partial'
                a[state]+=1;a[cause+'_'+state]+=1
    n=sum(map(len,rows.values()));assert len(rows)==256 and n<=p['max_rows']
    x.write(O/'SUFFIX_INDEX.json',dict(columns=columns,rows=rows))
    x.write(O/'SUFFIX.json',dict(count=n,stats=stats,index=x.sha(O/'SUFFIX_INDEX.json'),start=x.sha(O/'SUFFIX_START.json'),
        gate=not any(stats['target'][k] for k in ['late','partial']),resources=g.stats(),**x.identity(),**BASE))
    print(n,stats['target'])
if __name__=='__main__':run({'plan':plan,'index':index}[sys.argv[1]])
