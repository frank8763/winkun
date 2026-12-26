"""Check bounds by streaming over the sealed columns without importing producer arithmetic."""
from statistics import median
import math
import numpy as np
from t1134_io import x,O,T,run,BASE,retired,check,verify

def audit(g,stack):
    d=x.read(O/'SCALE.json');retired(d)
    verify(x.read(O/'SCALE_PLAN.json')['pins'],g)
    assert d['plan']==x.sha(O/'SCALE_PLAN.json') and d['start']==x.sha(O/'SCALE_START.json')
    x.write(O/'SCALE_AUDIT_START.json',dict(source=x.sha(O/'SCALE.json'),**x.identity(),**BASE))
    old=x.read(T/'WHEEL_CASES.json');raw=x.read(T/'CASES.json')
    cells=x.read(O/'CASES.json')
    values=np.load(O/'STEPS.npy',allow_pickle=False)
    rows={};cursor=0;checks=0;fp=0;error=0.;close=0.
    def compare(a,b):
        nonlocal checks,fp,error
        if isinstance(a,list):
            for u,v in zip(a,b,strict=True):compare(u,v)
        elif isinstance(a,dict):
            assert set(a)==set(b)
            for k in a:compare(a[k],b[k])
        elif isinstance(a,float):
            assert abs(a-b)<=1e-10,(a,b)
            fp+=1;error=max(error,abs(a-b))
        else:
            assert a==b,(a,b)
            checks+=1
    for key,c in sorted(raw.items()):
        check(g)
        mark=old[key]['rear']['actual'];label=old[key]['rear']['after'];W=old[key]['minimum']
        stop=min(c['steps'],900)
        marks={'D':None,'normal_error':None,'override_error':None}
        changed=0;terms=None
        for j in range(601,stop+1):
            step,gap,surface,_,_,p0,p1,p2,_,_,f0,f1,f2=values[cursor].tolist()
            cursor+=1;assert step==j
            p=min(p0,p1,p2);f=min(f0,f1,f2)
            if gap!=surface:
                assert gap==0;changed+=1
            for fld,val in [('D',abs(f-p)),('normal_error' if gap==surface else 'override_error',abs(surface-f))]:
                if marks[fld] is None or marks[fld][0]<val:marks[fld]=[val,j]
            if j==mark:
                E=old[key]['at_event']
                terms=[E-p,p-f,f-surface]
                close=max(close,abs(math.fsum(terms)-(E-surface)))
        assert changed==cells[key]['gap_zero_override']
        margin=W-.05-marks['D'][0]
        stable=(None if label=='censored' else (.05-W>marks['D'][0] if label=='TP' else margin>=0))
        rows[key]=dict(label=label,complete=stop==900,step=mark,conflict=cells[key]['P']['wrong'] is True,
            joint=c['prediction'][2]['label'],W=W,margin=margin,stable=stable,terms=terms,override=changed,**marks)
    assert cursor==len(values)==52641 and len(rows)==192 and close<1e-10
    compare(rows,d['rows']);summary={}
    for tag in ['all','conflict17','TP','FN','TN','censored']:
        keys=[k for k,v in rows.items() if tag in ['all',v['label']] or (tag=='conflict17' and v['conflict'])]
        q={'n':len(keys),'complete':0,'override':0,'stable':0,'D':None,'normal_error':None,'override_error':None}
        for k in keys:
            w=rows[k];q['complete']+=int(w['complete']);q['override']+=w['override'];q['stable']+=int(bool(w['stable']))
            for field in ['D','normal_error','override_error']:
                rec=w[field]
                if rec and (q[field] is None or rec[0]>q[field][0]):q[field]=[rec[0],k,rec[1]]
        summary[tag]=q
    compare(summary,d['summary'])
    missed=[z['terms'] for z in rows.values() if z['label']=='FN']
    assert sum(z['terms'] is not None for z in rows.values())==111 and len(missed)==19
    stats=[[min(v),median(v),max(v)] for v in zip(*missed)]
    dominant=sum(a>0 and a-abs(b)>abs(c) for a,b,c in missed)
    compare(stats,d['terms_stats']);compare(dominant,d['dominant']);compare(close,d['closure'])
    assert x.read(O/'SCALE_AUDIT_START.json')['source']==x.sha(O/'SCALE.json')
    x.write(O/'SCALE_INDEPENDENT.json',dict(source=x.sha(O/'SCALE.json'),start=x.sha(O/'SCALE_AUDIT_START.json'),
        status='PASS_ARITHMETIC',rows=len(rows),ticks_read=cursor,events=111,summary=summary,terms_stats=stats,dominant=dominant,
        exact=checks,floats=fp,error=error,closure=close,resources=g.stats(),**x.identity(),**BASE))
    print('PASS',error,checks,fp,close)
if __name__=='__main__':run(audit)
