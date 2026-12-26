"""Post hoc arithmetic. No coordinate computation, data collection or policy query."""
import sys
from pathlib import Path
from collections import Counter
import numpy as np
from t1134_io import x,O,E,D,T,REG,run,rel,BASE,retired,check,verify
PLAN=O/'SCALE_PLAN.json'
def plan(g,stack):
    assert not list(O.glob('SCALE*'))
    v=x.read(O/'INDEPENDENT.json');retired(v)
    assert v['status']=='PASS_RECONSTRUCTION' and v['gates']['F']=={'first':True,'ticks':True}
    for k,n in [('steps','STEPS.npy'),('cases','CASES.json'),('result','RESULT.json'),('reg','REGISTRATION.json')]:
        assert v[k]==x.sha(O/n)
    pri={s[66:]:s[:64] for s in (T/'SHA256.txt').read_text().splitlines()}
    files=[*O.iterdir(),E/'t1134_io.py',D/'T1134_SCALE_NOTE.md',Path(__file__).resolve(),E/'t1134_scale_audit.py',
           E/'t1091_r1_exporter.py',T/'WHEEL_CASES.json',T/'WHEEL_INDEPENDENT.json',T/'CASES.json',T/'SHA256.txt',D/'T1131_WHEEL_NOTE.md']
    pins={rel(p):x.sha(p) for p in files}
    for name,h in pins.items():
        if name in pri:assert h==pri[name]
        if name in x.read(REG)['pins']:assert h==x.read(REG)['pins'][name]
    assert x.read(T/'WHEEL_INDEPENDENT.json')['rows']==x.sha(T/'WHEEL_CASES.json')
    x.write(PLAN,dict(pins=pins,posthoc=True,seconds=120,episodes=192,steps=52641,targets=111,
       resources=g.stats(),**x.identity(),**BASE))
    print('scale plan',x.sha(PLAN))
def count(g,stack):
    d=x.read(PLAN);retired(d);verify(d['pins'],g)
    assert not (O/'SCALE_START.json').exists()
    x.write(O/'SCALE_START.json',dict(plan=x.sha(PLAN),**BASE,**x.identity()))
    m=np.load(O/'STEPS.npy',allow_pickle=False)
    cases=x.read(O/'CASES.json');w=x.read(T/'WHEEL_CASES.json');prior=x.read(T/'CASES.json')
    rows={};cursor=0;closure=0.
    for k,r in sorted(cases.items()):
        check(g)
        assert r['start']==cursor
        a=m[cursor:cursor+r['length']];cursor+=len(a)
        p=a[:,5:8].min(1);f=a[:,10:13].min(1)
        shift=abs(p-f);residual=abs(f-a[:,2]);zeroed=a[:,1]!=a[:,2]
        assert np.all(a[zeroed,1]==0) and np.array_equal(a[:,0],np.arange(601,r['end']+1))
        def maximum(v):
            if not len(v):return None
            j=int(np.argmax(v));return [float(v[j]),601+j]
        def masked(mask):
            return maximum(np.where(mask,residual,-1.)) if mask.any() else None
        W=w[k]['minimum'];D=float(shift.max());lab=w[k]['rear']['after']
        assert lab==r['label'] and w[k]['rear']['actual']==r['truth']
        safe=None if lab=='censored' else (W+D<.05 if lab=='TP' else W-D>=.05)
        triple=None
        if r['truth']:
            j=r['truth']-601;E=w[k]['at_event'];S=a[j,2]
            triple=[float(E-p[j]),float(p[j]-f[j]),float(f[j]-S)]
            closure=max(closure,abs(sum(triple)-(E-S)))
        rows[k]=dict(label=lab,conflict=r['subset']=='conflict17',complete=len(a)==300,step=r['truth'],
           joint=prior[k]['prediction'][2]['label'],W=W,D=maximum(shift),margin=W-D-.05,
           stable=safe,terms=triple,override=int(zeroed.sum()),normal_error=masked(~zeroed),override_error=masked(zeroed))
    assert cursor==52641 and len(rows)==192 and closure<1e-10
    summary={}
    for key in ['TP','FN','TN','censored','conflict17','all']:
        v={k:u for k,u in rows.items() if u['label']==key or key=='all' or (key=='conflict17' and u['conflict'])}
        def high(field):
            options=[(u[field][0],k,u[field][1]) for k,u in v.items() if u[field] is not None]
            return list(max(options,key=lambda t:t[0])) if options else None
        summary[key]=dict(n=len(v),complete=sum(u['complete'] for u in v.values()),stable=sum(u['stable'] is True for u in v.values()),
          override=sum(u['override'] for u in v.values()),D=high('D'),normal_error=high('normal_error'),override_error=high('override_error'))
    fn=[v for v in rows.values() if v['label']=='FN']
    assert len(fn)==19 and sum(z['terms'] is not None for z in rows.values())==111
    comp=np.array([v['terms'] for v in fn])
    dominant=int(np.sum(comp[:,0]>np.abs(comp[:,1:]).sum(1)))
    stats=np.stack([comp.min(0),np.median(comp,axis=0),comp.max(0)],1).tolist()
    x.write(O/'SCALE.json',dict(plan=x.sha(PLAN),start=x.sha(O/'SCALE_START.json'),summary=summary,rows=rows,
        dominant=dominant,terms_stats=stats,closure=float(closure),resources=g.stats(),**BASE,**x.identity()))
    print(summary,stats,dominant)
if __name__=='__main__':run({'plan':plan,'count':count}[sys.argv[1]])
