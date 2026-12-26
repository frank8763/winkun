"""Separate post hoc check. Reconstruct retained components from archived T1137 sums."""
import math,time
import numpy as np
from t1141_io import x,H,O,BASE,run,retired,verify,get,check
def close(l,r):
    if isinstance(l,dict):
        assert set(l)==set(r),set(l)^set(r)
        return max([close(l[j],r[j]) for j in l]+[0.])
    if isinstance(l,list):
        assert len(l)==len(r)
        return max([close(a,b) for a,b in zip(l,r)]+[0.])
    if isinstance(l,float):
        assert abs(l-r)<=1e-8,(l,r)
        return abs(l-r)
    assert type(l)==type(r) and l==r,(l,r)
    return 0.
def polarity(v):return 0 if abs(v)<=1e-10 else (1 if v>0 else -1)
def group(rows):
    out={'n':len(rows)}
    for z in rows:
        def count(k):out[k]=out.get(k,0)+1
        if z['direction']==0:
            count('control');count('kept' if polarity(z['G'])==polarity(z['D']) else 'flip')
        else:
            count('event')
            for v in ('G','D'):count(v+str(polarity(z[v])*z['direction']))
        if z['margin'] is None:continue
        count('equal_length')
        if z['margin']==0:count('tied_margin')
        else:
            for v in ('G','D'):count('margin_'+v+str(polarity(z[v])*z['margin']))
    return out
def audit(g,stack):
    for key in ['COMPONENT_PLAN','COMPONENT_START','COMPONENTS']:retired(get(key))
    verify(get('COMPONENT_PLAN')['pins'],g);check(g)
    x.write(O/'COMPONENT_AUDIT_START.json',dict(plan=x.sha(O/'COMPONENT_PLAN.json'),source=x.sha(O/'COMPONENTS.json'),**BASE,**x.identity()))
    old=x.read(H/'analysis/CASES.json');cards=get('CASES');proof={};table={};no=complete=0
    for name,z in cards.items():
        c=z['four'];front=c['F'];legs=[old[name+':'+b][k] for b in 'LR' for k in ['original','hold']]
        if all(not a['full'] for a in legs) and not c['J']['n']:
            no+=1;complete+=int(all(v['steps']==1800 for v in legs))
        first=min([v for a in legs for v in a['first'] if v]+[1801])
        row=old[name+':L'];key=row['width']+'_'+('rear' if row['natural']['contact']==['real_circle_obs_1'] else 'other')
        proof[name]=dict(at=front['at'],F=front['first'],J=c['J']['first'],earliest=None if first==1801 else first,
            end=min(a['steps'] for a in legs),mm=max(50.-max(pair[0] for pair in front['gaps_mm']),0.),stratum=key)
    for k,case in old.items():
        b=case['original'];h=case['hold'];block=case['delta'];d=cards[k[:-2]][k[-1]];bins=d['bins']
        extra=block['tail_terms'][6];G=math.fsum(h['terms'])-math.fsum(b['terms'])
        nonP=math.fsum(v-u for i,(u,v) in enumerate(zip(b['terms'],h['terms'])) if i!=6)
        retained=math.fsum(bins[w][2] for w in ('front','rear','both','pre'))
        D=nonP+retained;rec=block['common_terms'][6]-retained
        A=int(b['full'])-int(bool(b['contact']));B=int(h['full'])-int(bool(h['contact']))
        order=polarity(B-A)
        if bool(b['contact'])!=bool(h['contact']):tag='contact'
        elif A!=B:tag='pass'
        else:tag={1:'both_pass',0:'both_breach',-1:'both_contact'}[A]
        margin=None
        if A==B and A>=0:
            assert b['complete_clean'] and h['complete_clean']
            margin=polarity(min(h['mm'])-min(b['mm']))
        table[k]=dict(G=G,D=D,recovered=rec,extra=extra,direction=order,margin=margin,tag=tag)
    groups={'all':list(table.values())}
    for k,v in table.items():
        labels=[v['tag'],k[-3],k[6:11],k.split('_')[0][-2:],('control','event')[v['direction']!=0]]
        for tag in labels:groups.setdefault(tag,[]).append(v)
    stats={}
    for groupname in ('all','narrow','wide','narrow_rear','narrow_other','wide_rear','wide_other'):
        pts=[p for p in proof.values() if p['F']!=None and groupname in ('all',p['stratum'],p['stratum'].split('_')[0])]
        if pts:stats[groupname]={s:np.percentile([q[s] for q in pts],[0,50,100]).tolist() for s in ('earliest','F','end','mm')}
    low={k:min(v[k]*v['direction'] for v in groups['event']) for k in ['G','D']}
    ok=low['D']>1e-10;keep=all(polarity(v['G'])==polarity(v['D']) for v in groups['control'])
    out=dict(profiles={k:group(rows) for k,rows in groups.items()},ranges=stats,complete_no_J=complete,no_J_no_pass=no,low=low,
        explanation=ok,preserves=ok and keep)
    a=get('COMPONENTS')
    error=max(close(table,a['rows']),close(proof,a['margins']),close(out,a['summary']))
    check(g);assert time.monotonic()-g.start<120
    x.write(O/'COMPONENT_INDEPENDENT.json',dict(status='PASS_ALGEBRA',pairs=len(table),summary=out,error=error,
        cards=len(proof),start=x.sha(O/'COMPONENT_AUDIT_START.json'),resources=g.stats(),**BASE,**x.identity()))
    print('checked',error,low,len(table),out['preserves'])
if __name__=='__main__':run(audit)
