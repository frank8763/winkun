"""Compute absolute deadline intervals from T1137 terminal summaries. Do not read the primary branch masks."""
import math
from collections import Counter,defaultdict
from t1139_io import x,O,H,get,verify,retired,run,BASE,check
def audit(g,stack):
    p=get('SUFFIX_PLAN');verify(p['pins'],g);retired(get('SUFFIX_START'))
    x.write(O/'SUFFIX_AUDIT_START.json',dict(source=x.sha(O/'SUFFIX.json'),index=x.sha(O/'SUFFIX_INDEX.json'),**x.identity(),**BASE))
    result=defaultdict(Counter);rows={};wrong=0
    for name,d in x.read(H/'analysis/CASES.json').items():
        check(g)
        for mode,br in [('hold','H'),('original','B')]:
            w=d[mode];n=w['steps'];j=min(filter(None,w['first']),default=0)
            c=n if w['contact'] else 0;start=6 if mode=='hold' else 5
            tag='absent' if not j else 'both' if w['first']==[j,j] else ['front','rear'][w['first'].index(j)]
            out=[]
            for t in range(500,n,100):
                def state(hit):
                    if hit and hit<=t:return 'P'
                    if hit and hit-t<=300:return '1'
                    if t+300<=n:return '0'
                    return '?'
                y=state(j);col=state(c)
                valid=not (br=='H' and t==500)
                out.append([t//100,valid,not j or j>t,n-t>=300,y,tag if y=='1' else None,j-t if y=='1' else None,col])
                if not valid:wrong+=1
            rows[name+'/'+br]=out
            for label,lo in [('target',start),('mixed',5),('common',6)]:
                counts=Counter(n=1);counts[tag]+=1
                for t in range(100*lo,min(n,j or n),100):
                    counts['risk_rows']+=1
                    if n-t>=300:counts['complete_rows']+=1
                    for prefix,event in [('J',j),('C',c)]:
                        val='1' if event and t<event<=t+300 else '0' if t+300<=n else '?'
                        counts[prefix+val]+=1
                if j:
                    t=max(lo,math.ceil(j/100)-3)*100
                    q='late' if t+100>j else 'partial' if t+300>n else 'full'
                    counts[q]+=1;counts[tag+'_'+q]+=1
                for l in (label,label+br):result[l].update(counts)
    src=get('SUFFIX');retired(src);idx=get('SUFFIX_INDEX')
    assert idx['columns']==['k','frozen_after','at_risk','complete','joint','cause','lead_steps','collision']
    assert rows==idx['rows'] and sum(map(len,rows.values()))==src['count']<=3328 and wrong==128
    assert dict(result)==src['stats'] and src['index']==x.sha(O/'SUFFIX_INDEX.json')
    a=result['target'];gate=a['full']==a['n']-a['absent'];assert gate==src['gate']
    assert result['common']['full']==get('INDEPENDENT')['profiles']['all']['6J_joint_full']
    assert result['mixed']['full']==get('INDEPENDENT')['profiles']['all']['5J_joint_full']
    assert all(sum(v.get(f,0) for f in ['J1','J0','J?'])==sum(v.get(f,0) for f in ['C1','C0','C?'])==v['risk_rows'] for v in result.values())
    x.write(O/'SUFFIX_INDEPENDENT.json',dict(status='PASS_ABSOLUTE_TIMES',start=x.sha(O/'SUFFIX_AUDIT_START.json'),count=src['count'],
        isolated=wrong,stats=result,gate=gate,resources=g.stats(),**x.identity(),**BASE))
    print(result['target'],gate)
if __name__=='__main__':run(audit)
