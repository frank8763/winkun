"""Validate the sealed paired diagnosis. Do not substitute aligned outcomes in predictions."""
from t1178_control import *
from t1165_compare import match
import math

def run():
    out=start('RESULT');a=load(out/'INDEPENDENT.json');b=load(out/'MAIN.json')
    assert a['read_main'] is False and a['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
    stat=dict(numeric=0,exact=0,max_error=0.,independent=sha(out/'INDEPENDENT.json'),main=sha(out/'MAIN.json'))
    match(a['findings'],b['findings'],stat)
    data=b['findings'];prior=load(R/'t1182_visible_score/RESULT.json')
    assert prior['eligibility']['Q'] is False
    old=data['old'];new=data['new']
    assert sorted(new['arms'])==sorted(old['arms']) and new['true']==old['true']
    assert set(new['wrong'])-set(old['wrong'])==set(prior['transition']['Q']['lost'])
    assert set(old['wrong'])-set(new['wrong'])==set(prior['transition']['Q']['recovered'])
    assert len(new['wrong'])==39 and len(old['wrong'])==47 and len(new['false'])==18
    assert len(new['miss'])==13 and len(new['true'])==23
    summary={}
    for k,v in data.items():
        sig='after' if k=='new' else 'before'
        assert abs(v['sets']['all'][2][0]-prior['transition']['C'][sig]['rmse'])<1e-9
        assert len(v['arms'])==572 and len(v['pairs'])==286 and len(v['inter'])==143
        for item in [*v['pairs'].values(),*v['inter'].values()]:
            y,z,h,c,d,o,e=item
            assert abs(c+d-e)<1e-9 and abs(z-y-h-c-d-o)<1e-9
        for i,j in [('both_exact','either_off'),('exact','timing')]:
            x,y,z=[v['sets'][name] for name in (i,j,'all')]
            assert x[0]+y[0]==z[0] and all(abs(t+u-w)<1e-9 for t,u,w in zip(x[1],y[1],z[1]))
        summary[k]={s:v[s] for s in ('blocks','sets','wrong','shift','miss','false','true')}
    def tops(f):
        def change(k):
            v=f['old']['pairs'][k];w=f['new']['pairs'][k]
            return w[6]*w[6]-v[6]*v[6]
        ks=sorted(f['new']['pairs'],key=lambda k:(change(k),k))
        return dict(largest_increase=[[k,change(k)] for k in ks[-5:][::-1]],
                    largest_decrease=[[k,change(k)] for k in ks[:5]])
    rank=tops(data)
    check=tops(a['findings'])
    assert all([k for k,_ in rank[t]]==[k for k,_ in check[t]] for t in rank)
    rear={}
    for n,b1 in new['arms'].items():
        b0=old['arms'][n]
        assert b1[0]==b0[0] and b1[10]==b0[10] and b1[6:8]==b0[6:8]
        if (b1[0]==400 and b1[10]=='rear') or (b1[10]=='none' and (b0[-1] or b1[-1])):
            rear[n]=[b0[5],b1[5],b1[6],b1[7],b0[8],b1[8],b1[9],b0[11],b1[11]]
    assert len(rear)==7
    change={k:[x-y for x,y in zip(new['sets'][k][1],old['sets'][k][1])] for k in ('both_exact','either_off','all')}
    finish(out,'RESULT','POSTHOC_DECOMPOSITION_ACTOR_NO_GO',comparison=stat,summary=summary,rear=rear,
           changes=change,extremes=rank,physics=0,policy_queries=0,train_only=True,training_authorized=False,
           new_forecasts=0,original_score_unchanged=True,development_decoded=0)
if __name__=='__main__':run()
