"""CUDA-labelled second view of the immutable archive. No predictions or forecasts."""
from t1200s_io import *
import numpy as np
def sg(x):return 1 if x>1e-10 else -1 if x< -1e-10 else 0
def score_rows(groups,tab,post):
    out={}
    for name,ls in groups.items():
        oldbad=[];bad=[]
        for k in ls:
            r=tab[k];oldv=r['post'][0] if post else r['old'][4];newv=r['post'][1] if post else r['new'][4]
            if sg(oldv)*sg(r['G'])!=1:oldbad.append(k)
            if sg(newv)*sg(r['G'])!=1:bad.append(k)
        out[name]=dict(n=len(ls),old=len(ls)-len(oldbad),new=len(ls)-len(bad),
          fixed=sorted(set(oldbad)-set(bad)),lost=sorted(set(bad)-set(oldbad)),wrong=sorted(bad))
    return out
def run():
    out=start('MAIN')
    a,p,i,b,g,h,view=opened(out,'MAIN')
    steer=sorted(g['groups']['all']);total=sorted(p)
    groups=dict(g['groups']);groups.update(total=total,steer=steer,
       drive=sorted(k for k in total if k.endswith(('02','13'))),
       diagonal=sorted(k for k in total if k.endswith(('03','12'))),
       seven=sorted(g['seven']),other=sorted(set(steer)-set(g['seven'])))
    prior=load(Y/'RESULT.json')['summary']['groups']
    groups['correct248']=sorted(set(steer)-set(prior['all']['wrong']))
    groups['recover35']=sorted(prior['recover35']['wrong'])
    groups['remain3']=sorted(prior['remain3']['wrong'])
    allset=set(steer)
    for k,v in groups.items():
        roster(v, set(total) if k in ('total','drive','diagonal') else allset)
    pt={k:dict(v,key=k) for k,v in p.items()}
    score=score_rows(groups,pt,False);postscore=score_rows(groups,pt,True)
    def risk(name):
        sub={n:r for n,r in a.items() if name=='all' or r['actual']==name or (name=='last_rear' and r['actual']=='rear' and r['T']==400)}
        oldbad=set();newbad=set()
        for n,r in sub.items():
            if r['event'][0]!=[r['actual'],r['target']]:oldbad.add(n)
            if r['event'][7]!=[r['actual'],r['target']]:newbad.add(n)
        return dict(n=len(sub),old=len(sub)-len(oldbad),new=len(sub)-len(newbad),fixed=sorted(oldbad-newbad),
          lost=sorted(newbad-oldbad),wrong=sorted(newbad),late=sorted(n for n,r in sub.items() if r['event'][7][1]>r['T']))
    risks={k:risk(k) for k in ['all','front','rear','last_rear','none']}
    rear=[n for n,r in a.items() if r['actual']=='rear' and r['T']==400];none=[n for n,r in a.items() if r['actual']=='none'];rank={}
    for field,idx in [('last',2),('minimum',3)]:
        rank[field]={}
        for side,j in [('old',0),('new',7)]:
            bad={}
            for q in rear:
                for n in none:
                    d=a[q]['edge'][j][idx]-a[n]['edge'][j][idx]
                    if d>=-1e-10:bad[q+'|'+n]=d
            rank[field][side]=dict(n=len(bad),ties=sum(abs(v)<=1e-10 for v in bad.values()),bad=bad)
    flips=sorted(k for k,v in i.items() if sg(p[k+':01']['G'])*sg(p[k+':23']['G'])<0)
    key='T1097-F0062-V1:31'
    result=dict(source='second archive roster and signed scalar audit',valid_for_gates=False,archive_only=True,
      arms=a,pairs=p,inter=i,membership=groups,risks=risks,rank=rank,scores=score,post_scores=postscore,flips=flips,
      q_interaction=dict(old_correct=sum(sg(v['G'])*sg(v['old'][4])==1 for v in i.values()),
                         new_correct=sum(sg(v['G'])*sg(v['new'][4])==1 for v in i.values())),
      focus={k:p[k] for k in sorted(set(groups['seven']+groups['recover35']+groups['remain3'])) if k in p},
      summary=dict(arm_old_correct=risks['all']['old'],arm_new_correct=risks['all']['new'],
        pair_old=score['total']['old'],pair_new=score['total']['new'],steer_old=score['steer']['old'],steer_new=score['steer']['new'],
        drive_old=score['drive']['old'],drive_new=score['drive']['new'],diagonal_old=score['diagonal']['old'],diagonal_new=score['diagonal']['new'],
        focus_new=score['focus']['new'],seven_new=score['seven']['new'],no_new_loss=not score['total']['lost'],
        rank_bad={k:{x:len(y['bad']) for x,y in v.items()} for k,v in rank.items()},
        F0062_V1_31={s:p[key+':'+s] for s in ('01','23')}|{'inter':i[key]},
        F0035={s:p['T1097-F0035-V0:0:'+s] for s in ('01','23')}))
    done(out,'MAIN',result)
if __name__=='__main__':run()
