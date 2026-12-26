"""CPU descriptive audit of the frozen T1200 archive."""
from t1200s_io import *
def sg(x):return 1 if x>1e-10 else -1 if x< -1e-10 else 0
def pair_score(keys,tab,post=False):
    out={}
    for name,ls in keys.items():
        rows=[tab[k] for k in ls]
        def good(r):
            v=r['post'][1] if post else r['new'][4]
            return sg(v)*sg(r['G'])==1
        def oldgood(r):
            v=r['post'][0] if post else r['old'][4]
            return sg(v)*sg(r['G'])==1
        bad=[r['key'] for r in rows if not good(r)]
        oldbad=[r['key'] for r in rows if not oldgood(r)]
        out[name]=dict(n=len(rows),old=len(rows)-len(oldbad),new=len(rows)-len(bad),
                       fixed=sorted(set(oldbad)-set(bad)),lost=sorted(set(bad)-set(oldbad)),wrong=sorted(bad))
    return out
def audit(a,pairs,inter,b,g,h,post,source):
    allsteer=sorted(g['groups']['all'])
    total=sorted(pairs)
    groups=dict(g['groups'])
    groups.update(total=total,drive=sorted(k for k in total if k.endswith(('02','13'))),
                  diagonal=sorted(k for k in total if k.endswith(('03','12'))),
                  seven=sorted(g['seven']),other=sorted(set(allsteer)-set(g['seven'])))
    # Lists carried in the parent result are dict summaries. Reconstruct only by frozen prior wrong sets.
    pr=load(Y/'RESULT.json')['summary']['groups']
    wrong=set(pr['all']['wrong']); groups['correct248']=sorted(set(allsteer)-wrong)
    groups['recover35']=sorted(pr['recover35']['wrong'])
    groups['remain3']=sorted(pr['remain3']['wrong'])
    groups['all']=allsteer
    groups['steer']=allsteer
    for k,ls in groups.items():roster(ls,set(allsteer if k in ('all','steer') else (total if k in ('total','drive','diagonal') else allsteer)))
    ptab={k:dict(v,key=k) for k,v in pairs.items()}
    itab={k:dict(v,key=k) for k,v in inter.items()}
    score=pair_score(groups,ptab,post=False)
    postscore=pair_score(groups,ptab,post=True)
    def risk(group):
        sub={n:r for n,r in a.items() if group=='all' or r['actual']==group or (group=='last_rear' and r['actual']=='rear' and r['T']==400)}
        def ok(r,j):return r['event'][j]==[r['actual'],r['target']]
        oldbad={n for n,r in sub.items() if not ok(r,0)};newbad={n for n,r in sub.items() if not ok(r,7)}
        return dict(n=len(sub),old=len(sub)-len(oldbad),new=len(sub)-len(newbad),
                    fixed=sorted(oldbad-newbad),lost=sorted(newbad-oldbad),wrong=sorted(newbad),
                    late=sorted(n for n,r in sub.items() if r['event'][7][1]>r['T']))
    risks={k:risk(k) for k in ['all','front','rear','last_rear','none']}
    rear=[n for n,r in a.items() if r['actual']=='rear' and r['T']==400];none=[n for n,r in a.items() if r['actual']=='none']
    rank={}
    for name,idx in [('last',2),('minimum',3)]:
        rank[name]={}
        for side,j in [('old',0),('new',7)]:
            bad={p+'|'+n:a[p]['edge'][j][2]-a[n]['edge'][j][2] for p in rear for n in none if a[p]['edge'][j][2]-a[n]['edge'][j][2]>=-1e-10}
            rank[name][side]=dict(n=len(bad),ties=sum(abs(v)<=1e-10 for v in bad.values()),bad=bad)
    flips=sorted(k for k in inter if sg(pairs[k+':01']['G'])*sg(pairs[k+':23']['G'])<0)
    qinter=dict(old_correct=sum(sg(v['G'])*sg(v['old'][4])==1 for v in inter.values()),new_correct=sum(sg(v['G'])*sg(v['new'][4])==1 for v in inter.values()))
    focus=[k for k in groups['seven']+groups['recover35']+groups['remain3'] if k in pairs]
    focus_diag={k:pairs[k] for k in sorted(set(focus))}
    bkey='T1097-F0062-V1:31'
    result=dict(source='archive roster and signed scalar audit',valid_for_gates=False,archive_only=True,arms=a,pairs=pairs,inter=inter,
        membership=groups,risks=risks,rank=rank,scores=score,post_scores=postscore,flips=flips,
        q_interaction=qinter,focus=focus_diag,summary=dict(
          arm_old_correct=risks['all']['old'],arm_new_correct=risks['all']['new'],
          pair_old=score['total']['old'],pair_new=score['total']['new'],
          steer_old=score['steer']['old'],steer_new=score['steer']['new'],
          drive_old=score['drive']['old'],drive_new=score['drive']['new'],
          diagonal_old=score['diagonal']['old'],diagonal_new=score['diagonal']['new'],
          focus_new=score['focus']['new'],seven_new=score['seven']['new'],
          no_new_loss=not score['total']['lost'],rank_bad={k:{x:len(y['bad']) for x,y in v.items()} for k,v in rank.items()},
          F0062_V1_31={s:pairs[bkey+':'+s] for s in ('01','23') }|{'inter':inter[bkey]},
          F0035={s:pairs['T1097-F0035-V0:0:'+s] for s in ('01','23')}))
    return result
def run():
    out=start('INDEPENDENT')
    a,p,i,b,g,h,view=opened(out,'INDEPENDENT')
    result=audit(a,p,i,b,g,h,False,'CPU roster and signed scalar audit')
    done(out,'INDEPENDENT',result)
if __name__=='__main__':run()
