"""Pair diagnostics. No new predictions or threshold changes."""
from t1168_io import *
from t1168_compare import compare
from statistics import mean
import math
def err(v):
    return dict(mae=mean(map(abs,v)),rmse=math.sqrt(mean(x*x for x in v)))
def sgn(x):return int(x>1e-10)-int(x< -1e-10)
def run():
    out=start('RESULT')
    f,stat=compare(out,'INDEPENDENT','MAIN')
    for route,file in [('INDEPENDENT','COLD_FORECAST'),('MAIN','CUDA_FORECAST')]:
        a=load(out/(route+'.json'))
        p=out/(file+'.json')
        assert sha(p)==a['forecast'] and load(p)['pred']==a['findings']['pred']
    pairs=f['pairs']
    assert len(pairs)==858 and len(f['pred'])==572
    assert all(s[0] and list(map(sgn,d))==s for n,l,s,d,p in pairs.values())
    def group(keys):
        z=[pairs[k] for k in keys]
        if not z:return dict(n=0)
        good=lambda i,j:sum(s[i]*s[j]>0 for _,_,s,_,_ in z)
        r=dict(n=len(z),old=good(0,1),new=good(0,2),required=math.ceil(.95*len(z)),
             recovered=sum(s[0]!=s[1] and s[0]==s[2] for _,_,s,_,_ in z),
             lost=sum(s[0]==s[1] and s[0]!=s[2] for _,_,s,_,_ in z),
             correct_progress_old=good(3,4),correct_progress_new=good(3,5),
             progress_ties=sum(s[3]==0 for _,_,s,_,_ in z),predicted_total_ties=sum(s[2]==0 for _,_,s,_,_ in z))
        for nm,u,v in [('P_old',3,4),('P_new',3,5),('Q_old',0,1),('Q_new',0,2)]:
            r[nm]=err([d[v]-d[u] for _,_,_,d,_ in z])
        if all(row[4] for row in z):
            for nm,j in [('intervention',0),('continuation',2)]:
                r[nm]=dict(**err([p[j+1]-p[j] for _,_,_,_,p in z]),
                           correct=sum(sgn(p[j])*sgn(p[j+1])>0 for _,_,_,_,p in z))
        return r
    steer=[k for k,v in pairs.items() if v[4]]
    assert len(steer)==286
    by=dict(all=group(pairs),steer=group(steer),drive=group([k for k in pairs if k.endswith(('02','13'))]),
            diagonal=group([k for k in pairs if k.endswith(('03','12'))]))
    for tag in ('V0','V1','V2'):
        by['steer_'+tag]=group([k for k in steer if '-'+tag+':' in k])
    for tag,b in [('same',True),('different',False)]:
        by['duration_'+tag]=group([k for k in steer if (len(set(pairs[k][1]))==1)==b])
    speed={}
    for variant in ['V1','V2']:
        for rev in [False,True]:
            z=[]
            for k,v in pairs.items():
                if '-'+variant+':' not in k:continue
                base=pairs[k.replace('-'+variant+':','-V0:')][2]
                if (base[0]!=v[2][0])==rev:z.append([base,v[2]])
            speed[variant+('_reverse' if rev else '_same')]=dict(n=len(z),
                old=sum(a[0]==a[1] and b[0]==b[1] for a,b in z),
                new=sum(a[0]==a[2] and b[0]==b[2] for a,b in z))
    twins=[(pairs[k][2],pairs[k[:-2]+'23'][2]) for k in steer if k.endswith('01')]
    flip=[(a,b) for a,b in twins if a[0]!=b[0]]
    inter=dict(groups=len(twins),true_reversals=len(flip),
        old_both=sum(a[0]==a[1] and b[0]==b[1] for a,b in flip),
        new_both=sum(a[0]==a[2] and b[0]==b[2] for a,b in flip),
        new_spurious=sum(a[2]*b[2]<0 and a[0]==b[0] for a,b in twins))
    s=by['steer']
    assert [s['old'],by['all']['old'],by['drive']['old'],by['diagonal']['old']]==[195,752,282,275]
    assert len(flip)==23 and s['old']+s['recovered']-s['lost']==s['new']
    gates=dict(steer=s['new']>=272,total=by['all']['new']>=816,
               progress_sign=s['correct_progress_new']>s['correct_progress_old'],
               progress_error=all(s['P_new'][q]<s['P_old'][q] for q in ['mae','rmse']),
               drive=by['drive']['new']>=282,diagonal=by['diagonal']['new']>=275,
               both=all(q['n'] and q['n']==q['new'] for q in speed.values()))
    h=[f['pred'][n][1]-steps for n,steps in {n:j for ns,js,_,_,_ in pairs.values() for n,j in zip(ns,js)}.items()]
    changed={tag:[k for k in steer if (pairs[k][2][0]==pairs[k][2][1],pairs[k][2][0]==pairs[k][2][2])==key]
             for tag,key in [('recovered',(False,True)),('lost',(True,False)),('still_wrong',(False,False))]}
    finish(out,'RESULT','TRANSFER_AUDITED_ACTOR_NO_GO',comparison=stat,groups=by,speed=speed,interaction=inter,
         checks=gates,passes_probe=all(gates.values()),changed=changed,ref_max_step_m=f['bound'],
         horizon=dict(n=len(h),exact=h.count(0),max_abs_steps=max(map(abs,h)),**err(h)),
         train_only=True,training_authorized=False,unseen_layouts='NOT_TESTED',direction='UNRESOLVED',
         original_q_unchanged=True,gradient='NOT_TESTED',development_decoded=0)
if __name__=='__main__':run()
