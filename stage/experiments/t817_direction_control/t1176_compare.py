"""Check both unmodified forecasts, then attribute signed errors at the physical clock."""
from t1168_io import *
from t1168_compare import compare
import math,statistics
def run():
    out=start('RESULT')
    f,stat=compare(out,'INDEPENDENT','MAIN')
    for role,fn in [('MAIN','CUDA_FORECAST'),('INDEPENDENT','COLD_FORECAST')]:
        raw=load(out/(role+'.json'))
        p=out/(fn+'.json')
        assert sha(p)==raw['forecast'] and load(p)==raw['findings']['pred']
    a=f['events'];pred=f['pred']
    assert len(a)==572 and a.keys()==pred.keys()
    groups={s:[k for k,(n,v,*_) in a.items() if v==r and (n==300)==full]
            for s,r,full in [('full_rear','rear',True),('full_none','none',True),
               ('early_rear','rear',False),('early_front','front',False)]}
    assert [len(g) for g in groups.values()]==[5,379,144,44]
    by={}; bad={};tails={}
    cases={};mismatch=0
    for idx,method in enumerate(['D','Y','Z']):
        info={};errors={}
        for tag,g in groups.items():
            nmiss=0;exact=0;ontime=0;role_ok=0;wrong=[]
            for k in g:
                n,truth,y,z,err,tail=a[k]
                guess=[pred[k][2],y,z][idx]
                if not guess:nmiss+=1;wrong.append(k);continue
                hits,margins,who,step=guess
                assert all((h>0)==(d<=0) for h,d in zip(hits,margins))
                assert all(0<=h<=(300 if idx==0 else n) for h in hits)
                if (who!='none')!=(min(margins)<=0):mismatch+=1
                same=who==truth
                role_ok+=same
                good=same and (truth=='none' or n-step in [0,1])
                ontime+=good
                exact+=same and (truth=='none' or n==step)
                if not good:wrong.append(k)
                if tag=='full_none' and who!='none':cases[k]=a[k]
            info[tag]=dict(n=len(g),missing=nmiss,correct_role=role_ok,timely=ontime,exact=exact)
            errors[tag]=wrong
        by[method]=info;bad[method]=errors
    for k,(n,truth,y,z,e,h) in a.items():
        if not e:continue
        d1,d2,d3=[w[-1] for w in h]
        terms=[[x-y0,y0-z0,z0] for x,y0,z0 in zip(d1,d2,d3)]
        assert max(abs(sum(v)-b) for v,b in zip(terms,d1))<1e-9
        if k in groups['full_rear']:tails[k]=dict(prediction=pred[k],attribution=terms,event=a[k])
    def summary(z):
        if not z:return dict(n=0)
        return dict(n=len(z),max=max(z),median=statistics.median(z),rmse=math.sqrt(statistics.mean(v*v for v in z)))
    motion={tag:[summary([a[k][4][j] for k in g if a[k][4]]) for j in (0,1)]
            for tag,g in {**groups,'all':list(a)}.items()}
    missing=[k for k in a if not pred[k][2]]
    passed=not missing and mismatch==0 and not any(bad['D'].values())
    finish(out,'RESULT','AUDITED_GOAL_REFERENCE_ACTOR_NO_GO',comparison=stat,methods=by,missing=missing,
          mismatch=mismatch,passes_probe=passed,failed_timings_or_roles=bad,full_rear_cases=tails,
          false_alarms_any_method=cases,position_error_m=motion,train_only=True,development_decoded=0,
          training_authorized=False,original_model_unchanged=True,probability='NOT_ESTIMATED',
          clearance50='NOT_AUTHORIZED',gradient='NOT_TESTED',direction='UNRESOLVED')
if __name__=='__main__':run()
