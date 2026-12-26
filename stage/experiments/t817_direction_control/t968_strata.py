"""After the primary analysis: describe clearance margins without changing the registered cutoff."""
from t968_report import R,D,raw,out,read,write,cal,fixed,fcntl,ARMS
from collections import Counter
def strata():
    s=read(out/'CHECK.json');p=read(raw/'predict/RESULT.json')
    labels=read(raw/'score/RESULT.json')['analysis']['pairs']
    rows=s['rows'];groups={};by_action={};discarded=[];bad=[];flips=[]
    for i,r in enumerate(rows):
        k=r['key'];name=r['layout']+('_'+k[-1] if r['layout']=='flank' else '')
        y=r['margin'];v=max(y);z=p['details']['history']['pred'][i]
        before=any(t>=.05 and q>=.05 for t,q in zip(y,z))
        after=any(t>=.05 and q>=.05 for t,q in zip(y,p['details']['history_cal']['pred'][i]))
        assert not after or before
        feasible=v>=.05
        g=groups.setdefault(name,dict(count=0,prefix_below=0,feasible=0,raw=0,kept=0,actual_best_cm=[],predicted_best_cm=[]))
        g['count']+=1;g['feasible']+=feasible;g['raw']+=before;g['kept']+=after;g['prefix_below']+=r['prefix']<.05
        if feasible:g['actual_best_cm'].append(100*v);g['predicted_best_cm'].append(100*max(z))
        if before and not after:discarded.append(dict(key=k,best_cm=v*100,spare_below_offset=v<.05+p['calibration']['history']['cut_m']))
        for j,(t,q) in enumerate(zip(y,z)):
            if t<.05<=q:bad.append(dict(key=k,arm=ARMS[j],measured_cm=100*t,model_cm=100*q))
        if k.endswith('a') and labels[k[:4]]['opposite']:
            flips.append([k[:4],r['layout'],r['prefix']<.05,rows[i+1]['prefix']<.05,labels[k[:4]]['during']])
        for j,q in enumerate(p['details']['history_cal']['pred'][i]):
            if q>=.05:by_action[ARMS[j]]=by_action.get(ARMS[j],0)+1
    assert sum(g['kept'] for g in groups.values())==p['metrics']['history_cal']['retained']
    assert sum(g['raw'] for g in groups.values())==p['metrics']['history']['retained']
    rank=sorted((v,i+64) for i,v in enumerate(p['calibration']['history']['scores']))
    assert rank[29][0]==p['calibration']['history']['cut_m']
    return dict(post_registration=True,no_refitting=True,groups=groups,actions_passed=by_action,dropped=discarded,
        near_limit=sum(r['spare_below_offset'] for r in discarded),original_errors=bad,opposite_pairs=flips,
        largest_calibration_residuals=[dict(pair=f'P{i:03d}',max_overestimate_cm=100*x) for x,i in rank[-3:]])
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cal.resource()
        s=strata();write(out/'STRATA.json',s)
        print(s['actions_passed'],s['near_limit'],s['original_errors'],s['largest_calibration_residuals'])
        print(Counter(tuple(z[1:]) for z in s['opposite_pairs']))
