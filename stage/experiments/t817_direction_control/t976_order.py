"""Post hoc inequalities only. No threshold sweep, predictor fit or alternate decisions."""
import fcntl
import numpy as np
from t976_report import raw, out, R, read, write, cal, names


def audit():
    cal.guard()
    p=read(raw/'review/RESULT.json')
    report=read(out/'CHECK.json')
    if not p['fits']:return {'unavailable':p['reason']}
    y=np.array(p['truth'])[192:]
    safe=y>=.05
    keys=p['keys'][192:]
    flags=read(raw/'score/RESULT.json')['analysis']['labels']
    scores={k:np.array(p['models'][k]['predicted_segments'])[192:].min(2) for k in ('control','joint')}
    # Causal labels and sensors are not used here. This is an algebraic bound
    # on a given score ordering, with test outcomes visible to the auditor.
    effective={k:max(.05,float(p['calibration'][k]['threshold'])) for k in scores}
    maxima={k:float(z[~safe].max()) for k,z in scores.items()}
    local=[];groups={};miss_groups={}
    for i,key in enumerate(keys):
        cal.guard()
        if not safe[i].any():continue
        rec=dict(key=key,category=flags[key]['category'],layout=flags[key]['layout'],models={})
        for k,z in scores.items():
            sc=z[i]
            best=max(float(u) for u,b in zip(sc,safe[i]) if b)
            danger=max((float(u) for u,b in zip(sc,safe[i]) if not b),default=None)
            local_good=danger is None or best>danger
            above=best>maxima[k]
            if not local_good:
                reason='within_start'
            elif not above:
                reason='across_starts'
            elif best<.05:
                reason='below_floor'
            else:
                reason='above_both'
            cutoff=p['calibration'][k]['threshold']
            keep=best>=.05 and best>cutoff
            assert keep==p['details'][k]['kept'][i]
            admitted_bad=danger is not None and danger>=.05 and danger>cutoff
            assert admitted_bad==any(u and not b for u,b in zip(p['details'][k]['opened'][i],safe[i]))
            rec['models'][k]=dict(best_safe_m=best,worst_unsafe_m=danger,
                within_margin_m=best-danger if danger is not None else None,local_order_ok=local_good,
                separation_m=best-maxima[k],calibration_margin_m=best-effective[k],kept=keep,
                unsafe_also_admitted=admitted_bad,classification=reason)
        left,right=rec['models'].values()
        assert left['local_order_ok']==right['local_order_ok']
        if left['within_margin_m'] is not None:
            assert abs(left['within_margin_m']-right['within_margin_m'])<=1.e-10
        rec['shift_m']=right['best_safe_m']-left['best_safe_m']
        assert abs(rec['shift_m']-p['models']['joint']['shift_m'][192+i])<=1.e-10
        assert abs((right['calibration_margin_m']-left['calibration_margin_m'])-
                   (rec['shift_m']-effective['joint']+effective['control']))<=1e-10
        local.append(rec)
    for group in ['all','brake','drive','both','flank','cross_front','cross_back']:
        rows=[v for v in local if group in ('all',v['category'],v['layout'])]
        result={}
        for k in scores:
            cl=[v['models'][k] for v in rows]
            result[k]={s:sum(v['classification']==s for v in cl) for s in
                    ('within_start','across_starts','below_floor','above_both')}
            assert sum(result[k].values())==len(cl)
            assert result[k]['above_both']==p['groups'][k][group]['feasible']-(
                report['profiles'][k][group]['below_floor']+report['profiles'][k][group]['overlap'])
            result[k]['rejected_despite_separation']=sum(v['classification']=='above_both' and not v['kept'] for v in cl)
            result[k]['feasible_with_unsafe_release']=sum(v['unsafe_also_admitted'] for v in cl)
            result[k]['retained_without_unsafe_release']=sum(v['kept'] and not v['unsafe_also_admitted'] for v in cl)
        groups[group]=dict(n=len(rows),by_model=result)
    for tag in ['control_raw','joint_raw','control','joint']:
        mm=report['unsafe_releases'][tag]
        miss_groups[tag]=dict(unsafe_actions=len(mm),unique_starts=len({x['key'] for x in mm}),
            in_all_fail=sum(x['category']=='neither' for x in mm),
            in_feasible=sum(x['category']!='neither' for x in mm))
    return dict(posthoc=True,uses_test_truth=True,threshold_change_m=effective['joint']-effective['control'],
                separation_boundary_change_m=maxima['joint']-maxima['control'],groups=groups,
                misses=miss_groups,starts=local)

if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(out/'ORDER.json',audit())

