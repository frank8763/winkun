"""Check predictions before exposing group-specific labels. No fitting."""
from t1202_control import *
def calibration():
    import t1202_cold as independent
    x=independent.calibrate()
    z=result('GPU_CAL')['cal']
    truth=labels('CALIBRATION')
    assert z.keys()==truth.keys() and all(v[:2]==truth[k][:2] for k,v in z.items())
    keys=sorted(k for k,v in truth.items() if v[2]==300)
    vals=(np.array([z[k][2] for k in keys])-np.array([truth[k][4] for k in keys]))/np.array([z[k][3] for k in keys])
    names=np.array([k.partition('-V')[0] for k in keys])
    maxima={str(g):float(vals[names==g].max()) for g in np.unique(names)}
    rank=(95*(1+len(maxima))+99)//100
    assert len(keys)==442 and len(maxima)==rank==20
    y=dict(n=len(keys),maxima=maxima,rank=rank,q=max(0.,max(maxima.values())))
    return dict(**y,cold=x,comparison=same(x,y),cal_check_sha=sha(O/'CHECK_CAL.json'),model_sha=result('FIT')['model_sha'])
def check(cal):
    p='CAL' if cal else 'EVAL'
    a=result('COLD_'+p);b=result('GPU_'+p)
    if cal:
        fit=result('FIT')
        assert fit['model_sha']==digest(fit['model'])
        err=same(a.pop('loss'),fit['final_terms'])
        assert len(a['cal'])==1386
    else:
        assert len(a['dev'])==837 and len(a['grid'])==2052
        err=None
    for v in a.values():
        assert len(v)==len({tuple(r[0]) for r in v.values()})
        for r in v.values():
            assert len(r[2])==len(r[3])==2 and min(r[3])>=1 and 0<=r[4]<=1
    return dict(predictions=same(a,b),loss=err,cold=sha(O/('COLD_'+p+'.json')),main=sha(O/('GPU_'+p+'.json')),
                evaluation_labels_decoded=0,model_sha=result('FIT')['model_sha'],calibration=None if cal else sha(O/'Q95.json'))
def verdict():
    a=result('INDEPENDENT');b=result('MAIN');cmp=same(a,b)
    gates={};summary={}
    for group,z in b.items():
        f=z['full'];k=z['known'];e=z['early'];m=z['errors_mm'];d=z['direct_mm']
        grid=group=='grid'
        assert (z['total'],f['n'],e['n'],z['censored'])==((2052,780,514,758) if grid else (837,262,333,242))
        assert k['n']==f['n']+e['n'] and sum(f['matrix'][2])==(5 if grid else 6)
        assert sum(f['matrix'][1])==0
        gate=dict(rmse=m[2][0]<=d[2][0],mae=m[2][1]<=d[2][1],rear_rmse=m[1][0]<=d[1][0],
                  coverage=z['coverage']>=.95,wilson=z['wilson']>=.90,zero_false_permit=not z['false_permit'],
                  rear_all=f['matrix'][2][2]==sum(f['matrix'][2]),no_new_false=not f['newfalse'],
                  full_brier=f['brier']<=f['constant'],known_brier=k['brier']<=k['constant'],
                  full_ece=f['ece']<=.05,known_ece=k['ece']<=.05,consistent=k['disagree']==0,
                  early_roles=all(e['matrix'][j][j]>=e['old'][j][j] for j in (1,2)),
                  known_roles=all(k['matrix'][j][j]>=k['old'][j][j] for j in (1,2)))
        if grid:gate.update(grid_briers=f['brier']<=f['previous'] and k['brier']<=k['previous'],no_false=f['matrix'][0][0]==775)
        families=np.array([z['families'][n] for n in sorted(z['families'])])
        assert tuple(families.sum(0))==(z['covered'],f['n'])
        rng=np.random.default_rng(1098)
        boot=families[rng.integers(len(families),size=(5000,len(families)))].sum(axis=1)
        gates[group]=gate
        summary[group]=dict(cluster95=np.quantile(boot[:,0]/boot[:,1],[.025,.975]).tolist(),
            all_covered_families=int((families[:,0]==families[:,1]).sum()),families=len(families),
            incomplete=[name for name,value in gate.items() if not value],front_positive_support='NOT_ESTIMABLE')
    return dict(comparison=cmp,metrics=b,summary=summary,gates=gates,q95=result('Q95')['q'],
                fit_sha=sha(O/'FIT.json'),risk_head_fit=True,optimizer_steps=1000,
                paired={g:'NOT_ESTIMABLE' for g in ['A_speed','B_lateral','same_direction']},
                actor_gate='NO-GO',q_fit=False,actor_updates=0,closed_loop='NOT_MEASURED',remote='NOT_VERIFIED')
if __name__=='__main__':
    role=os.environ['STAGE_ROLE'];start(role)
    if role=='Q95':payload=calibration()
    elif role=='RESULT':payload=verdict()
    else:
        assert role in ('CHECK_CAL','CHECK_EVAL')
        payload=check(role=='CHECK_CAL')
    done(role,payload)
