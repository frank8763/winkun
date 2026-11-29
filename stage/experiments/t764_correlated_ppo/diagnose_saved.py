"""Newly requested saved-feature questions; no integration or optimizer updates."""
import json
import sys
import time
import t764_common as C


def main():
    C.guard(True,True)
    sys.path.insert(0,str(C.ROOT/'stage/experiments/t763_native_ppo_acquisition'))
    import t763_actor as A
    torch,np=A.torch,A.np
    torch.set_num_threads(1)
    p=C.runtime(json.loads((C.ROOT/'stage/runs/t763_native_ppo_acquisition/protocol.json').read_text()))
    # build() only verifies immutable base bytes and reconstructs saved weights;
    # no expired T763 action/guard/optimizer is invoked.
    rows=C.read(C.ROOT/'stage/runs/t763_native_ppo_acquisition/rows.json')
    total=0;entries=[]
    for i,row in enumerate(rows):
        C.guard(True)
        assert C.sha(row['path'])==row['sha256']
        with np.load(row['path'],allow_pickle=False) as z:a={k:z[k] for k in z.files}
        q,v=A.build(p,row['model_ref']['path'])
        f,b,loc=A.features(q,a)
        total+=len(f);assert total<=12000
        count=a['native_counts'].astype(int);near=np.r_[0,count.cumsum()[:-1]]>=count.sum()-500
        residual=(loc-b).numpy()
        ret=np.empty(len(f));future=0.
        for k in range(len(ret)-1,-1,-1):
            future=float(a['rewards'][k])+p['gamma_native']**int(count[k])*future;ret[k]=future
        with torch.no_grad():value=v(f)[:,0].numpy()
        adv=ret-value
        entries.append(dict(row=i,job=row['job_id'],collision=row['collision'],success=row['success'],
            decisions=len(f),near_residual_abs_max=np.abs(residual[near]).max(axis=0).tolist(),
            near_residual_bound_fraction=(np.abs(residual[near])>=.27).mean(axis=0).tolist(),
            mc_return_min=float(ret.min()),mc_return_max=float(ret.max()),
            baseline_rmse=float(np.sqrt(np.mean((ret-value)**2))),
            advantage_positive_fraction=float((adv>0).mean()),
            last1s_advantage_mean=float(adv[near].mean()),
            value_explained_variance=None if np.var(ret)<1e-12 else float(1-np.var(ret-value)/np.var(ret))))
    critical=[x for x in entries[25:33] if x['collision']]
    saturated=sum(max(x['near_residual_bound_fraction'])>=.5 for x in critical)
    # This gate rejects a noise-only experiment if saved means are visibly
    # stuck against the residual bound; it does not certify global capacity.
    gate=saturated==0
    C.save(C.DOC/'SAVED_FEATURE_DIAGNOSIS.json',dict(state='PASS' if gate else 'NO_NOISE_ONLY_ADMISSION',
        epoch=time.time(),policy_forward_decisions=total,policy_forward_cap=12000,
        new_native=0,new_optimizer=0,originals_deleted=0,entries=entries,
        critical_cases_with_majority_residual_saturation=saturated,
        scalar_value_is_not_collision_Q=True,causal_exploration_failure_not_yet_proven=True))
    assert gate,'Saved residual is bound-saturated: do not launch noise-only pilot'
    print(json.dumps({'state':'PASS','decisions':total,'saturated_critical_cases':saturated,
        'critical_residual_max':[x['near_residual_abs_max'] for x in critical],
        'training_baseline_rmse':[round(x['baseline_rmse'],4) for x in entries[9:25]],
        'training_adv_positive_fraction':[round(x['advantage_positive_fraction'],4) for x in entries[9:25]]}))


if __name__=='__main__':main()
