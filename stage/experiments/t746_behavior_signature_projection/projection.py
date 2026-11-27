"""Prepared temporal correction-signature projection. No real-data fit executed."""
import torch

OFFSETS=(0,1,2,4)

def fit_projection(x,groups,correction,old_count=403):
    """Equal old/new mass and equal trajectory mass; fixed ridge, no search.

    x is frozen own-carry plus normalized observation. Old residual targets are
    zero. New targets concatenate the known two-action residual at offsets
    0,1,2,4 within each saved success trajectory (terminal tail clamped).
    The result replaces the existing projection tensor; no added deployment data.
    """
    assert x.ndim==2 and groups.shape==(len(x),) and correction.shape==(len(x),2)
    assert x.dtype==correction.dtype==torch.float64
    assert torch.isfinite(x).all() and torch.isfinite(correction).all()
    ids=groups.unique(sorted=True);new_ids=ids[ids>=old_count];old_ids=ids[ids<old_count]
    assert len(new_ids)>0 and len(old_ids)==old_count
    target=x.new_zeros((len(x),8));weight=x.new_zeros(len(x))
    for group in ids:
        indices=(groups==group).nonzero().flatten();n=len(indices)
        assert n and torch.equal(indices,torch.arange(int(indices[0]),int(indices[0])+n))
        if int(group)<old_count:
            weight[indices]=.5/(len(old_ids)*n)
        else:
            weight[indices]=.5/(len(new_ids)*n)
            base=torch.arange(n)
            target[indices]=torch.cat([correction[indices[(base+offset).clamp(max=n-1)]] for offset in OFFSETS],-1)
    assert abs(float(weight.sum())-1)<1e-12
    mean_x=(weight[:,None]*x).sum(0);mean_y=(weight[:,None]*target).sum(0)
    xc=x-mean_x;yc=target-mean_y
    std_y=(weight[:,None]*yc.square()).sum(0).sqrt()
    assert (std_y>1e-10).all(),'Degenerate fixed signature; no dimension/offset rescue'
    yc=yc/std_y
    covariance=xc.T@(weight[:,None]*xc)
    ridge=1e-6*covariance.trace()/x.shape[1]
    assert ridge>0
    projection=torch.linalg.solve(covariance+ridge*torch.eye(x.shape[1],dtype=x.dtype),xc.T@(weight[:,None]*yc))
    assert projection.shape==(x.shape[1],8) and torch.isfinite(projection).all()
    assert int(torch.linalg.matrix_rank(projection))==8,'Fixed 8D projection rank admission failed'
    # The constant learned intercept cancels in all query-center differences.
    error=((xc@projection-yc).square().sum(-1)*weight).sum()
    return projection,dict(objective='equal_ID_old_zero_new_temporal_executed_correction_signature_ridge',
        offsets=list(OFFSETS),old_mass=.5,new_mass=.5,groups=len(ids),ridge_fraction=1e-6,
        ridge_value=float(ridge),weighted_signature_squared_error=float(error),
        centered_intercept_not_deployed=True,deployment_output_dimensions=8)

def synthetic_contract():
    torch.set_num_threads(1)
    generator=torch.Generator().manual_seed(20261127746)
    x=torch.randn((72,12),generator=generator,dtype=torch.float64)
    groups=torch.arange(6).repeat_interleave(12)
    correction=torch.randn((72,2),generator=generator,dtype=torch.float64)
    a,info=fit_projection(x,groups,correction,old_count=3)
    b,other=fit_projection(x,groups,correction,old_count=3)
    assert torch.equal(a,b) and info==other
    shifted=x+torch.arange(12,dtype=torch.float64)
    c,_=fit_projection(shifted,groups,correction,old_count=3)
    assert torch.allclose(a,c,rtol=1e-10,atol=1e-10)
    rejected=False
    try:fit_projection(x,groups,torch.zeros_like(correction),old_count=3)
    except AssertionError:rejected=True
    assert rejected
    return dict(state='PASS_SYNTHETIC_ONLY',repeat_exact=True,global_feature_translation_invariant=True,
        degenerate_targets_rejected=True,real_model_or_DATA_loaded=False,new_Actor=0,new_native=0,
        fitted_synthetic_projection_shape=list(a.shape),method_novelty_claim=False)

if __name__=='__main__':
    import json
    print(json.dumps(synthetic_contract()))
