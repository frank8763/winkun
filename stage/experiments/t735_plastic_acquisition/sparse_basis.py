"""Exact compact-support pruning. No approximation or learned selection."""
def basis(features,centers,radii):
    import torch
    assert features.ndim==2 and centers.ndim==2 and features.shape[1]==184
    # Any individual nonnegative squared coordinate distance >= r^2 implies
    # original sum distance >= r^2 and therefore identically zero basis/gradient.
    # These axes are fixed implementation choices, independent of task outcome.
    with torch.no_grad():
        keep=torch.ones((len(features),len(centers)),dtype=torch.bool,device=features.device)
        radius2=radii.square()
        for axis in [0,1,2,3,64,65,176,183]:
            keep &= (features[:,None,axis]-centers[None,:,axis]).square()<radius2
        i,j=keep.nonzero(as_tuple=True)
    result=features.square().sum(-1,keepdim=True)*0+features.new_zeros((len(features),len(centers)))
    if len(i):
        value=torch.relu(1-(features[i]-centers[j]).square().sum(-1)/radii[j].square()).square()
        result=result.index_put((i,j),value)
    return result
