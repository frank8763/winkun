"""Unexecuted real-data constructor draft. Explicit new learning window required."""
from pathlib import Path
import sys
import kernel_system as S
import projection as Projection

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'stage/experiments/t703_projected_local'))
import t703_actor as A


def construct(p, data, guard, event):
    assert p['id'] == 'T746_BEHAVIOR_SIGNATURE_PROJECTION'
    assert p['new_learning_window_authorized'] is True
    import time
    assert time.time() < p['absolute_learning_stop']
    reference = A.frozen(p, p['support_reference']['path'])
    event('BEFORE', 0, 'closed_form_behavior_signature_projection')
    matrix, projection_info = Projection.fit_projection(data['x'],data['groups'],data['commands'].float().double()-data['mu'])
    event('AFTER', 0, 'closed_form_behavior_signature_projection')
    chunks = []
    for start in range(0, len(data['x']), 128):
        guard()
        chunks.append(A.project(data['x'][start:start+128], matrix))
    z = A.torch.cat(chunks)
    old, centers = z[data['groups']<403], z[data['groups']>=403]
    assert len(old) == 81956 and len(centers) == 1737
    assert centers.shape==reference.projected_centers.shape
    nearest = A.torch.full((1737,), float('inf'), dtype=A.torch.float64)
    for start in range(0, len(old), 128):
        guard()
        d = ((centers[:,None]-old[start:start+128])**2).sum(-1)
        nearest = A.torch.minimum(nearest, d.min(-1).values)
    stored = S.fixed_rule(nearest)
    assert A.torch.isfinite(stored).all() and (stored.double()>1e-10).all(),'Fixed projection separation/radius admission failed'
    K = S.source_matrix(centers, stored.double())
    target = data['commands'][data['groups']>=403].float().double()
    mu = data['mu'][data['groups']>=403]
    event('BEFORE', 0, 'closed_form_coupled_interpolation')
    weights, info = S.solve_system(K, target-mu)
    event('AFTER', 0, 'closed_form_coupled_interpolation')
    assert A.torch.equal((mu+K@weights).clamp(-1,1).float(), target.float()), 'Source float32 command match failed'
    q = A.Actor(p, len(reference.compat_radii), 1737)
    q.load_state_dict(reference.state_dict())
    with A.torch.no_grad():
        q.projection.copy_(matrix)
        q.projected_centers.copy_(centers)
        q.projected_radii.copy_(stored)
        q.projected_weights.copy_(weights)
    for key, value in reference.state_dict().items():
        if key not in ['projection','projected_centers','projected_radii', 'projected_weights']:
            assert A.torch.equal(q.state_dict()[key], value)
    assert sum(v.numel()*v.element_size() for v in q.state_dict().values()) == 2779660
    # Existing gate replays full causal observations with q's own carry and checks
    # clipped float32 executed commands. No native simulation is performed here.
    A.Old.Existing.verify_commands(p, q, guard)
    guard()
    return q, dict(**info, projection_fit=projection_info, old_decisions=81956, source_decisions=1737,
        complete_owncarry_command_gate=True, added_tensor_bytes=157684,
        total_tensor_bytes=2779660, radius_rule='.49_nearest_old_distance_float32',
        changed_state_keys=['projection','projected_centers','projected_radii', 'projected_weights'],
        no_new_centers=True, no_RL=True, no_Adam=True)
