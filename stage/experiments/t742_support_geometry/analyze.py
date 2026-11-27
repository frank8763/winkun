"""Read-only support geometry diagnosis. No actor, optimizer, or simulator."""
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'stage/runs/t742_support_geometry'
DOC = ROOT / 'stage/docs/day_20261127/t742'

def read(p):
    return json.loads(Path(p).read_text())

def save(p, value):
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()

def main():
    started = time.time()
    p = read(DOC/'REGISTERED.json')
    assert not (OUT/'STARTED.json').exists(), 'No repeated launch'
    save(OUT/'STARTED.json', dict(pid=os.getpid(), epoch=started))
    lock = (ROOT/'stage/runs/.stage_writer.lock').open('a+b')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def guard():
        assert time.time() < p['absolute_stop'], 'Absolute diagnosis deadline'
        assert sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) < 2**21
    for row in p['inputs']:
        assert sha(row['path']) == row['sha256']
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert os.sched_getaffinity(0) == {15}
    data = torch.load(io.BytesIO(gzip.decompress(Path(p['data']).read_bytes())), map_location='cpu', weights_only=False)
    model = torch.load(io.BytesIO(gzip.decompress(Path(p['model']).read_bytes())), map_location='cpu', weights_only=False)
    state = model['joint_state']['actor']
    matrix = state['projection']
    # Canonical original reduction, not a GEMM approximation.
    projected = []
    for start in range(0, len(data['x']), 128):
        guard()
        projected.append(torch.stack([torch.stack([(row*matrix[:,j]).sum() for j in range(8)]) for row in data['x'][start:start+128]]))
    z = torch.cat(projected)
    old = z[data['groups'] < 403]
    centers = z[data['groups'] >= 403]
    groups = data['groups'][data['groups'] >= 403]
    assert len(old) == 81956 and len(centers) == 1737
    assert torch.equal(centers, state['projected_centers'])
    n = len(centers)
    old_d2 = torch.full((n,), float('inf'), dtype=torch.float64)
    old_arg = torch.full((n,), -1, dtype=torch.int64)
    for start in range(0, len(old), 128):
        guard()
        distance = ((centers[:,None]-old[start:start+128])**2).sum(-1)
        value, index = distance.min(-1)
        change = value < old_d2
        old_d2 = torch.minimum(old_d2, value)
        old_arg[change] = index[change] + start
    distance = ((centers[:,None]-centers[None,:])**2).sum(-1)
    distance.fill_diagonal_(float('inf'))
    source_d2, source_arg = distance.min(-1)
    original = (.49*torch.minimum(old_d2, source_d2).sqrt()).float()
    assert torch.equal(original, state['projected_radii']), 'Exact original radius reproduction'
    source_limited = source_d2 < old_d2
    same_group = groups == groups[source_arg]
    weights = state['projected_weights']
    target = data['commands'][data['groups'] >= 403].float().double()
    assert torch.equal(weights, target-data['mu'][data['groups'] >= 403])
    # Counterfactual matrix only; do not fit, export a candidate, or claim behavior.
    old_only_radius = (.49*old_d2.sqrt()).float().double()
    distance.fill_diagonal_(0)
    # T694.basis: relu(1 - squared_distance / squared_radius)^2.
    K = torch.relu(1-distance/old_only_radius[None,:].square()).square()
    assert torch.equal(K.diagonal(), torch.ones(n, dtype=torch.float64))
    diagonal = torch.eye(n, dtype=torch.float64)
    mixed = K @ weights
    nominal = data['mu'][data['groups'] >= 403] + mixed
    changed = (nominal.clamp(-1,1).float() != target.float()).any(-1)
    def quantiles(x):
        return {str(q): float(torch.quantile(x.double(), q)) for q in [0., .25, .5, .75, .9, 1.]}
    result = dict(state='COMPLETE', centers=n, protected_queries=len(old), exact_original_radii=True,
        source_limited=int(source_limited.sum()), old_limited=int((old_d2<source_d2).sum()), ties=int((old_d2==source_d2).sum()),
        nearest_source_same_task=int(same_group.sum()), source_limited_same_task=int((source_limited&same_group).sum()),
        old_only_radius_expansion=quantiles(old_only_radius/original.double()),
        off_diagonal_nonzero=int(((K!=0)&(diagonal==0)).sum()),
        source_commands_changed_without_refit=int(changed.sum()),
        correction_delta_quantiles=quantiles((mixed-weights).norm(dim=-1)),
        min_old_support_margin=float((old_d2.sqrt()-old_only_radius).min()),
        source_limiting_by_task={str(int(g)):dict(centers=int((groups==g).sum()), source_limited=int(((groups==g)&source_limited).sum()), commands_changed=int(((groups==g)&changed).sum())) for g in groups.unique()},
        no_behavior_compatibility_labels=True, no_closed_loop_improvement_claim=True,
        model_forwards=0, gradients=0, optimizer_updates=0, native_physics=0, network_requests=0,
        elapsed_seconds=time.time()-started)
    for row in p['inputs']:
        guard()
        assert sha(row['path']) == row['sha256']
    # A second implementation checks a fixed source subset and support counts.
    audit_indices = [0, 1, 31, 127, 511, 1023, 1736]
    import numpy as np
    cn = centers.numpy()
    for i in audit_indices:
        v = np.square(cn[i]-cn).sum(axis=1); v[i]=np.inf
        assert np.isclose(v.min(), float(source_d2[i]), rtol=1e-13, atol=1e-13)
    save(OUT/'RESULTS.json', result)
    save(OUT/'AUDIT.json',dict(state='PASS', original_radii_exact=True, center_order_exact=True, input_SHA_mismatches=0, numpy_distance_crosscheck_indices=audit_indices, limitations='Geometry only; no actor command or closed-loop candidate audit'))
    save(OUT/'LEDGER.json',dict(state='COMPLETE', actual_seconds=time.time()-started, reserved_seconds=600, new_Actor=0, new_Value=0, new_RL=0, native=0, transport=0, original_campaign_unchanged=True))
    text = ['# T742 support geometry diagnosis', '',
        f"Exact T703 radius reconstruction passed for all {n} centers and {len(old)} protected queries.",
        f"Source-neighbor limited: {result['source_limited']}/{n}; old-query limited: {result['old_limited']}/{n}; ties: {result['ties']}.",
        f"Of source-limited centers, {result['source_limited_same_task']} have their nearest source in the same task.",
        f"Removing source isolation while retaining the 0.49 old-query distance rule gives median radius expansion {result['old_only_radius_expansion']['0.5']:.4g} and maximum {result['old_only_radius_expansion']['1.0']:.4g}.",
        f"Keeping existing coefficients under that geometric change alters {result['source_commands_changed_without_refit']}/{n} saved source command targets, with {result['off_diagonal_nonzero']} off-diagonal nonzero basis entries.", '',
        'This establishes a geometric design restriction and a finite interpolation cost only. It does not establish compatible closed-loop actions, recovered new skills, or a new anti-forgetting algorithm. No candidate was fitted/exported or simulated. Any subsequent mechanism must jointly handle source interactions and actual candidate suffixes at fixed deployment bytes; simply enlarging radii is not yet an admitted experiment.', '',
        'All original models/data/errors preserved. No Actor/Value/gradient/native/network work. See RESULTS.json and AUDIT.json.']
    (DOC/'FINDINGS.md').write_text('\n'.join(text)+'\n')
    save(OUT/'SEALED.json',dict(state='COMPLETE', epoch=time.time(), new_science_after_this=False))
    print(json.dumps(result))

if __name__ == '__main__':
    try:
        main()
    except BaseException:
        save(OUT/'ERROR.json',dict(state='FAILED', error=traceback.format_exc(), originals_preserved=True, epoch=time.time()))
        raise
