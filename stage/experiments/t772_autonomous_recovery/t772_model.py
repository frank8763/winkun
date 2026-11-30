"""One shared affine residual and a compact support defined by old features."""
import gzip
import io

import t772_common as C
import t769_native as Native

A = Native.A
np, torch, digest = Native.np, Native.torch, Native.digest
HELD = slice(171, 209)


def read_npz(path):
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def same_command(a, b):
    return np.array_equal(np.asarray(a, np.float32).view(np.uint32), np.asarray(b, np.float32).view(np.uint32))


def base_actor(p):
    q = A.frozen(p, p['candidate']['path'])
    assert q.phash() == p['candidate']['policy_hash']
    q.sample = False
    q.rng = None
    q.reset_noise()
    return q


class Residual:
    def __init__(self, q, data):
        self.q = q
        self.centers, self.radii, self.weights = (
            torch.from_numpy(data[key]) for key in ('centers', 'radii', 'weights')
        )

    def gate(self, features):
        z = A.project(features, self.q.projection)
        return A.P.basis(z, self.centers, self.radii).amax(dim=-1)

    def command(self, base, features):
        gate = self.gate(features).item()
        ungated = features @ self.weights[:-1] + self.weights[-1]
        residual = (gate * ungated).clamp(-.15, .15)[0].numpy()
        actual = np.clip(base.astype(np.float64) + residual, -1, 1).astype(np.float32) if residual.any() else base
        assert np.isfinite(actual).all()
        return actual, gate, ungated[0].numpy(), residual


def input_feature(q, x, h):
    return torch.cat([h[0], q.normalized(x)], dim=-1)


def trace(q, arrays, expected_base, guard):
    features, base = [], []
    h = None
    q.reset_noise()
    for i, row in enumerate(arrays['states']):
        if i % 64 == 0:
            guard()
        x = torch.from_numpy(row[None])
        command, _, h, _ = q.step(x, h)
        actual = command[0].numpy().astype(np.float32)
        assert same_command(actual, expected_base[i]), ('T768 base mismatch', i)
        if i:
            assert same_command(row[117:119], arrays['actions'][i-1]), i
        base.append(actual)
        features.append(input_feature(q, x, h)[0])
    return torch.stack(features), np.stack(base)


def construct(p, q, teach, guard):
    features, base = trace(q, teach, teach['base_command'], guard)
    assert len(features) == 380 and same_command(teach['actions'][0], base[0])
    with gzip.open(C.CACHE, 'rb') as file:
        data = torch.load(io.BytesIO(file.read()), map_location='cpu', weights_only=False)
    protected = data['x']
    assert protected.shape == (83693, 184) and (data['groups'] < 403).sum() == 81956
    chosen = torch.ones(380, dtype=torch.bool)
    chosen[0] = False
    chosen[HELD] = False
    training = features[chosen]
    target = torch.from_numpy(teach['actions'][chosen.numpy()].astype(np.float64) - base[chosen.numpy()])
    assert training.shape == (341, 184)
    centers = A.project(training, q.projection)
    nearest = torch.full((len(centers),), float('inf'), dtype=torch.float64)

    def add_protection(rows):
        z = A.project(rows, q.projection)
        distance = ((centers[:, None] - z[None]) ** 2).sum(-1)
        nearest.copy_(torch.minimum(nearest, distance.amin(dim=1)))

    add_protection(features[:1])
    for start in range(0, len(protected), 256):
        guard()
        add_protection(protected[start:start + 256])
    assert torch.isfinite(nearest).all()
    keep = nearest > 0
    conflicts = (~keep) & target.ne(0).any(-1)
    if conflicts.any() or not keep.any():
        return None, dict(conflicting_target_rows=int(conflicts.sum()), centers=int(keep.sum())), features, base
    centers = centers[keep]
    radii = .49 * nearest[keep].sqrt()
    support = A.P.basis(A.project(training, q.projection), centers, radii).amax(dim=-1)
    design = torch.cat([training, torch.ones_like(training[:, :1])], dim=-1) * support[:, None]
    cutoff = max(design.shape) * torch.finfo(torch.float64).eps
    fit = torch.linalg.lstsq(design, target, rcond=cutoff, driver='gelsd')
    assert torch.isfinite(fit.solution).all()
    model = dict(centers=centers.numpy(), radii=radii.numpy(), weights=fit.solution.numpy(),
                 base_sha=np.array(p['candidate']['sha256']))
    return model, dict(centers=len(centers), rank=int(fit.rank), relative_rank_cutoff=cutoff,
                       minimum_radius=float(radii.min()), maximum_radius=float(radii.max())), features, base


def holdout(residual, features, base, teacher):
    rows = []
    for i in range(HELD.start, HELD.stop):
        actual, gate, ungated, applied = residual.command(base[i], features[i:i+1])
        rows.append(dict(step=i+1, gate=gate, ungated=ungated.tolist(), applied=applied.tolist(),
                         base=base[i].tolist(), candidate=actual.tolist(), teacher=teacher[i].tolist()))
    b, c, t = (np.array([row[key] for row in rows]) for key in ('base', 'candidate', 'teacher'))
    need = (b != t).any(-1)
    opened = np.array([row['gate'] > 0 for row in rows])
    changed = (b != c).any(-1)
    return dict(rows=rows, base_l1=float(np.abs(b-t).sum()), candidate_l1=float(np.abs(c-t).sum()),
                teacher_changes=int(need.sum()), gated_off=int((need & ~opened).sum()),
                open_no_execution_change=int((need & opened & ~changed).sum()),
                closer=int((need & (np.abs(c-t).sum(-1)<np.abs(b-t).sum(-1))).sum()))


def collision_gate(residual, baseline, guard):
    features, base = trace(residual.q, baseline, baseline['actions'], guard)
    assert len(base) == 232 and baseline['end_flags'][-1].tolist() == [True, False, False]
    changed = []
    for i, (f, b) in enumerate(zip(features, base), 1):
        actual, gate, _, _ = residual.command(b, f[None])
        if not same_command(actual, b):
            changed.append(dict(step=i, base=b.tolist(), candidate=actual.tolist(), gate=gate))
    assert not changed or changed[0]['step'] > 1
    return dict(decisions=len(base), changes=len(changed), first_change=changed[0] if changed else None,
                prefix_physics=int(baseline['native_counts'][:changed[0]['step']-1].sum()) if changed else 23169,
                changed_steps=[row['step'] for row in changed])


def retention(p, residual, guard):
    q = residual.q
    counts = []
    arrays = A.Old.Existing.L.T.R.E.N.S.arrays
    for rows in (p['protected403_rows'], p['novel_rows']):
        n = 0
        for row in rows:
            guard()
            a = arrays(row['path'])
            q.reset_noise()
            h = None
            for i, state in enumerate(a['states']):
                if i:
                    assert same_command(state[117:119], a['actions'][i-1]), (row['id'], i, 'prev')
                before = np.zeros(64) if h is None else h[0, 0].numpy()
                assert np.array_equal(before, a['hidden_before'][i]), (row['id'], i, 'carry')
                x = torch.from_numpy(state[None])
                command, _, h, _ = q.step(x, h)
                b = command[0].numpy().astype(np.float32)
                actual, gate, _, _ = residual.command(b, input_feature(q, x, h))
                if gate != 0 or not same_command(actual, a['actions'][i]):
                    return dict(passed=False, history=row['id'], decision=i+1, gate=gate,
                                actual=actual.tolist(), expected=a['actions'][i].tolist())
            assert np.array_equal(h[0, 0].numpy(), a['last_hidden_after']), row['id']
            n += len(a['states'])
        counts.append(n)
    assert counts == [81956, 1737]
    return dict(passed=True, histories=410, counts=counts, commands=83693, carry_exact=True, gate_exact_zero=True)
