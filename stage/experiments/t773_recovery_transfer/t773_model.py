"""Frozen T768 and T772 with a same-support demonstration lookup control."""
import gzip
import io

import t773_common as C
import t772_model as Parent

np, torch, digest = Parent.np, Parent.torch, Parent.digest
A = Parent.A
read_npz, trace, base_actor = Parent.read_npz, Parent.trace, Parent.base_actor
same_command, input_feature = Parent.same_command, Parent.input_feature


def locked_delta(p):
    path = p['delta']['path']
    assert C.sha(path) == p['delta']['sha256']
    rows = read_npz(path)
    assert rows['base_sha'].item() == p['candidate']['sha256']
    assert rows['centers'].shape == (341, 8) and rows['weights'].shape == (185, 2)
    return rows


def demonstration(p, q, delta, guard):
    demo = read_npz(p['teacher']['path'])
    features, base = trace(q, demo, demo['base_command'], guard)
    chosen = np.r_[1:171, 209:380]
    assert len(chosen) == 341
    centers = A.project(features[chosen], q.projection)
    assert np.array_equal(centers.numpy(), delta['centers'])
    labels = demo['actions'][chosen].astype(np.float64) - base[chosen]
    assert np.isfinite(labels).all()
    return labels, features[chosen]


class Control:
    def __init__(self, q, delta, labels, arm):
        self.q = q
        self.arm = arm
        self.residual = Parent.Residual(q, delta) if arm != 'base' else None
        self.labels = labels

    def command(self, base, feature):
        if self.arm == 'base':
            return base, 0., np.zeros(2, dtype=np.float64)
        if self.arm == 't772':
            actual, gate, _, correction = self.residual.command(base, feature)
            return actual, gate, correction
        assert self.arm == 'lookup'
        z = A.project(feature, self.q.projection)
        support = A.P.basis(z, self.residual.centers, self.residual.radii)[0]
        index = int(torch.argmax(support))
        gate = float(support[index])
        if gate == 0.:
            return base, 0., np.zeros(2, dtype=np.float64)
        correction = np.clip(gate * self.labels[index], -.15, .15)
        actual = np.clip(base.astype(np.float64) + correction, -1., 1.).astype(np.float32) if correction.any() else base
        return actual, gate, correction


def protected(q, delta, labels, guard):
    # Both residual arms use the same projection, centers, radii and max gate.
    # Recreate the gate from every locked causal cache row.
    with gzip.open(C.CACHE, 'rb') as file:
        cached = torch.load(io.BytesIO(file.read()), map_location='cpu', weights_only=False)
    rows = cached['x']
    assert rows.shape == (83693, 184) and int((cached['groups']<403).sum()) == 81956
    residual = Parent.Residual(q, delta)
    for i in range(0, len(rows), 256):
        guard()
        gate = residual.gate(rows[i:i+256])
        assert not torch.count_nonzero(gate), ('protected gate', i)
    # Exercise the deployed return path including a signed-zero component.
    base = np.array([-0., .125], dtype=np.float32)
    for arm in ('t772', 'lookup'):
        cmd, gate, correction = Control(q, delta, labels, arm).command(base, rows[:1])
        assert gate == 0 and not correction.any() and same_command(cmd, base)
    return dict(rows=len(rows), exact_zero=True, signed_zero_return_checked=True)
