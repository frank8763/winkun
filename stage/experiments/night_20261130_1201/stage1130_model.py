"""Shared frozen policy, exact protected geometry and one affine correction."""
import gzip
import io
import numpy as np
import torch
import stage1130_support as C
import t779_model as Legacy

A = Legacy.A
read_npz, same_command, input_feature = Legacy.read_npz, Legacy.same_command, Legacy.input_feature
digest, base_actor = Legacy.digest, Legacy.base_actor


def trace(q, data):
    return Legacy.trace(q, data, data.get('base_command', data['actions']), C.guard)


def frozen(q, p):
    return Legacy.Parent.Control(q, Legacy.Parent.locked_delta(p), None, 'student')


def projection(features, q):
    return A.project(features, q.projection)


def protection(q, p):
    with gzip.open(C.CACHE, 'rb') as file:
        cache = torch.load(io.BytesIO(file.read()), map_location='cpu', weights_only=False)
    old = cache['x']
    assert old.shape == (83693, 184)
    recent = read_npz(p['protected_successes'][0]['path'])
    recent_features, _ = trace(q, recent)
    anchored = read_npz(p['prior_A_success']['path'])
    anchor_features, _ = trace(q, anchored)
    dev = read_npz(C.ROOT/'stage/runs/t779_aprime_feedback/attempt_00.npz')
    dev_features, _ = trace(q, dev)
    rows = torch.cat([old, recent_features, anchor_features[:1], anchor_features, dev_features[:1]])
    assert len(rows) == 84451
    projected = projection(rows, q)
    return rows, projected, cache


def nearest(queries, protected, block):
    best = torch.full((len(queries),), float('inf'), dtype=torch.float64)
    witness = torch.full((len(queries),), -1, dtype=torch.int64)
    for qs in range(0, len(queries), 32):
        qe = min(qs+32, len(queries))
        local = torch.full((qe-qs,), float('inf'), dtype=torch.float64)
        index = torch.full((qe-qs,), -1, dtype=torch.int64)
        for ps in range(0, len(protected), block):
            C.guard()
            distances = (queries[qs:qe,None] - protected[None,ps:ps+block]).square().sum(-1)
            value, row = distances.min(-1)
            better = value < local
            local[better], index[better] = value[better], row[better]+ps
        best[qs:qe], witness[qs:qe] = local.sqrt(), index
    return best, witness


def kernel(distance2, radius):
    positive = radius > 0
    denominator = torch.where(positive, radius, torch.ones_like(radius))
    value = (1-distance2/denominator.square()).clamp(min=0).square()
    return torch.where(positive, value, torch.zeros_like(value))


class Continuation:
    def __init__(self, q, p, spec, arm):
        self.q, self.parent, self.arm = q, frozen(q, p), arm
        self.center = torch.tensor(spec['center'], dtype=torch.float64)[None]
        self.radius = torch.tensor([spec['radius']], dtype=torch.float64)
        self.amplitude = spec['amplitude']
        self.active = False

    def gates(self, features):
        return A.P.basis(projection(features, self.q), self.center, self.radius)[:,0]

    def command(self, base, feature, observation=None):
        reference = self.parent.command(base, feature)[0]
        gate = 1. if self.active else float(self.gates(feature)[0])
        if gate == 0 or self.arm == 'base':
            return reference, gate, np.zeros(2, np.float64)
        sign = {'drive':0, 'negative':-1, 'positive':1}[self.arm]
        correction = self.amplitude*gate*np.array([-1, sign], np.float64)
        actual = np.clip(reference.astype(np.float64)+correction, -1, 1).astype(np.float32)
        self.active |= not same_command(actual, reference)
        return actual, gate, correction


class Learned:
    def __init__(self, q, p, arrays, protected, arm):
        self.q, self.parent, self.arm = q, frozen(q, p), arm
        self.arrays = {key:torch.from_numpy(value) for key,value in arrays.items()}
        self.protected = protected
        self.keys = {tuple(row) for row in protected.numpy()}

    def command(self, base, feature, observation=None):
        reference = self.parent.command(base, feature)[0]
        if self.arm == 'base':
            return reference, 0., np.zeros(2, np.float64)
        z = projection(feature, self.q)
        distances = (self.arrays['centers']-z).square().sum(-1)
        radial = kernel(distances, self.arrays['radii'])
        if self.arm == 'radial':
            support = radial
        else:
            if tuple(z[0].tolist()) in self.keys:
                d = torch.zeros(1, dtype=torch.float64)
            else:
                d, _ = nearest(z, self.protected, 256)
            support = radial.maximum(kernel(distances, self.arrays['spacing'])*kernel(distances, d[0]))
        gate = float(support.max())
        if gate == 0:
            return reference, gate, np.zeros(2, np.float64)
        if self.arm == 'lookup':
            correction = (gate*self.arrays['labels'][int(torch.argmax(support))]).clamp(-.15, .15).numpy()
        else:
            weights = self.arrays['weights']
            correction = (gate*(feature@weights[:-1]+weights[-1]))[0].clamp(-.15, .15).numpy()
        actual = np.clip(reference.astype(np.float64)+correction, -1, 1).astype(np.float32) if correction.any() else reference
        return actual, gate, correction


def retained(q, p, controller, rows, cache):
    load = A.Old.Existing.L.T.R.E.N.S.arrays
    count = 0
    for entries in (p['protected403_rows'], p['novel_rows']):
        for row in entries:
            C.guard()
            data = load(row['path'])
            hidden = None
            q.reset_noise()
            for i, state in enumerate(data['states']):
                if i:
                    assert same_command(state[117:119], data['actions'][i-1])
                before = np.zeros(64) if hidden is None else hidden[0,0].numpy()
                assert np.array_equal(before, data['hidden_before'][i])
                x = torch.from_numpy(state[None])
                command, _, hidden, _ = q.step(x, hidden)
                features = input_feature(q, x, hidden)
                assert torch.equal(features[0], cache['x'][count])
                actual, gate, _ = controller.command(command[0].numpy().astype(np.float32), features)
                assert gate == 0 and same_command(actual, data['actions'][i]), (row['id'], i)
                count += 1
            assert np.array_equal(hidden[0,0].numpy(), data['last_hidden_after'])
    assert count == 83693
    # Remaining 758 rows carry the previously verified T777 causal reference.
    expected = []
    features, bases = [], []
    for path, first_only, repeated_first in [
        (p['protected_successes'][0]['path'],False,False),
        (p['prior_A_success']['path'],False,True),
        (str(C.ROOT/'stage/runs/t779_aprime_feedback/attempt_00.npz'),True,False)]:
        data = read_npz(path)
        f, b = trace(q, data)
        indices = [0, *range(len(f))] if repeated_first else [0] if first_only else range(len(f))
        for i in indices:
            actual, gate, _ = controller.command(b[i],f[i:i+1])
            assert gate == 0 and same_command(actual,data['actions'][i])
            count += 1
    assert count == 84451
    return dict(passed=True,rows=count,carry_exact=True,execution_bits_exact=True)


def qualifier(p, mode):
    q = base_actor(p)
    rows, protected, cache = protection(q, p)
    old = read_npz(p['reference']['path'])
    features, bases = trace(q, old)
    reference = frozen(q, p)
    assert all(same_command(reference.command(b,f[None])[0], u)
               for b,f,u in zip(bases,features,old['actions'],strict=True))
    protected = torch.cat([protected,projection(features[:1],q)])
    distance, witness = nearest(projection(features[1:2],q),protected,256 if mode=='preflight' else 193)
    assert distance[0] > 0, 'Second decision conflicts with protection'
    spec = dict(center=projection(features[1:2],q)[0].tolist(),radius=.49*float(distance[0]),
                nearest_protected_distance=float(distance[0]),nearest_protected_row=int(witness[0]),
                amplitude=.15*(1-float(old['states'][1,20:28].min())),protected_rows=84452)
    assert 0 < spec['amplitude'] <= .15
    controls = {arm:Continuation(q,p,spec,arm) for arm in ('base','drive','negative','positive')}
    for control in controls.values():
        assert not control.gates(rows).any()
        assert control.gates(features[:1])[0] == 0
    retention = retained(q,p,controls['negative'],rows,cache)
    expected = {}
    for arm, control in controls.items():
        control.active = False
        actual,gate,_ = control.command(bases[0],features[:1])
        assert gate == 0 and same_command(actual,old['actions'][0])
        actual,gate,_ = control.command(bases[1],features[1:2])
        assert gate == 1
        expected[arm] = actual.tolist()
    spec['expected_step_two'] = expected
    return spec, retention
