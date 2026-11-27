"""Fixed finite initiation geometry; no simulator, actor step, or optimizer.

Distances use contiguous float64, NumPy sum over the final 184 coordinates.
The independent checker uses a separate sequential-coordinate reduction and
validates conservative radii plus every executable gate evaluation.
"""
from pathlib import Path
import gzip, hashlib, json, math
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def typed_hash(value):
    a = np.asarray(value)
    assert a.dtype.kind != 'O'
    h = hashlib.sha256()
    h.update(a.dtype.str.encode()); h.update(str(a.shape).encode())
    h.update(a.tobytes(order='C'))
    return h.hexdigest()


def arrays(row):
    assert sha(row['path']) == row['sha256'], 'Changed canonical source'
    with np.load(row['path'], allow_pickle=False) as z:
        a = {key: z[key].copy() for key in z.files}
    if 'last_next_state' in a:
        a['next_states'] = np.concatenate([a['states'][1:], a.pop('last_next_state')])
    assert all(v.dtype.kind != 'O' for v in a.values())
    assert a['states'].dtype == np.dtype('float32')
    assert a['hidden_before'].dtype == np.dtype('float64')
    assert a['states'].shape == (len(a['hidden_before']), 120)
    assert a['hidden_before'].shape[1:] == (64,)
    assert np.isfinite(a['states']).all() and np.isfinite(a['hidden_before']).all()
    assert not a['hidden_before'][0].any()
    assert not a['stochastic'].any() and not a['ownership'].any()
    assert not a['end_flags'][:-1].any() and a['end_flags'][-1].sum() == 1
    assert int(a['native_counts'].sum()) == row['physics']
    return a


def features(a, mean, scale):
    assert mean.shape == scale.shape == (120,)
    assert mean.dtype == scale.dtype == np.dtype('float64')
    assert np.isfinite(mean).all() and np.isfinite(scale).all() and (scale > 0).all()
    normalized = np.clip((a['states'].astype(np.float64) - mean) / scale, -10., 10.)
    f = np.ascontiguousarray(np.concatenate([a['hidden_before'], normalized], axis=1))
    assert f.shape == (len(a['states']), 184) and np.isfinite(f).all()
    return f


def distances2(f, centers):
    assert f.dtype == centers.dtype == np.dtype('float64')
    assert f.ndim == centers.ndim == 2 and f.shape[1] == centers.shape[1] == 184
    assert centers.shape[0] == 3 and np.isfinite(f).all() and np.isfinite(centers).all()
    delta = np.ascontiguousarray(f[:, None, :] - centers[None, :, :])
    return np.sum(delta * delta, axis=2, dtype=np.float64)


def independent_distances2(f, centers):
    # Intentionally different reduction code/order; do not demand ULP equality.
    out = np.zeros((len(f), 3), np.float64)
    for coordinate in range(184):
        delta = f[:, coordinate, None] - centers[None, :, coordinate]
        out += delta * delta
    return out


def support(f, centers, radii):
    assert radii.dtype == np.dtype('float32') and radii.shape == (3,)
    assert np.isfinite(radii).all() and (radii > 0).all()
    return (distances2(f, centers) < radii.astype(np.float64)[None, :] ** 2).any(axis=1)


def radii_from_nearest(nearest):
    assert nearest.shape == (3,) and np.isfinite(nearest).all() and (nearest > 0).all(), 'INFEASIBLE_CENTER_ALIAS_OR_NONFINITE'
    target = .49 * np.sqrt(nearest)
    # Always one float32 ULP downward, including an already downward rounding.
    r = np.nextafter(target.astype(np.float32), np.float32(0.))
    assert np.isfinite(r).all() and (r > 0).all(), 'INFEASIBLE_POSITIVE_RADIUS_REPRESENTATION'
    assert (r.astype(np.float64) <= target).all()
    return r


class Gate:
    def __init__(self, centers, radii, latched):
        assert centers.shape == (3, 184) and centers.dtype == np.dtype('float64')
        self.centers = centers.copy(); self.radii = radii.copy()
        self.latched = bool(latched); self.tick = self.last_progress = self.entries = 0
        self.reference = 0.; self.first = True; self.mode = False

    def update(self, state, feature):
        assert state.shape == (120,) and state.dtype == np.dtype('float32')
        assert feature.shape == (184,) and feature.dtype == np.dtype('float64')
        previous_float = 100. * float(state[119]); previous = int(round(previous_float))
        assert abs(previous_float - previous) < 1e-4 and 0 <= previous <= 100
        distance = 10. * float(state[48]); assert math.isfinite(distance) and 0 <= distance <= 20.00001
        if self.first:
            assert previous == 0; self.reference = distance; self.first = False
        else:
            assert previous > 0
        self.tick += previous
        if distance <= self.reference - .05:
            self.reference = distance; self.last_progress = self.tick
        available = bool(support(feature[None], self.centers, self.radii)[0])
        predicate = distance > .3 and (distance <= 2. or self.tick - self.last_progress >= 2000)
        signal = available and predicate
        mode = self.mode or signal if self.latched else signal
        if mode and not self.mode: self.entries += 1
        self.mode = bool(mode)
        return dict(mode=self.mode, support=available, signal=signal, tick=self.tick,
                    last_progress=self.last_progress, reference=self.reference, entries=self.entries)


def contract():
    centers = np.zeros((3, 184), np.float64); centers[:, 0] = [0., 10., 20.]
    protected = np.zeros((2, 184), np.float64); protected[:, 0] = [2., 8.]
    nearest = distances2(protected, centers).min(axis=0); radii = radii_from_nearest(nearest)
    assert not support(protected, centers, radii).any()
    assert support(centers, centers, radii).all()
    x = np.zeros(120, np.float32); x[48] = .19
    committed = Gate(centers, radii, True); local = Gate(centers, radii, False)
    assert committed.update(x, centers[0])['mode'] and local.update(x, centers[0])['mode']
    x[119] = 1.; outside = np.full(184, 100., np.float64)
    assert committed.update(x, outside)['mode'] and not local.update(x, outside)['mode']
    for invalid in [np.zeros(3), np.asarray([1., np.nan, 1.]), np.asarray([1., np.inf, 1.])]:
        try: radii_from_nearest(invalid)
        except AssertionError: pass
        else: raise AssertionError('Invalid geometry accepted')
    return dict(state='PASS',three_centers=True,zero_alias_rejected=True,nonfinite_rejected=True,
                latched_vs_instantaneous_distinguished=True,strict_support_and_downward_float32=True,
                new_native=0,model_forward=0,optimizer=0,real_geometry_constructed=False)
