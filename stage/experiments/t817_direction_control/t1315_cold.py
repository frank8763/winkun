"""T1315 sealed-trace auditor. No environment creation, policy helper or physics stepping."""
import json
import math

import numpy as np

from t1091_r1_export_audit import World as _World
from t1091_r1_cold import action, geometric, same
from t1093_gru import step as gru

CAP = 8400
HOLD = 100


class World(_World):
    """Forward kinematics at stored poses with independently integrated human tracks."""

    def reset(self, card):
        assert card['limit'] == CAP and len(card['paths']) == 3
        super().reset(dict(card, velocity=[[0., 0.]] * 5))
        self.paths = card['paths']
        assert self.start.shape == (5, 2)

    def position(self, qpos, step, refit):
        assert 0 <= step <= CAP
        xy = self.start.copy()
        t = .002 * step
        for j, path in enumerate(self.paths):
            begin = 0.
            for end, vx, vy in path:
                assert end > begin
                elapsed = min(t, end) - begin
                if elapsed > 0:
                    xy[j, 0] += elapsed * vx
                    xy[j, 1] += elapsed * vy
                begin = end
        self.m.geom_pos[self.g, :2] = xy
        if refit:
            self.refit(self.m, self.g)
        self.d.qpos[:] = qpos
        self.mj.mj_forward(self.m, self.d)
        assert self.d.time == 0

    def pairs(self):
        hit = {(int(z.geom1), int(z.geom2)) for z in self.d.contact}
        return hit | {(j, i) for i, j in hit}

    def contact_ids(self, qpos_before, step):
        # T1096 convention: MuJoCo contacts correspond to pre-integration qpos.
        self.position(qpos_before, step, True)
        hits = self.pairs()
        return [j for j, g in enumerate(self.g) if any((i, g) in hits for i in self.parts)]

    def surface(self, qpos, k):
        self.position(qpos, k, True)
        hits = self.pairs()
        lo, raw, hi = [1.] * 3, [1.] * 3, [1.] * 3
        count = 0
        for j, g in enumerate(self.g[:3]):
            for i in self.parts:
                r = self.measure(self.mj, self.m, self.d, i, g, hits, True)
                raw[j] = min(raw[j], r['raw'])
                lo[j] = min(lo[j], r['gap'])
                if r['method'] == 'interval':
                    count += 1
                    high = r['proof']['hi']
                else:
                    high = r['gap']
                hi[j] = min(hi[j], high)
        return np.asarray(lo + raw + hi + [count])


def packet(f):
    """Reconstruct all 120 entries including the full-episode countdown."""
    k = f['step']
    assert len(f['inner']) == 4 and 0 <= k < CAP
    assert abs(f['time'] - k * .002) < 1e-10
    q = f['inner'][-1]
    assert q['time'] == f['time'] and q['role_ids'] == f['role_ids']
    assert f['mask'] == [r < 6 for r in q['ray_m']] and f['valid'] == [True] * 48
    assert all(a < 0 or m for a, m in zip(f['role_ids'], f['mask'], strict=True))

    def scan(row):
        r = row['ray_m']
        assert len(r) == 48 and min(r) >= 0 and max(r) <= 6
        return [float(np.float32(x / 6.)) for x in r]

    rays = scan(q)
    az = np.linspace(-135., 135., 48)
    vals = rays + geometric(q)[0] + q['prev'] + [min(rays)]
    for pred in (lambda a: abs(a) <= 22.5, lambda a: 22.5 < a <= 110.,
                 lambda a: -110. <= a < -22.5):
        vals.append(min(x for a, x in zip(az, rays) if pred(a)))
    vals.append(math.fsum(rays) / 48.)
    for i, row in enumerate(f['inner']):
        assert row['step'] == max(0, k - 3 + i)
        assert abs(row['time'] - row['step'] * .002) < 1e-10 and row['time'] <= f['time']
        rays = scan(row)
        vals.extend(math.fsum(rays[j:j+6]) / 6. for j in range(0, 48, 6))
        feat, angle = geometric(row)
        vals.extend([feat[0], angle / math.pi, *row['prev']])
    vals.append(1. - k / CAP)
    vals.extend(np.clip(np.asarray(f['front_steer']) / [.5, .5, 3., 3.], -3., 3.))
    vals.extend([*f['previous'], f['previous_count'] / HOLD])
    same(q['prev'], f['previous'])
    assert len(vals) == 120
    same(f['packet'], vals, 3e-7)
    return float(np.max(np.abs(np.asarray(f['packet']) - vals)))


def inspect(folder, card, state):
    """One sealed episode, independent physical measurements and NumPy GRU replay."""
    with np.load(folder / 'TRACE.npz', allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    meta = json.loads((folder / 'FRAMES.json').read_bytes())
    frames, lim = meta['frames'], meta['limits']
    n = len(a['clock'])
    m = (n + HOLD - 1) // HOLD
    assert 0 < n <= CAP and len(frames) == m
    assert lim['dt'] == .002 and lim['wheel'] == 5 and abs(lim['steer'] - math.radians(25)) < 1e-12
    shapes = dict(qpos=(n+1, 20), surface=(n+1, 10), clock=(n,), reward=(n,),
                  terms=(n, 10), entered=(n, 2), center=(n, 2), ctrl=(n, 4),
                  flags=(n, 4), hit=(n, 3), actions=(m, 2))
    for key, shape in shapes.items():
        assert a[key].shape == shape and np.isfinite(a[key]).all(), (key, shape)
    q, surf, actions = a['qpos'], a['surface'], a['actions']
    assert actions.dtype == np.dtype('float32') and np.max(np.abs(actions)) <= 1.
    same(q[0, :2], card['pose'][:2])
    same(a['clock'], np.arange(1, n+1, dtype=float) * .002)
    w = World()
    w.reset(card)
    h = np.zeros(24)
    for i, f in enumerate(frames):
        start, stop = HOLD*i, min(HOLD*(i+1), n)
        assert f['step'] == start and f['previous_count'] == (HOLD if i else 0)
        assert f['time'] == (a['clock'][start-1] if start else 0.)
        same(f['previous'], actions[i-1] if i else [0., 0.], 0.)
        same(f['qpos'], q[start], 0.)
        for witness in f['inner']:
            same(witness['goal'], card['goal'])
            same(witness['pose'][:2], q[witness['step'], :2])
        packet(f)
        w.check_frame(f)
        h, u = gru(state, h, np.asarray(f['packet'], dtype=float))
        same(u.astype('f4'), actions[i], 1e-7)
        pair, _, clipped, _ = action(actions[i].tolist(), lim)
        for key, exp, tol in [('entered', actions[i], 0.), ('center', pair, 1e-9), ('ctrl', clipped, 1e-9)]:
            same(a[key][start:stop], np.broadcast_to(exp, (stop-start, len(exp))), tol)

    flags, hit = a['flags'].astype(bool), a['hit'].astype(bool)
    assert np.array_equal(flags, a['flags']) and np.array_equal(hit, a['hit'])
    assert not flags[:-1].any() and flags[-1].any()
    assert np.array_equal(flags[:, 0], hit.any(axis=1))
    assert np.array_equal(flags[:, 3], np.abs(q[1:, :2]).max(axis=1) > 7.5)
    goal = np.linalg.norm(q[1:, :2] - np.asarray(card['goal']), axis=1) <= .2
    assert np.array_equal(flags[:, 1], goal & ~flags[:, 0])
    coll, arr, trunc, off = map(bool, flags[-1])
    assert trunc == (n == CAP and not coll and not arr)
    contacts = w.contact_ids(q[n-1], n)
    assert contacts == np.flatnonzero(hit[-1]).tolist()
    outcome = 'collision' if coll else 'offroad' if off else 'arrival' if arr else 'timeout'
    widths = surf[:, 6:9] - surf[:, :3]
    assert widths.min() >= -1e-9 and widths.max() <= .000100001
    sample = set(range(0, n+1, HOLD)) | {n, n//2, int(surf[:, 9].argmax())}
    sample.update(map(int, surf[:, :9].argmin(axis=0)))
    for k in sorted(sample):
        same(w.surface(q[k], k), surf[k], 2e-8)
    gap = [float(min(surf[:, j])) for j in range(3)]
    for j in contacts:
        gap[j] = 0.
    assert gap[2] > .15
    for row, reward in zip(a['terms'], a['reward'], strict=True):
        assert abs(math.fsum(row) - reward) < 1e-10
    total = math.fsum(a['reward'])
    terms = [math.fsum(column) for column in a['terms'].T]
    assert abs(total - math.fsum(terms)) <= 1e-8
    return dict(steps=n, decisions=m, G=total, terms=terms, gap=gap, outcome=outcome,
                contacts=contacts, safe=bool(outcome == 'arrival' and min(gap) >= .05))
