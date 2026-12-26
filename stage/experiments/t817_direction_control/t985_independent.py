"""Independent, read-only timing and support checks for T985. No simulator imports."""
import math


def late(z, p, g, c):
    """First hit-to-absence transition with the rear disk fully outside the fan.

    Frame zero is in geometry only. Packet k sees geometry[100*k] and the
    post-step state in physics[100*k-1]. Test the two half-planes of the rear
    blind wedge in the sensor frame, independently of a polar tangent test.
    """
    radius = float(c['radii'][1])
    assert 0 < radius < math.inf
    edge = math.radians(135) + 1e-6
    sine, cosine = math.sin(edge), math.cos(edge)
    previous, packets = False, 0
    poses = z['poses']
    for k, beams in enumerate(z['ids']):
        hit = any(beam == 1 for beam in beams)
        if k > 5 and previous and not hit and packets >= 2:
            frame = 100 * k
            post = p[frame - 1]
            x, y, yaw = map(float, poses[k])
            assert (x, y, yaw) == tuple(post[:3])
            assert (x, y) == tuple(g[frame, :2])
            dx, dy = float(post[9]) - x, float(post[10]) - y
            co, si = math.cos(yaw), math.sin(yaw)
            u = dx * co + dy * si - 0.48
            v = dy * co - dx * si
            assert math.isfinite(u) and math.isfinite(v)
            # The disk must clear both lines, not just its nearest angular ray.
            if min(-u * sine + v * cosine, -u * sine - v * cosine) > radius:
                return k
        previous = hit
        packets += int(hit)
    return None


def independent(rows):
    """Recount entire roots. A missing opportunity contributes no action labels."""
    rows = list(rows)
    assert len({r['key'] for r in rows}) == len(rows)
    assert all(r['side'] in ('front', 'rear') for r in rows)
    result = {}
    for when in ('early', 'late'):
        groups = {}
        for side in ('front', 'rear', 'all'):
            subset = [r for r in rows if side == 'all' or r['side'] == side]
            safe = {r['key'] for r in subset if r['center']}
            pairs = {r['key']: r[when] for r in subset if r[when] is not None}
            for pair in pairs.values():
                assert (pair['k'] == 5 if when == 'early' else pair['k'] > 5)
                assert math.isfinite(pair['prefix_min'])
                assert len(pair['cost']) == len(pair['clear']) == 2
                assert all(0 <= cost <= 1 for cost in pair['cost'])
            valid = {key for key, pair in pairs.items() if pair['prefix_min'] >= .05}
            active = {key for key in valid if abs(float(pairs[key]['cost'][0]) -
                                                    float(pairs[key]['cost'][1])) >= .01}
            any_safe = {key for key, pair in pairs.items() if any(pair['clear'])}
            any_unsafe = {key for key, pair in pairs.items() if not all(pair['clear'])}
            groups[side] = dict(
                roots=len(subset), observed=len(pairs), valid=len(valid),
                prior_breach=len(pairs) - len(valid), active=len(active),
                rescue=len(any_safe - safe), harm=len(any_unsafe & safe),
                switches=len(any_safe & any_unsafe),
                unsafe_center=len(subset) - len(safe), safe_center=len(safe))
        result[when] = groups
    rear = result['late']['rear']
    result['passed'] = rear['valid'] >= 12 and rear['active'] >= 8 and rear['rescue'] >= 2
    return result


def synthetic():
    """Exercise a shifted sensor, yaw wrap, missing rays, exact gate and no look-ahead."""
    import numpy as np
    z = dict(poses=np.zeros((10, 3)), ids=np.full((10, 48), -1))
    p = np.full((901, 17), np.nan)
    g = np.full((902, 30), np.nan)
    c = {'radii': [.24, .20, .21]}
    z['ids'][[1, 4, 5, 7], 0] = 1
    for k, bearing in ((5, 175), (6, 140), (8, -155)):
        x, y, yaw = .04*k, -.1*k, 3.1
        pos = np.array([x, y, yaw])
        z['poses'][k] = p[100*k-1, :3] = pos
        g[100*k, :2] = pos[:2]
        u = yaw + math.radians(bearing)
        p[100*k-1, 9:11] = (x + .48*math.cos(yaw) + math.cos(u),
                             y + .48*math.sin(yaw) + math.sin(u))
    assert late(z, p, g, c) == 8
    assert late({key: value[:8] for key, value in z.items()}, p[:701], g[:702], c) is None
    z['ids'][7, 0] = -1
    assert late(z, p, g, c) is None
    z['ids'][5, 0] = -1
    assert late(z, p, g, c) is None
    z['ids'][:] = -1
    z['ids'][7, :5] = 1
    assert late(z, p, g, c) is None
    z['ids'][1, 0] = 1
    assert late(z, p, g, c) == 8
    rows = [dict(key=f'L{i:02d}', side='rear' if i < 48 else 'front',
                 center=i >= 2, early=None, late=None) for i in range(96)]
    for i in range(13):
        rows[i]['late'] = dict(k=7, prefix_min=.05 if i < 12 else .049,
                                cost=[0., .01 if i < 8 or i == 12 else 0.],
                                clear=[i != 12, i >= 3 and i < 12])
    result = independent(rows)
    assert result['passed']
    assert result['late']['rear'] == dict(roots=48, observed=13, valid=12, prior_breach=1,
        active=8, rescue=2, harm=2, switches=3, unsafe_center=2, safe_center=46)
    for i, field, value in ((11, 'prefix_min', .049), (7, 'cost', [0., .009]),
                            (1, 'clear', [False, False])):
        changed = [{**r, 'late': {**r['late'], field: value}} if n == i else r
                   for n, r in enumerate(rows)]
        assert not independent(changed)['passed']
    return True
